"""FastAPI application implementing DiaControl patient gateway, caregiver ACLs,
durable transactional outbox, provider webhooks, and separated home-access approval."""
from __future__ import annotations

import json
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.db import create_session_factory
from backend.app.models import (
    Base,
    CaregiverGrant,
    DeliveryAttempt,
    DeviceEnrollment,
    HomeAccessRequest,
    Incident,
    OutboxJob,
    PatientSettings,
    User,
)
from backend.app.providers import HomeWebhookProvider
from backend.app.security import (
    create_jwt,
    generate_opaque_token,
    hash_password,
    sha256_hex,
    verify_jwt,
    verify_password,
    verify_twilio_signature,
)


class RegisterReq(BaseModel):
    email: str
    password: str = Field(min_length=8)
    display_name: str
    role: str = Field(pattern="^(patient|caregiver)$")
    phone_e164: str | None = None
    fcm_token: str | None = None


class LoginReq(BaseModel):
    email: str
    password: str


class DeviceEnrollReq(BaseModel):
    band_serial: str
    model_set_revision: int = 1


class IncidentIngestReq(BaseModel):
    enrollment_id: str
    incident_seq: int = Field(ge=1)
    episode_id: int | None = None
    condition_flags: int = Field(ge=1)
    clock_delay_flags: int = 0
    model_set_revision: int = 1
    onset_unix_sec: int = Field(ge=0)
    phone_rx_unix_sec: int = Field(ge=0)
    lat: float | None = None
    lon: float | None = None
    location_accuracy_m: float | None = None
    location_source: str | None = None
    location_captured_unix_sec: int | None = None
    location_status: str = "UNAVAILABLE"


class LocationPatchReq(BaseModel):
    lat: float
    lon: float
    location_accuracy_m: float
    location_source: str
    location_captured_unix_sec: int


class CaregiverInviteReq(BaseModel):
    caregiver_name: str
    caregiver_email: str | None = None
    caregiver_phone_e164: str | None = None
    caregiver_fcm_token: str | None = None
    channels: list[str] = Field(default_factory=lambda: ["fcm", "sms"])
    priority_order: int = Field(default=1, ge=1, le=5)
    location_granted: bool = True
    opt_in_confirmed: bool = True
    whatsapp_opted_in: bool = False
    home_unlock_authorized: bool = False


class PatientSettingsReq(BaseModel):
    overnight_start_min: int = Field(ge=0, le=1439)
    overnight_end_min: int = Field(ge=0, le=1439)
    timezone_name: str = "Asia/Kolkata"
    location_sharing_enabled: bool = True
    home_benign_webhook_url: str | None = None
    home_access_webhook_url: str | None = None
    home_door_name: str | None = None
    home_actions_enabled: bool = False


class AckReq(BaseModel):
    note: str | None = None


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    engine, SessionLocal = create_session_factory(cfg.database_url)
    Base.metadata.create_all(bind=engine)

    app = FastAPI(title="DiaControl Closed-Loop Wearable API", version="1.0.0")
    app.state.settings = cfg
    app.state.session_factory = SessionLocal

    def get_db():
        with SessionLocal() as db:
            yield db

    def require_jwt_secret() -> str:
        if not cfg.jwt_secret:
            raise HTTPException(
                status_code=503,
                detail="JWT_SECRET is not configured on this deployment.",
            )
        return cfg.jwt_secret

    def get_current_user(
        authorization: str | None = Header(default=None),
        db: Session = Depends(get_db),
    ) -> User:
        secret = require_jwt_secret()
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing bearer token")
        payload = verify_jwt(authorization.split(" ", 1)[1], secret)
        if not payload or "sub" not in payload:
            raise HTTPException(status_code=401, detail="Invalid or expired token")
        user = db.get(User, payload["sub"])
        if not user:
            raise HTTPException(status_code=401, detail="Account not found")
        return user

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "autonomous_medical_alerts_enabled": cfg.autonomous_medical_alerts_enabled,
            "jwt_configured": bool(cfg.jwt_secret),
            "providers": cfg.provider_readiness(),
        }

    @app.post("/v1/auth/register", status_code=201)
    def register(req: RegisterReq, db: Session = Depends(get_db)) -> dict[str, Any]:
        if db.scalar(select(User).where(User.email == req.email.lower())):
            raise HTTPException(status_code=409, detail="Email already registered")
        user = User(
            email=req.email.lower(),
            display_name=req.display_name,
            role=req.role,
            password_hash=hash_password(req.password),
            phone_e164=req.phone_e164,
            fcm_token=req.fcm_token,
        )
        db.add(user)
        db.flush()
        if req.role == "patient":
            db.add(PatientSettings(patient_id=user.id))
        db.commit()
        token = create_jwt({"sub": user.id, "role": user.role}, require_jwt_secret())
        return {"user_id": user.id, "role": user.role, "access_token": token}

    @app.post("/v1/auth/login")
    def login(req: LoginReq, db: Session = Depends(get_db)) -> dict[str, Any]:
        user = db.scalar(select(User).where(User.email == req.email.lower()))
        if not user or not verify_password(req.password, user.password_hash):
            raise HTTPException(status_code=401, detail="Invalid credentials")
        token = create_jwt({"sub": user.id, "role": user.role}, require_jwt_secret())
        return {"user_id": user.id, "role": user.role, "display_name": user.display_name, "access_token": token}

    @app.post("/v1/devices/enroll", status_code=201)
    def enroll_device(
        req: DeviceEnrollReq,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        if user.role != "patient":
            raise HTTPException(status_code=403, detail="Only patient accounts can enroll wristbands")
        prev = list(db.scalars(select(DeviceEnrollment).where(DeviceEnrollment.patient_id == user.id, DeviceEnrollment.active.is_(True))))
        next_epoch = max((d.enrollment_epoch for d in prev), default=0) + 1
        for d in prev:
            d.active = False
            d.revoked_at = datetime.now(timezone.utc)
        raw_secret = secrets.token_hex(32)
        dev = DeviceEnrollment(
            patient_id=user.id,
            band_serial=req.band_serial,
            enrollment_epoch=next_epoch,
            secret_hash=sha256_hex(raw_secret),
            model_set_revision=req.model_set_revision,
            active=True,
            last_sync_at=datetime.now(timezone.utc),
        )
        db.add(dev)
        db.commit()
        return {
            "enrollment_id": dev.id,
            "enrollment_epoch": dev.enrollment_epoch,
            "enrollment_secret_hex": raw_secret,
            "autonomous_medical_alerts_enabled": cfg.autonomous_medical_alerts_enabled,
        }

    @app.post("/v1/devices/{device_id}/revoke")
    def revoke_device(
        device_id: str,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        dev = db.get(DeviceEnrollment, device_id)
        if not dev or dev.patient_id != user.id:
            raise HTTPException(status_code=404, detail="Device enrollment not found")
        dev.active = False
        dev.revoked_at = datetime.now(timezone.utc)
        db.commit()
        return {"enrollment_id": dev.id, "active": False}

    @app.get("/v1/patients/settings")
    def get_patient_settings(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
        pset = db.get(PatientSettings, user.id)
        if not pset:
            pset = PatientSettings(patient_id=user.id)
            db.add(pset)
            db.commit()
        return {
            "overnight_start_min": pset.overnight_start_min,
            "overnight_end_min": pset.overnight_end_min,
            "timezone_name": pset.timezone_name,
            "location_sharing_enabled": pset.location_sharing_enabled,
            "home_benign_webhook_url": pset.home_benign_webhook_url,
            "home_access_webhook_url": pset.home_access_webhook_url,
            "home_door_name": pset.home_door_name,
            "home_actions_enabled": pset.home_actions_enabled,
        }

    @app.put("/v1/patients/settings")
    def update_patient_settings(
        req: PatientSettingsReq,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        if user.role != "patient":
            raise HTTPException(status_code=403, detail="Patient account required")
        pset = db.get(PatientSettings, user.id)
        if not pset:
            pset = PatientSettings(patient_id=user.id)
            db.add(pset)
        pset.overnight_start_min = req.overnight_start_min
        pset.overnight_end_min = req.overnight_end_min
        pset.timezone_name = req.timezone_name
        pset.location_sharing_enabled = req.location_sharing_enabled
        pset.home_benign_webhook_url = req.home_benign_webhook_url
        pset.home_access_webhook_url = req.home_access_webhook_url
        pset.home_door_name = req.home_door_name
        pset.home_actions_enabled = req.home_actions_enabled
        db.commit()
        return {"updated": True}

    @app.post("/v1/caregivers/invite", status_code=201)
    def invite_caregiver(
        req: CaregiverInviteReq,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        if user.role != "patient":
            raise HTTPException(status_code=403, detail="Patient account required")
        cg_user = None
        if req.caregiver_email:
            cg_user = db.scalar(select(User).where(User.email == req.caregiver_email.lower()))
        grant = CaregiverGrant(
            patient_id=user.id,
            caregiver_user_id=cg_user.id if cg_user else None,
            caregiver_name=req.caregiver_name,
            caregiver_phone_e164=req.caregiver_phone_e164 or (cg_user.phone_e164 if cg_user else None),
            caregiver_fcm_token=req.caregiver_fcm_token or (cg_user.fcm_token if cg_user else None),
            channels_json=json.dumps(req.channels),
            priority_order=req.priority_order,
            location_granted=req.location_granted,
            opt_in_confirmed=req.opt_in_confirmed,
            whatsapp_opted_in=req.whatsapp_opted_in,
            home_unlock_authorized=req.home_unlock_authorized,
        )
        db.add(grant)
        db.commit()
        return {"grant_id": grant.id, "revoked": False}

    @app.delete("/v1/caregivers/{grant_id}")
    def revoke_caregiver(
        grant_id: str,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        grant = db.get(CaregiverGrant, grant_id)
        if not grant or grant.patient_id != user.id:
            raise HTTPException(status_code=404, detail="Caregiver grant not found")
        grant.revoked = True
        grant.revoked_at = datetime.now(timezone.utc)
        # Immediately suppress queued unsent outbox jobs for this revoked caregiver
        queued = list(
            db.scalars(
                select(OutboxJob).where(OutboxJob.caregiver_grant_id == grant.id, OutboxJob.state == "QUEUED")
            )
        )
        for job in queued:
            job.state = "SUPPRESSED_REVOKED"
            job.last_error = "Caregiver access revoked"
        db.commit()
        return {"grant_id": grant.id, "revoked": True, "suppressed_jobs": len(queued)}

    @app.post("/v1/incidents", status_code=201)
    def ingest_incident(
        req: IncidentIngestReq,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        dev = db.get(DeviceEnrollment, req.enrollment_id)
        if not dev or dev.patient_id != user.id or not dev.active:
            raise HTTPException(status_code=403, detail="Unauthorized or inactive band enrollment")

        expected_idem = f"{req.enrollment_id}:{req.incident_seq}"
        if idempotency_key and idempotency_key != expected_idem:
            raise HTTPException(status_code=400, detail="Idempotency-Key does not match enrollment_id:incident_seq")

        existing = db.scalar(
            select(Incident).where(
                Incident.enrollment_id == req.enrollment_id,
                Incident.incident_seq == req.incident_seq,
            )
        )
        if existing:
            return {
                "server_incident_id": existing.id,
                "duplicate": True,
                "server_state": existing.server_state,
            }

        now = datetime.now(timezone.utc)
        now_sec = int(now.timestamp())
        dev.last_sync_at = now
        event_age_sec = (now_sec - req.onset_unix_sec) if req.onset_unix_sec > 0 else 0
        is_delayed = bool((req.clock_delay_flags & 0x02) or event_age_sec > cfg.max_urgent_age_sec)
        late_cancel = bool(req.clock_delay_flags & 0x10)
        is_expired = event_age_sec > cfg.max_accept_age_sec
        server_state = "EXPIRED_STALE" if is_expired else ("DELAYED_ACCEPTED" if is_delayed else "SERVER_ACCEPTED")

        pset = db.get(PatientSettings, user.id)
        loc_allowed = pset.location_sharing_enabled if pset else True
        opaque_raw, opaque_hash = generate_opaque_token()

        incident = Incident(
            patient_id=user.id,
            enrollment_id=req.enrollment_id,
            incident_seq=req.incident_seq,
            episode_id=req.episode_id,
            condition_flags=req.condition_flags,
            clock_delay_flags=req.clock_delay_flags,
            model_set_revision=req.model_set_revision,
            onset_unix_sec=req.onset_unix_sec,
            phone_rx_unix_sec=req.phone_rx_unix_sec,
            server_state=server_state,
            is_delayed=is_delayed,
            late_wearer_cancelled=late_cancel,
            lat=req.lat if loc_allowed else None,
            lon=req.lon if loc_allowed else None,
            location_accuracy_m=req.location_accuracy_m if loc_allowed else None,
            location_source=req.location_source if loc_allowed else None,
            location_captured_unix_sec=req.location_captured_unix_sec if loc_allowed else None,
            location_status=req.location_status if loc_allowed else "SHARING_DISABLED",
            opaque_access_token_hash=opaque_hash,
            token_expires_at=now + timedelta(hours=24),
        )
        db.add(incident)
        try:
            db.flush()
        except IntegrityError:
            db.rollback()
            dup = db.scalar(
                select(Incident).where(
                    Incident.enrollment_id == req.enrollment_id,
                    Incident.incident_seq == req.incident_seq,
                )
            )
            return {"server_incident_id": dup.id, "duplicate": True, "server_state": dup.server_state}

        jobs_created = 0
        # Enforce clinical/product release gate: do not dispatch autonomous medical alerts if disabled
        if cfg.autonomous_medical_alerts_enabled and server_state != "EXPIRED_STALE":
            grants = list(
                db.scalars(
                    select(CaregiverGrant)
                    .where(
                        CaregiverGrant.patient_id == user.id,
                        CaregiverGrant.revoked.is_(False),
                        CaregiverGrant.opt_in_confirmed.is_(True),
                    )
                    .order_by(CaregiverGrant.priority_order.asc())
                )
            )
            for grant in grants:
                channels = json.loads(grant.channels_json or '["fcm"]')
                for ch in channels:
                    if ch not in ("fcm", "sms", "whatsapp"):
                        continue
                    db.add(
                        OutboxJob(
                            incident_id=incident.id,
                            caregiver_grant_id=grant.id,
                            channel=ch,
                            priority_order=grant.priority_order,
                            state="QUEUED",
                            expires_at=now + timedelta(minutes=30),
                        )
                    )
                    jobs_created += 1

            # Home automations only on fresh, non-delayed incidents
            if pset and pset.home_actions_enabled and not is_delayed:
                if pset.home_benign_webhook_url:
                    db.add(
                        OutboxJob(
                            incident_id=incident.id,
                            caregiver_grant_id=None,
                            channel="home_benign",
                            priority_order=1,
                            state="QUEUED",
                            expires_at=now + timedelta(seconds=cfg.home_action_max_age_sec),
                        )
                    )
                    jobs_created += 1
                if pset.home_access_webhook_url:
                    db.add(
                        OutboxJob(
                            incident_id=incident.id,
                            caregiver_grant_id=None,
                            channel="home_access_request",
                            priority_order=1,
                            state="QUEUED",
                            expires_at=now + timedelta(seconds=cfg.home_action_max_age_sec),
                        )
                    )
                    jobs_created += 1

        db.commit()
        return {
            "server_incident_id": incident.id,
            "duplicate": False,
            "server_state": incident.server_state,
            "outbox_jobs_queued": jobs_created,
            "autonomous_medical_alerts_enabled": cfg.autonomous_medical_alerts_enabled,
            "caregiver_opaque_token": opaque_raw,
        }

    @app.patch("/v1/incidents/{incident_id}/location")
    def update_incident_location(
        incident_id: str,
        req: LocationPatchReq,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        inc = db.get(Incident, incident_id)
        if not inc or inc.patient_id != user.id:
            raise HTTPException(status_code=404, detail="Incident not found")
        pset = db.get(PatientSettings, user.id)
        if pset and not pset.location_sharing_enabled:
            return {"updated": False, "reason": "SHARING_DISABLED"}
        if inc.location_captured_unix_sec and req.location_captured_unix_sec <= inc.location_captured_unix_sec:
            return {"updated": False, "reason": "STALE_LOCATION_IGNORED"}
        inc.lat = req.lat
        inc.lon = req.lon
        inc.location_accuracy_m = req.location_accuracy_m
        inc.location_source = req.location_source
        inc.location_captured_unix_sec = req.location_captured_unix_sec
        inc.location_status = "FIX_ATTACHED"
        db.commit()
        return {"updated": True, "location_status": inc.location_status}

    def _authorize_incident_viewer(db: Session, inc: Incident, user: User) -> CaregiverGrant | None:
        if inc.patient_id == user.id:
            return None
        grant = db.scalar(
            select(CaregiverGrant).where(
                CaregiverGrant.patient_id == inc.patient_id,
                CaregiverGrant.caregiver_user_id == user.id,
                CaregiverGrant.revoked.is_(False),
            )
        )
        if not grant:
            raise HTTPException(status_code=403, detail="Caregiver not authorized for this patient")
        return grant

    @app.get("/v1/incidents/{incident_id}")
    def get_incident(
        incident_id: str,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        inc = db.get(Incident, incident_id)
        if not inc:
            raise HTTPException(status_code=404, detail="Incident not found")
        grant = _authorize_incident_viewer(db, inc, user)
        patient = db.get(User, inc.patient_id)
        now_sec = int(datetime.now(timezone.utc).timestamp())
        loc_age = (now_sec - inc.location_captured_unix_sec) if inc.location_captured_unix_sec else None
        can_see_loc = True if grant is None else grant.location_granted

        jobs = list(db.scalars(select(OutboxJob).where(OutboxJob.incident_id == inc.id)))
        return {
            "incident_id": inc.id,
            "patient_display_name": patient.display_name if patient else "Patient",
            "server_state": inc.server_state,
            "condition_flags": inc.condition_flags,
            "onset_unix_sec": inc.onset_unix_sec,
            "is_delayed": inc.is_delayed,
            "late_wearer_cancelled": inc.late_wearer_cancelled,
            "acknowledged": inc.acknowledged_at is not None,
            "acknowledged_at": inc.acknowledged_at.isoformat() if inc.acknowledged_at else None,
            "location": (
                {
                    "status": inc.location_status,
                    "lat": inc.lat,
                    "lon": inc.lon,
                    "accuracy_m": inc.location_accuracy_m,
                    "source": inc.location_source,
                    "age_sec": loc_age,
                }
                if can_see_loc
                else {"status": "WITHHELD_BY_GRANT"}
            ),
            "deliveries": [
                {"channel": j.channel, "state": j.state, "attempts": j.attempts, "detail": j.last_error}
                for j in jobs
            ],
        }

    @app.post("/v1/incidents/{incident_id}/ack")
    def acknowledge_incident(
        incident_id: str,
        req: AckReq,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        inc = db.get(Incident, incident_id)
        if not inc:
            raise HTTPException(status_code=404, detail="Incident not found")
        grant = _authorize_incident_viewer(db, inc, user)
        if grant is None:
            raise HTTPException(status_code=403, detail="Only an authenticated caregiver can produce caregiver acknowledgment")
        if inc.acknowledged_at is None:
            inc.acknowledged_by_user_id = user.id
            inc.acknowledged_at = datetime.now(timezone.utc)
            inc.ack_note = req.note
            inc.server_state = "CAREGIVER_ACKNOWLEDGED"
            db.commit()
        return {
            "incident_id": inc.id,
            "server_state": inc.server_state,
            "acknowledged_by": user.display_name,
            "acknowledged_at": inc.acknowledged_at.isoformat(),
        }

    @app.post("/v1/home-access/{request_id}/approve")
    def approve_home_access(
        request_id: str,
        user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        req_row = db.get(HomeAccessRequest, request_id)
        if not req_row:
            raise HTTPException(status_code=404, detail="Home access request not found")
        now = datetime.now(timezone.utc)
        exp = req_row.expires_at if req_row.expires_at.tzinfo else req_row.expires_at.replace(tzinfo=timezone.utc)
        if now > exp:
            req_row.state = "ACCESS_DENIED_OR_EXPIRED"
            db.commit()
            raise HTTPException(status_code=410, detail="Access request expired")

        grant = db.scalar(
            select(CaregiverGrant).where(
                CaregiverGrant.patient_id == req_row.patient_id,
                CaregiverGrant.caregiver_user_id == user.id,
                CaregiverGrant.revoked.is_(False),
                CaregiverGrant.home_unlock_authorized.is_(True),
            )
        )
        if not grant:
            raise HTTPException(status_code=403, detail="Fresh approval requires an enrolled caregiver with home_unlock_authorized=true")

        pset = db.get(PatientSettings, req_row.patient_id)
        req_row.state = "ACCESS_APPROVED"
        req_row.approved_by_caregiver_id = user.id
        req_row.approved_at = now

        res = HomeWebhookProvider(cfg).dispatch(
            pset.home_access_webhook_url if pset else None,
            event_id=f"unlock-{req_row.id}",
            action_type="UNLOCK_APPROVED_DOOR",
            payload={
                "request_id": req_row.id,
                "door_name": req_row.door_name,
                "approved_by": user.id,
            },
        )
        if res.state == "PROVIDER_ACCEPTED":
            req_row.state = "ACCESS_CONFIRMED"
            req_row.provider_confirmation_id = res.provider_message_id
        db.commit()
        return {"request_id": req_row.id, "state": req_row.state, "detail": res.detail}

    @app.post("/v1/webhooks/twilio-status")
    async def twilio_status_callback(
        request: Request,
        delivery_id: str | None = None,
        x_twilio_signature: str | None = Header(default=None),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        form = dict(await request.form())
        str_params = {str(k): str(v) for k, v in form.items()}
        if not cfg.twilio_auth_token or not verify_twilio_signature(
            cfg.twilio_auth_token, str(request.url), str_params, x_twilio_signature or ""
        ):
            raise HTTPException(status_code=403, detail="Invalid Twilio webhook signature")

        msg_sid = str_params.get("MessageSid", "")
        msg_status = str_params.get("MessageStatus", "").lower()
        job = db.scalar(select(OutboxJob).where(OutboxJob.provider_message_id == msg_sid)) if msg_sid else None
        if not job and delivery_id:
            job = db.scalar(select(OutboxJob).where(OutboxJob.delivery_id == delivery_id))
        if not job:
            return {"matched": False}

        # State precedence prevents older callbacks from downgrading terminal delivery states
        rank = {
            "QUEUED": 0,
            "DISPATCHING": 1,
            "DELIVERY_UNKNOWN": 1,
            "PROVIDER_ACCEPTED": 2,
            "PROVIDER_FAILED": 3,
            "PROVIDER_DELIVERED": 4,
        }
        mapped = {
            "queued": "PROVIDER_ACCEPTED",
            "sent": "PROVIDER_ACCEPTED",
            "delivered": "PROVIDER_DELIVERED",
            "read": "PROVIDER_DELIVERED",
            "undelivered": "PROVIDER_FAILED",
            "failed": "PROVIDER_FAILED",
        }.get(msg_status, "DELIVERY_UNKNOWN")

        if msg_sid and not job.provider_message_id:
            job.provider_message_id = msg_sid
        if rank.get(mapped, 0) > rank.get(job.state, 0):
            job.state = mapped
        db.add(
            DeliveryAttempt(
                outbox_job_id=job.id,
                attempt_num=job.attempts,
                state=mapped,
                provider_message_id=msg_sid or job.provider_message_id,
                detail=f"Callback status={msg_status}",
            )
        )
        db.commit()
        return {"matched": True, "state": job.state}

    return app


app = create_app()
