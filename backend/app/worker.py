"""Crash-recoverable transactional outbox worker using per-job short-TX leases & fencing (Step 6)."""
from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, or_, select, update
from sqlalchemy.orm import Session, sessionmaker

from backend.app.config import Settings, get_settings
from backend.app.db import create_session_factory
from backend.app.models import (
    CaregiverGrant,
    DeliveryAttempt,
    HomeAccessRequest,
    Incident,
    OutboxJob,
    PatientSettings,
    User,
)
from backend.app.providers import (
    FcmProvider,
    HomeWebhookProvider,
    ProviderDispatchResult,
    TwilioSmsProvider,
    TwilioWhatsAppProvider,
)

logger = logging.getLogger("diacontrol.worker")

TERMINAL_STATES = {"PROVIDER_DELIVERED", "SUPPRESSED_REVOKED", "SUPPRESSED_EXPIRED", "UNCONFIGURED_PROVIDER"}


def _as_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def claim_next_job(
    session_factory: sessionmaker,
    settings: Settings,
    worker_id: str,
    lease_sec: int = 30,
) -> dict | None:
    """Short TX A: claim one due QUEUED job or expired DISPATCHING lease and persist attempt start."""
    now = datetime.now(timezone.utc)
    with session_factory() as session:
        stmt = (
            select(OutboxJob)
            .where(
                or_(
                    and_(OutboxJob.state == "QUEUED", OutboxJob.next_attempt_at <= now),
                    and_(OutboxJob.state == "DISPATCHING", OutboxJob.lease_expires_at <= now),
                )
            )
            .order_by(OutboxJob.priority_order.asc(), OutboxJob.created_at.asc())
            .limit(1)
        )
        if session.bind and session.bind.dialect.name == "postgresql":
            stmt = stmt.with_for_update(skip_locked=True)

        job = session.scalar(stmt)
        if job is None:
            return None

        incident = session.get(Incident, job.incident_id)
        if incident is None or now > _as_utc(job.expires_at):
            job.state = "SUPPRESSED_EXPIRED"
            job.last_error = "Incident missing or alert expired before dispatch"
            session.add(DeliveryAttempt(outbox_job_id=job.id, attempt_num=job.attempts + 1, state="SUPPRESSED_EXPIRED", detail=job.last_error))
            session.commit()
            return {"claimed": False, "suppressed": True}

        grant = session.get(CaregiverGrant, job.caregiver_grant_id) if job.caregiver_grant_id else None
        if job.channel in ("fcm", "sms", "whatsapp"):
            if not settings.autonomous_medical_alerts_enabled:
                job.state = "SUPPRESSED_EXPIRED"
                job.last_error = "Autonomous medical alerts disabled by release gate"
                session.add(DeliveryAttempt(outbox_job_id=job.id, attempt_num=job.attempts + 1, state="SUPPRESSED_EXPIRED", detail=job.last_error))
                session.commit()
                return {"claimed": False, "suppressed": True}
            if grant is None or grant.revoked or not grant.opt_in_confirmed:
                job.state = "SUPPRESSED_REVOKED"
                job.last_error = "Caregiver revoked or unconfirmed opt-in"
                session.add(DeliveryAttempt(outbox_job_id=job.id, attempt_num=job.attempts + 1, state="SUPPRESSED_REVOKED", detail=job.last_error))
                session.commit()
                return {"claimed": False, "suppressed": True}

        # Atomic fenced claim update
        claim_tok = str(uuid.uuid4())
        lease_exp = now + timedelta(seconds=lease_sec)
        new_attempt_num = job.attempts + 1

        upd = (
            update(OutboxJob)
            .where(
                OutboxJob.id == job.id,
                or_(OutboxJob.state == "QUEUED", and_(OutboxJob.state == "DISPATCHING", OutboxJob.lease_expires_at <= now)),
            )
            .values(
                state="DISPATCHING",
                claim_token=claim_tok,
                claimed_by=worker_id,
                lease_expires_at=lease_exp,
                attempts=new_attempt_num,
            )
            .execution_options(synchronize_session=False)
        )
        res = session.execute(upd)
        if res.rowcount != 1:
            session.rollback()
            return None

        attempt_id = str(uuid.uuid4())
        session.add(
            DeliveryAttempt(
                id=attempt_id,
                outbox_job_id=job.id,
                claim_token=claim_tok,
                attempt_num=new_attempt_num,
                state="ATTEMPT_STARTED",
                provider_message_id=job.provider_message_id,
                detail=f"Claimed by {worker_id}",
            )
        )

        patient = session.get(User, incident.patient_id)
        pset = session.get(PatientSettings, incident.patient_id)
        home_req_id = None
        home_door_name = None
        if job.channel == "home_access_request":
            req_row = session.scalar(select(HomeAccessRequest).where(HomeAccessRequest.incident_id == incident.id))
            if req_row is None:
                req_row = HomeAccessRequest(
                    incident_id=incident.id,
                    patient_id=incident.patient_id,
                    door_name=(pset.home_door_name if pset and pset.home_door_name else "front_door"),
                    state="ACCESS_REQUESTED",
                    expires_at=now + timedelta(minutes=10),
                )
                session.add(req_row)
                session.flush()
            home_req_id = req_row.id
            home_door_name = req_row.door_name

        ctx = {
            "claimed": True,
            "job_id": job.id,
            "delivery_id": job.delivery_id,
            "claim_token": claim_tok,
            "attempt_id": attempt_id,
            "attempt_num": new_attempt_num,
            "max_attempts": job.max_attempts,
            "channel": job.channel,
            "existing_provider_msg_id": job.provider_message_id,
            "incident_id": incident.id,
            "onset_unix_sec": incident.onset_unix_sec,
            "phone_rx_unix_sec": incident.phone_rx_unix_sec,
            "is_delayed": incident.is_delayed,
            "patient_name": patient.display_name if patient else "Patient",
            "caregiver_fcm_token": grant.caregiver_fcm_token if grant else None,
            "caregiver_phone_e164": grant.caregiver_phone_e164 if grant else None,
            "whatsapp_opted_in": grant.whatsapp_opted_in if grant else False,
            "home_benign_url": pset.home_benign_webhook_url if pset else None,
            "home_access_url": pset.home_access_webhook_url if pset else None,
            "home_req_id": home_req_id,
            "home_door_name": home_door_name,
        }
        session.commit()
        return ctx


def execute_claimed_job(
    ctx: dict,
    settings: Settings,
    fcm: FcmProvider,
    sms: TwilioSmsProvider,
    wa: TwilioWhatsAppProvider,
    webhook: HomeWebhookProvider,
) -> ProviderDispatchResult:
    """Perform external provider I/O outside any database transaction using stable delivery_id."""
    now = datetime.now(timezone.utc)
    event_dt = datetime.fromtimestamp(ctx["onset_unix_sec"] or ctx["phone_rx_unix_sec"] or int(now.timestamp()), tz=timezone.utc)
    local_time_str = event_dt.strftime("%Y-%m-%d %H:%M UTC")
    incident_link = f"{settings.app_base_url.rstrip('/')}/incidents/{ctx['incident_id']}"
    stable_key = ctx["delivery_id"]
    ch = ctx["channel"]

    # Recovery reconciliation before retrying SMS/WhatsApp if a prior message SID exists
    if ctx["existing_provider_msg_id"] and ch in ("sms", "whatsapp"):
        reconciled = sms.reconcile_status(ctx["existing_provider_msg_id"])
        if reconciled in ("delivered", "read"):
            return ProviderDispatchResult("PROVIDER_DELIVERED", provider_message_id=ctx["existing_provider_msg_id"], detail=f"Reconciled status={reconciled}")
        if reconciled in ("sent", "queued"):
            return ProviderDispatchResult("PROVIDER_ACCEPTED", provider_message_id=ctx["existing_provider_msg_id"], detail=f"Reconciled status={reconciled}")

    if ch == "fcm":
        return fcm.send_alert(ctx["caregiver_fcm_token"], ctx["patient_name"], ctx["incident_id"], local_time_str)
    if ch == "sms":
        return sms.send_alert(ctx["caregiver_phone_e164"], ctx["patient_name"], local_time_str, incident_link, stable_key)
    if ch == "whatsapp":
        return wa.send_template_alert(
            ctx["caregiver_phone_e164"],
            ctx["whatsapp_opted_in"],
            ctx["patient_name"],
            local_time_str,
            incident_link,
            stable_key,
        )
    if ch == "home_benign":
        age_sec = int(now.timestamp()) - (ctx["onset_unix_sec"] or int(now.timestamp()))
        if ctx["is_delayed"] or age_sec > settings.home_action_max_age_sec:
            return ProviderDispatchResult("SUPPRESSED_EXPIRED", detail="Delayed or stale incident suppressed from home automation")
        return webhook.dispatch(ctx["home_benign_url"], event_id=stable_key, action_type="ENTRY_LIGHT_ON", payload={"incident_id": ctx["incident_id"]})
    if ch == "home_access_request":
        age_sec = int(now.timestamp()) - (ctx["onset_unix_sec"] or int(now.timestamp()))
        if ctx["is_delayed"] or age_sec > settings.home_action_max_age_sec:
            return ProviderDispatchResult("SUPPRESSED_EXPIRED", detail="Stale incident cannot create door access request")
        return webhook.dispatch(
            ctx["home_access_url"],
            event_id=stable_key,
            action_type="REQUEST_ACCESS_ONLY",
            payload={"request_id": ctx["home_req_id"], "door_name": ctx["home_door_name"], "requires_caregiver_approval": True},
        )
    return ProviderDispatchResult("PROVIDER_FAILED", detail=f"Unsupported channel {ch}")


def complete_claimed_job(session_factory: sessionmaker, ctx: dict, res: ProviderDispatchResult) -> bool:
    """Short TX B: fenced completion guarded by claim_token and preserving terminal callbacks."""
    now = datetime.now(timezone.utc)
    with session_factory() as session:
        job = session.get(OutboxJob, ctx["job_id"])
        if job is None:
            return False

        # Record outcome on the attempt row
        att = session.get(DeliveryAttempt, ctx["attempt_id"])
        if att is not None:
            att.state = res.state
            att.provider_message_id = res.provider_message_id or att.provider_message_id
            att.detail = res.detail

        # Fencing check: refuse to overwrite if another worker claimed an expired lease
        if job.claim_token != ctx["claim_token"]:
            session.commit()
            return False

        # Never downgrade if a provider callback already moved this job to PROVIDER_DELIVERED
        if job.state == "PROVIDER_DELIVERED":
            job.claim_token = None
            job.claimed_by = None
            job.lease_expires_at = None
            session.commit()
            return True

        if res.provider_message_id:
            job.provider_message_id = res.provider_message_id

        if res.state in ("PROVIDER_ACCEPTED", "PROVIDER_DELIVERED", "UNCONFIGURED_PROVIDER", "SUPPRESSED_EXPIRED"):
            job.state = res.state
            job.last_error = res.detail if res.state in ("UNCONFIGURED_PROVIDER", "SUPPRESSED_EXPIRED") else None
        elif res.state == "DELIVERY_UNKNOWN":
            # FCM lacks server-side idempotency keys; persist DELIVERY_UNKNOWN without blind retry.
            # Reconcilable channels (SMS/WhatsApp) may retry with stable delivery_id up to max_attempts.
            if ctx["channel"] in ("sms", "whatsapp") and ctx["attempt_num"] < ctx["max_attempts"]:
                job.state = "QUEUED"
                job.next_attempt_at = now + timedelta(seconds=15 * (2 ** (ctx["attempt_num"] - 1)))
                job.last_error = res.detail
            else:
                job.state = "DELIVERY_UNKNOWN"
                job.last_error = res.detail
        elif ctx["attempt_num"] < ctx["max_attempts"]:
            job.state = "QUEUED"
            job.next_attempt_at = now + timedelta(seconds=10 * (2 ** (ctx["attempt_num"] - 1)))
            job.last_error = res.detail
        else:
            job.state = "PROVIDER_FAILED"
            job.last_error = res.detail

        job.claim_token = None
        job.claimed_by = None
        job.lease_expires_at = None
        session.commit()
        return True


def process_due_jobs(
    session_or_factory,
    settings: Settings,
    fcm: FcmProvider | None = None,
    sms: TwilioSmsProvider | None = None,
    wa: TwilioWhatsAppProvider | None = None,
    webhook: HomeWebhookProvider | None = None,
    batch_size: int = 25,
    worker_id: str | None = None,
) -> int:
    """Process up to `batch_size` due jobs independently (each in its own short TX A -> I/O -> TX B)."""
    fcm = fcm or FcmProvider(settings)
    sms = sms or TwilioSmsProvider(settings)
    wa = wa or TwilioWhatsAppProvider(settings)
    webhook = webhook or HomeWebhookProvider(settings)
    wid = worker_id or f"worker-{uuid.uuid4().hex[:8]}"

    if isinstance(session_or_factory, Session):
        bind = session_or_factory.get_bind()
        session_factory = sessionmaker(bind=bind, autoflush=False, autocommit=False, future=True)
        # Close/commit any pending state on caller session so SQLite sees clean TX boundaries
        session_or_factory.commit()
    else:
        session_factory = session_or_factory

    processed = 0
    for _ in range(batch_size):
        ctx = claim_next_job(session_factory, settings, worker_id=wid)
        if ctx is None:
            break
        processed += 1
        if not ctx.get("claimed"):
            continue
        res = execute_claimed_job(ctx, settings, fcm=fcm, sms=sms, wa=wa, webhook=webhook)
        complete_claimed_job(session_factory, ctx, res)
    return processed


def run_worker_forever(poll_interval_sec: float = 2.0) -> None:
    settings = get_settings()
    _, SessionLocal = create_session_factory(settings.database_url)
    wid = f"worker-{uuid.uuid4().hex[:8]}"
    logger.info("Outbox worker %s started (autonomous_alerts=%s)", wid, settings.autonomous_medical_alerts_enabled)
    while True:
        try:
            n = process_due_jobs(SessionLocal, settings, worker_id=wid)
            if n > 0:
                logger.info("Processed %d outbox jobs", n)
        except Exception as exc:
            logger.exception("Worker loop error: %s", exc)
        time.sleep(poll_interval_sec)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_worker_forever()
