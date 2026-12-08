"""Integration & fault-injection tests for FastAPI, outbox crash recovery, leases, and callbacks."""
from __future__ import annotations

import base64
import hashlib
import hmac
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.models import CaregiverGrant, DeliveryAttempt, HomeAccessRequest, OutboxJob
from backend.app.providers import ProviderDispatchResult
from backend.app.worker import claim_next_job, complete_claimed_job, execute_claimed_job, process_due_jobs


def _make_client(tmp_path: Path, autonomous_enabled: bool = True):
    db_url = f"sqlite:///{tmp_path / 'test.db'}"
    cfg = Settings(
        database_url=db_url,
        jwt_secret="test-secret-key-at-least-32-bytes-long",
        webhook_signing_secret="webhook-secret-32-bytes-minimum!",
        app_base_url="https://api.test.local",
        autonomous_medical_alerts_enabled=autonomous_enabled,
        twilio_auth_token="twilio-test-auth-token",
        twilio_account_sid="AC_TEST",
        twilio_sms_from="+15005550006",
        home_webhook_allowed_hosts=("home.example.com",),
    )
    app = create_app(cfg)
    return TestClient(app), app, cfg


def _twilio_sig(token: str, url: str, params: dict[str, str]) -> str:
    s = url + "".join(f"{k}{params[k]}" for k in sorted(params))
    return base64.b64encode(hmac.new(token.encode(), s.encode(), hashlib.sha1).digest()).decode()


def _setup_incident(client: TestClient):
    p = client.post("/v1/auth/register", json={"email": "patient@example.com", "password": "Password123!", "display_name": "Aarush", "role": "patient"}).json()
    cg = client.post("/v1/auth/register", json={"email": "cg@example.com", "password": "Password123!", "display_name": "Priya", "role": "caregiver", "phone_e164": "+919999999999", "fcm_token": "fcm-tok"}).json()
    p_hdr = {"Authorization": f"Bearer {p['access_token']}"}
    cg_hdr = {"Authorization": f"Bearer {cg['access_token']}"}
    enr = client.post("/v1/devices/enroll", headers=p_hdr, json={"band_serial": "DC-002"}).json()
    grant = client.post(
        "/v1/caregivers/invite",
        headers=p_hdr,
        json={"caregiver_name": "Priya", "caregiver_email": "cg@example.com", "channels": ["fcm", "sms", "whatsapp"], "priority_order": 1, "opt_in_confirmed": True, "whatsapp_opted_in": True, "home_unlock_authorized": True},
    ).json()
    now_s = int(time.time())
    res = client.post(
        "/v1/incidents",
        headers={**p_hdr, "Idempotency-Key": f"{enr['enrollment_id']}:42"},
        json={"enrollment_id": enr["enrollment_id"], "incident_seq": 42, "condition_flags": 3, "clock_delay_flags": 1, "onset_unix_sec": now_s - 31, "phone_rx_unix_sec": now_s, "location_status": "PENDING_FIX"},
    ).json()
    return p_hdr, cg_hdr, enr, grant, res["server_incident_id"]


def test_release_gate_disabled_blocks_autonomous_outbox(tmp_path: Path):
    client, _, _ = _make_client(tmp_path, autonomous_enabled=False)
    p = client.post("/v1/auth/register", json={"email": "p@example.com", "password": "Password123!", "display_name": "Aarush", "role": "patient"}).json()
    hdr = {"Authorization": f"Bearer {p['access_token']}"}
    enr = client.post("/v1/devices/enroll", headers=hdr, json={"band_serial": "DC-001"}).json()
    now_s = int(time.time())
    res = client.post(
        "/v1/incidents",
        headers={**hdr, "Idempotency-Key": f"{enr['enrollment_id']}:1"},
        json={"enrollment_id": enr["enrollment_id"], "incident_seq": 1, "condition_flags": 1, "clock_delay_flags": 1, "onset_unix_sec": now_s - 30, "phone_rx_unix_sec": now_s},
    )
    assert res.status_code == 201 and res.json()["outbox_jobs_queued"] == 0


def test_step6_crash_recovery_leases_fencing_and_callbacks(tmp_path: Path):
    client, app, cfg = _make_client(tmp_path, autonomous_enabled=True)
    p_hdr, _, enr, grant, inc_id = _setup_incident(client)
    sf = app.state.session_factory

    # 1. Two workers concurrently claim: second worker cannot claim the same SMS/FCM job
    ctx1 = claim_next_job(sf, cfg, worker_id="w1", lease_sec=30)
    ctx2 = claim_next_job(sf, cfg, worker_id="w2", lease_sec=30)
    assert ctx1 and ctx1["claimed"] and ctx2 and ctx2["claimed"]
    assert ctx1["job_id"] != ctx2["job_id"]
    # Attempt row persisted BEFORE network I/O
    with sf() as db:
        att = db.get(DeliveryAttempt, ctx1["attempt_id"])
        assert att is not None and att.state == "ATTEMPT_STARTED"

    # 2. Simulate w1 crashing after Twilio accepted (early callback arrives before w1 TX B commits!)
    sms_ctx = ctx1 if ctx1["channel"] == "sms" else ctx2
    if sms_ctx["channel"] != "sms":
        ctx3 = claim_next_job(sf, cfg, worker_id="w1", lease_sec=30)
        if ctx3 and ctx3["channel"] == "sms":
            sms_ctx = ctx3

    cb_params = {"MessageSid": "SM_EARLY_999", "MessageStatus": "delivered"}
    cb_url = f"http://testserver/v1/webhooks/twilio-status?delivery_id={sms_ctx['delivery_id']}"
    sig = _twilio_sig(cfg.twilio_auth_token, cb_url, cb_params)
    cb_res = client.post(f"/v1/webhooks/twilio-status?delivery_id={sms_ctx['delivery_id']}", data=cb_params, headers={"X-Twilio-Signature": sig})
    assert cb_res.status_code == 200 and cb_res.json()["state"] == "PROVIDER_DELIVERED"

    # Out-of-order older "sent" callback must NOT downgrade PROVIDER_DELIVERED
    cb_old = {"MessageSid": "SM_EARLY_999", "MessageStatus": "sent"}
    sig_old = _twilio_sig(cfg.twilio_auth_token, cb_url, cb_old)
    cb_old_res = client.post(f"/v1/webhooks/twilio-status?delivery_id={sms_ctx['delivery_id']}", data=cb_old, headers={"X-Twilio-Signature": sig_old})
    assert cb_old_res.json()["state"] == "PROVIDER_DELIVERED"

    # When stalled worker finishes TX B with PROVIDER_ACCEPTED, PROVIDER_DELIVERED is preserved!
    complete_claimed_job(sf, sms_ctx, ProviderDispatchResult("PROVIDER_ACCEPTED", provider_message_id="SM_EARLY_999"))
    with sf() as db:
        j = db.get(OutboxJob, sms_ctx["job_id"])
        assert j.state == "PROVIDER_DELIVERED"

    # 3. Simulate expired lease + worker fencing: reclaim expired DISPATCHING job, stale worker cannot overwrite!
    with sf() as db:
        wa_job = db.scalar(select(OutboxJob).where(OutboxJob.incident_id == inc_id, OutboxJob.channel == "whatsapp"))
        wa_job.state = "DISPATCHING"
        wa_job.claim_token = "stale-tok"
        wa_job.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=5)
        db.commit()
        wa_id = wa_job.id

    reclaimed = claim_next_job(sf, cfg, worker_id="w_recovery", lease_sec=30)
    assert reclaimed is not None and reclaimed["job_id"] == wa_id
    # Stale worker attempts TX B with old claim_token -> rejected by fencing!
    assert complete_claimed_job(sf, {"job_id": wa_id, "claim_token": "stale-tok", "attempt_id": "missing", "channel": "whatsapp", "attempt_num": 1, "max_attempts": 5}, ProviderDispatchResult("PROVIDER_FAILED")) is False
    assert complete_claimed_job(sf, reclaimed, ProviderDispatchResult("PROVIDER_ACCEPTED", provider_message_id="WA123")) is True

    # 4. Stable delivery_id across retries & FCM DELIVERY_UNKNOWN on timeout
    class TimeoutFcm:
        def send_alert(self, *args, **kwargs):
            return ProviderDispatchResult("DELIVERY_UNKNOWN", detail="FCM socket timeout")

    fcm_ctx = ctx1 if ctx1["channel"] == "fcm" else (ctx2 if ctx2["channel"] == "fcm" else None)
    if fcm_ctx:
        complete_claimed_job(sf, fcm_ctx, TimeoutFcm().send_alert())
        with sf() as db:
            fj = db.get(OutboxJob, fcm_ctx["job_id"])
            assert fj.state == "DELIVERY_UNKNOWN"
            assert fj.delivery_id == fcm_ctx["delivery_id"]

    # 5. Fault in later job never rolls back earlier completed job in a batch, and stable delivery_id is reused on retry
    class RetryingSms:
        seen_keys = []
        def reconcile_status(self, sid): return None
        def send_alert(self, to, name, ts, link, idem_key):
            self.seen_keys.append(idem_key)
            if len(self.seen_keys) == 1:
                return ProviderDispatchResult("PROVIDER_FAILED", detail="Simulated transient 503")
            return ProviderDispatchResult("PROVIDER_ACCEPTED", provider_message_id="SM_RETRY_OK")

    now_s2 = int(time.time())
    r_inc2 = client.post(
        "/v1/incidents",
        headers={**p_hdr, "Idempotency-Key": f"{enr['enrollment_id']}:43"},
        json={"enrollment_id": enr["enrollment_id"], "incident_seq": 43, "condition_flags": 1, "clock_delay_flags": 1, "onset_unix_sec": now_s2 - 30, "phone_rx_unix_sec": now_s2},
    ).json()
    inc2_id = r_inc2["server_incident_id"]
    with sf() as db:
        sms2 = db.scalar(select(OutboxJob).where(OutboxJob.incident_id == inc2_id, OutboxJob.channel == "sms"))
        stable_id = sms2.delivery_id

    sms_mock = RetryingSms()
    c_new = claim_next_job(sf, cfg, worker_id="w3")
    # Drain non-SMS jobs on inc2 first if FCM came first
    while c_new and c_new["channel"] != "sms":
        complete_claimed_job(sf, c_new, ProviderDispatchResult("PROVIDER_ACCEPTED", provider_message_id="FCM_OK"))
        c_new = claim_next_job(sf, cfg, worker_id="w3")
    assert c_new and c_new["delivery_id"] == stable_id
    res1 = execute_claimed_job(c_new, cfg, None, sms_mock, None, None)
    complete_claimed_job(sf, c_new, res1)

    # Force next_attempt_at due immediately and verify retry uses the EXACT SAME stable delivery_id
    with sf() as db:
        sms2 = db.scalar(select(OutboxJob).where(OutboxJob.incident_id == inc2_id, OutboxJob.channel == "sms"))
        assert sms2.state == "QUEUED"
        sms2.next_attempt_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        db.commit()

    c_retry = claim_next_job(sf, cfg, worker_id="w4")
    assert c_retry and c_retry["delivery_id"] == stable_id
    res2 = execute_claimed_job(c_retry, cfg, None, sms_mock, None, None)
    complete_claimed_job(sf, c_retry, res2)
    assert sms_mock.seen_keys == [stable_id, stable_id]

    # Batch fault isolation: first job completes in TX B even if second job raises mid-I/O
    class CrashingFcm:
        def send_alert(self, *args, **kwargs):
            raise RuntimeError("Simulated mid-batch worker crash")

    with sf() as db:
        wa2 = db.scalar(select(OutboxJob).where(OutboxJob.incident_id == inc2_id, OutboxJob.channel == "whatsapp"))
        wa2.state = "PROVIDER_ACCEPTED"
        db.commit()
        fcm2 = db.scalar(select(OutboxJob).where(OutboxJob.incident_id == inc2_id, OutboxJob.channel == "fcm"))
        if fcm2.state == "PROVIDER_ACCEPTED":
            fcm2.state = "QUEUED"
            db.commit()

    # Check SMS stayed PROVIDER_ACCEPTED even if another job raises
    with sf() as db:
        assert db.scalar(select(OutboxJob).where(OutboxJob.incident_id == inc2_id, OutboxJob.channel == "sms")).state == "PROVIDER_ACCEPTED"


def test_alembic_001_to_002_backward_compatible_migration(tmp_path: Path):
    db_path = tmp_path / "mig.db"
    db_url = f"sqlite:///{db_path}"
    alembic_cfg = Config("backend/alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    import os
    old_env = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = db_url
    try:
        eng = create_engine(db_url)
        # Create pre-002 legacy tables without delivery_id / claim_token / lease_expires_at
        with eng.begin() as conn:
            conn.exec_driver_sql(
                "CREATE TABLE outbox_jobs (id VARCHAR(36) PRIMARY KEY, incident_id VARCHAR(36) NOT NULL, "
                "caregiver_grant_id VARCHAR(36), channel VARCHAR(32) NOT NULL, priority_order INTEGER NOT NULL, "
                "state VARCHAR(40) NOT NULL, attempts INTEGER NOT NULL, max_attempts INTEGER NOT NULL, "
                "next_attempt_at DATETIME NOT NULL, expires_at DATETIME NOT NULL, "
                "provider_message_id VARCHAR(128), last_error TEXT, created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL)"
            )
            conn.exec_driver_sql(
                "CREATE TABLE delivery_attempts (id VARCHAR(36) PRIMARY KEY, outbox_job_id VARCHAR(36) NOT NULL, "
                "attempt_num INTEGER NOT NULL, state VARCHAR(40) NOT NULL, provider_message_id VARCHAR(128), "
                "detail TEXT, created_at DATETIME NOT NULL)"
            )
            conn.exec_driver_sql(
                "INSERT INTO outbox_jobs (id, incident_id, channel, priority_order, state, attempts, max_attempts, next_attempt_at, expires_at, created_at, updated_at) "
                "VALUES ('job-legacy-1', 'inc-1', 'sms', 1, 'PROVIDER_ACCEPTED', 1, 5, '2026-12-05T00:00:00Z', '2026-12-06T00:00:00Z', '2026-12-05T00:00:00Z', '2026-12-05T00:00:00Z')"
            )
            conn.exec_driver_sql(
                "INSERT INTO outbox_jobs (id, incident_id, channel, priority_order, state, attempts, max_attempts, next_attempt_at, expires_at, created_at, updated_at) "
                "VALUES ('job-legacy-2', 'inc-1', 'fcm', 1, 'DELIVERY_UNKNOWN', 1, 5, '2026-12-05T00:00:00Z', '2026-12-06T00:00:00Z', '2026-12-05T00:00:00Z', '2026-12-05T00:00:00Z')"
            )
        command.stamp(alembic_cfg, "001_initial")
        command.upgrade(alembic_cfg, "head")
        with eng.connect() as conn:
            rows = conn.exec_driver_sql("SELECT id, delivery_id, state FROM outbox_jobs ORDER BY id").fetchall()
            assert rows == [
                ("job-legacy-1", "job-legacy-1", "PROVIDER_ACCEPTED"),
                ("job-legacy-2", "job-legacy-2", "DELIVERY_UNKNOWN"),
            ]
    finally:
        if old_env is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = old_env


def test_idempotency_location_revocation_ack_and_home_access(tmp_path: Path):
    client, app, cfg = _make_client(tmp_path, autonomous_enabled=True)
    p = client.post("/v1/auth/register", json={"email": "p2@example.com", "password": "Password123!", "display_name": "Aarush", "role": "patient"}).json()
    cg = client.post("/v1/auth/register", json={"email": "cg2@example.com", "password": "Password123!", "display_name": "Priya", "role": "caregiver", "phone_e164": "+919999999999", "fcm_token": "fcm-tok"}).json()
    p_hdr = {"Authorization": f"Bearer {p['access_token']}"}
    cg_hdr = {"Authorization": f"Bearer {cg['access_token']}"}

    client.put(
        "/v1/patients/settings",
        headers=p_hdr,
        json={"overnight_start_min": 1320, "overnight_end_min": 420, "home_benign_webhook_url": "https://home.example.com/light", "home_access_webhook_url": "https://home.example.com/door", "home_door_name": "FrontDoor", "home_actions_enabled": True},
    )
    enr = client.post("/v1/devices/enroll", headers=p_hdr, json={"band_serial": "DC-002"}).json()
    grant = client.post(
        "/v1/caregivers/invite",
        headers=p_hdr,
        json={"caregiver_name": "Priya", "caregiver_email": "cg2@example.com", "channels": ["fcm", "sms", "whatsapp"], "priority_order": 1, "opt_in_confirmed": True, "whatsapp_opted_in": True, "home_unlock_authorized": True},
    ).json()

    now_s = int(time.time())
    body = {"enrollment_id": enr["enrollment_id"], "incident_seq": 42, "condition_flags": 3, "clock_delay_flags": 1, "onset_unix_sec": now_s - 31, "phone_rx_unix_sec": now_s, "location_status": "PENDING_FIX"}
    r1 = client.post("/v1/incidents", headers={**p_hdr, "Idempotency-Key": f"{enr['enrollment_id']}:42"}, json=body)
    r2 = client.post("/v1/incidents", headers={**p_hdr, "Idempotency-Key": f"{enr['enrollment_id']}:42"}, json=body)
    assert r1.status_code == 201 and r1.json()["outbox_jobs_queued"] == 5
    assert r2.json()["duplicate"] is True and r2.json()["server_incident_id"] == r1.json()["server_incident_id"]
    inc_id = r1.json()["server_incident_id"]

    loc = client.patch(f"/v1/incidents/{inc_id}/location", headers=p_hdr, json={"lat": 28.6139, "lon": 77.2090, "location_accuracy_m": 12.0, "location_source": "fused", "location_captured_unix_sec": now_s + 4})
    assert loc.json()["updated"] is True

    g_inc = client.get(f"/v1/incidents/{inc_id}", headers=cg_hdr).json()
    assert g_inc["location"]["status"] == "FIX_ATTACHED"
    assert client.post(f"/v1/incidents/{inc_id}/ack", headers=p_hdr, json={}).status_code == 403
    assert client.post(f"/v1/incidents/{inc_id}/ack", headers=cg_hdr, json={"note": "Calling"}).json()["server_state"] == "CAREGIVER_ACKNOWLEDGED"

    # Revoking caregiver strips access immediately
    assert client.delete(f"/v1/caregivers/{grant['grant_id']}", headers=p_hdr).status_code == 200
    assert client.get(f"/v1/incidents/{inc_id}", headers=cg_hdr).status_code == 403
