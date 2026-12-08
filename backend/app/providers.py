"""Production provider adapters (FCM HTTP v1, Twilio SMS + India DLT, WhatsApp Business, Home Webhooks)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

from backend.app.config import Settings
from backend.app.security import _b64url_encode, is_allowlisted_https_url, sign_webhook_payload


@dataclass
class ProviderDispatchResult:
    state: str  # PROVIDER_ACCEPTED | PROVIDER_FAILED | DELIVERY_UNKNOWN | UNCONFIGURED_PROVIDER
    provider_message_id: str | None = None
    detail: str = ""
    reconcilable: bool = False


class FcmProvider:
    """Firebase Cloud Messaging HTTP v1 sender using service account OAuth2 JWT assertion."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.settings = settings
        self.client = client or httpx.Client(timeout=10.0)
        self._cached_token: str | None = None
        self._token_exp: int = 0

    def _get_access_token(self) -> str:
        now = int(time.time())
        if self._cached_token and now < self._token_exp - 60:
            return self._cached_token
        sa = json.loads(self.settings.fcm_service_account_json)
        header = _b64url_encode(json.dumps({"alg": "RS256", "typ": "JWT"}).encode())
        claims = _b64url_encode(
            json.dumps(
                {
                    "iss": sa["client_email"],
                    "scope": "https://www.googleapis.com/auth/firebase.messaging",
                    "aud": sa.get("token_uri", "https://oauth2.googleapis.com/token"),
                    "iat": now,
                    "exp": now + 3600,
                }
            ).encode()
        )
        signing_input = f"{header}.{claims}".encode("ascii")
        priv_key = serialization.load_pem_private_key(sa["private_key"].encode("utf-8"), password=None)
        sig = priv_key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
        jwt_assertion = f"{header}.{claims}.{_b64url_encode(sig)}"
        resp = self.client.post(
            sa.get("token_uri", "https://oauth2.googleapis.com/token"),
            data={
                "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                "assertion": jwt_assertion,
            },
        )
        resp.raise_for_status()
        tok = resp.json()
        self._cached_token = tok["access_token"]
        self._token_exp = now + int(tok.get("expires_in", 3600))
        return self._cached_token

    def send_alert(
        self,
        fcm_token: str | None,
        patient_name: str,
        incident_id: str,
        local_time_str: str,
    ) -> ProviderDispatchResult:
        if not self.settings.fcm_project_id or not self.settings.fcm_service_account_json:
            return ProviderDispatchResult("UNCONFIGURED_PROVIDER", detail="Missing FCM_PROJECT_ID or FCM_SERVICE_ACCOUNT_JSON")
        if not fcm_token:
            return ProviderDispatchResult("PROVIDER_FAILED", detail="Caregiver FCM registration token absent")

        try:
            access_token = self._get_access_token()
            # Keep lock-screen payload free of intimate medical details or precise coordinates.
            body = {
                "message": {
                    "token": fcm_token,
                    "notification": {
                        "title": f"Check-in needed: {patient_name}",
                        "body": f"An alert from {patient_name}'s wristband was not cancelled ({local_time_str}). Open the secure incident link.",
                    },
                    "data": {
                        "incident_id": incident_id,
                        "event_time": local_time_str,
                        "type": "INCIDENT_ALERT",
                    },
                    "android": {"priority": "HIGH"},
                }
            }
            url = f"https://fcm.googleapis.com/v1/projects/{self.settings.fcm_project_id}/messages:send"
            resp = self.client.post(
                url,
                headers={"Authorization": f"Bearer {access_token}"},
                json=body,
            )
            if 200 <= resp.status_code < 300:
                msg_id = resp.json().get("name")
                return ProviderDispatchResult("PROVIDER_ACCEPTED", provider_message_id=msg_id, detail="FCM accepted")
            return ProviderDispatchResult("PROVIDER_FAILED", detail=f"FCM HTTP {resp.status_code}: {resp.text[:200]}")
        except httpx.TimeoutException as exc:
            return ProviderDispatchResult("DELIVERY_UNKNOWN", detail=f"FCM timeout: {exc}", reconcilable=False)
        except Exception as exc:
            return ProviderDispatchResult("PROVIDER_FAILED", detail=f"FCM error: {exc}")


class TwilioSmsProvider:
    """Twilio SMS sender supporting Indian DLT Entity/Template IDs and idempotent status reconciliation."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.settings = settings
        self.client = client or httpx.Client(timeout=10.0)

    def send_alert(
        self,
        to_e164: str | None,
        patient_name: str,
        local_time_str: str,
        incident_link: str,
        idempotency_key: str,
    ) -> ProviderDispatchResult:
        if not (self.settings.twilio_account_sid and self.settings.twilio_auth_token and self.settings.twilio_sms_from):
            return ProviderDispatchResult("UNCONFIGURED_PROVIDER", detail="Missing Twilio SMS credentials")
        if not to_e164:
            return ProviderDispatchResult("PROVIDER_FAILED", detail="Caregiver phone_e164 absent")

        body_text = (
            f"An alert from {patient_name}'s wristband was not cancelled. "
            f"Please check in. Event at {local_time_str}. Open: {incident_link}"
        )
        form = {
            "To": to_e164,
            "From": self.settings.twilio_sms_from,
            "Body": body_text,
            "StatusCallback": f"{self.settings.app_base_url.rstrip('/')}/v1/webhooks/twilio-status?delivery_id={idempotency_key}",
        }
        if self.settings.twilio_dlt_entity_id and self.settings.twilio_dlt_template_id:
            # Optional regional DLT metadata attached when provisioned for Indian routes
            form["DltEntityId"] = self.settings.twilio_dlt_entity_id
            form["DltTemplateId"] = self.settings.twilio_dlt_template_id

        url = f"https://api.twilio.com/2010-04-01/Accounts/{self.settings.twilio_account_sid}/Messages.json"
        try:
            resp = self.client.post(
                url,
                auth=(self.settings.twilio_account_sid, self.settings.twilio_auth_token),
                headers={"Idempotency-Key": idempotency_key},
                data=form,
            )
            if 200 <= resp.status_code < 300:
                sid = resp.json().get("sid")
                return ProviderDispatchResult("PROVIDER_ACCEPTED", provider_message_id=sid, detail="Twilio SMS queued")
            return ProviderDispatchResult("PROVIDER_FAILED", detail=f"Twilio SMS HTTP {resp.status_code}: {resp.text[:200]}")
        except httpx.TimeoutException as exc:
            return ProviderDispatchResult("DELIVERY_UNKNOWN", detail=f"Twilio SMS timeout: {exc}", reconcilable=True)
        except Exception as exc:
            return ProviderDispatchResult("PROVIDER_FAILED", detail=f"Twilio SMS error: {exc}")

    def reconcile_status(self, message_sid: str) -> str | None:
        if not (self.settings.twilio_account_sid and self.settings.twilio_auth_token and message_sid):
            return None
        url = f"https://api.twilio.com/2010-04-01/Accounts/{self.settings.twilio_account_sid}/Messages/{message_sid}.json"
        try:
            resp = self.client.get(url, auth=(self.settings.twilio_account_sid, self.settings.twilio_auth_token))
            if resp.status_code == 200:
                return resp.json().get("status")
        except Exception:
            return None
        return None


class TwilioWhatsAppProvider:
    """Twilio WhatsApp Business template sender (approved template SID required)."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.settings = settings
        self.client = client or httpx.Client(timeout=10.0)

    def send_template_alert(
        self,
        to_e164: str | None,
        opted_in: bool,
        patient_name: str,
        local_time_str: str,
        incident_link: str,
        idempotency_key: str,
    ) -> ProviderDispatchResult:
        if not (
            self.settings.twilio_account_sid
            and self.settings.twilio_auth_token
            and self.settings.twilio_whatsapp_from
            and self.settings.whatsapp_template_sid
        ):
            return ProviderDispatchResult("UNCONFIGURED_PROVIDER", detail="Missing WhatsApp Business credentials or approved template SID")
        if not opted_in:
            return ProviderDispatchResult("PROVIDER_FAILED", detail="Caregiver has not opted in to WhatsApp Business alerts")
        if not to_e164:
            return ProviderDispatchResult("PROVIDER_FAILED", detail="Caregiver phone_e164 absent")

        to_wa = to_e164 if to_e164.startswith("whatsapp:") else f"whatsapp:{to_e164}"
        from_wa = (
            self.settings.twilio_whatsapp_from
            if self.settings.twilio_whatsapp_from.startswith("whatsapp:")
            else f"whatsapp:{self.settings.twilio_whatsapp_from}"
        )
        form = {
            "To": to_wa,
            "From": from_wa,
            "ContentSid": self.settings.whatsapp_template_sid,
            "ContentVariables": json.dumps({"1": patient_name, "2": local_time_str, "3": incident_link}),
            "StatusCallback": f"{self.settings.app_base_url.rstrip('/')}/v1/webhooks/twilio-status?delivery_id={idempotency_key}",
        }
        url = f"https://api.twilio.com/2010-04-01/Accounts/{self.settings.twilio_account_sid}/Messages.json"
        try:
            resp = self.client.post(
                url,
                auth=(self.settings.twilio_account_sid, self.settings.twilio_auth_token),
                headers={"Idempotency-Key": idempotency_key},
                data=form,
            )
            if 200 <= resp.status_code < 300:
                sid = resp.json().get("sid")
                return ProviderDispatchResult("PROVIDER_ACCEPTED", provider_message_id=sid, detail="WhatsApp template queued")
            return ProviderDispatchResult("PROVIDER_FAILED", detail=f"WhatsApp HTTP {resp.status_code}: {resp.text[:200]}")
        except httpx.TimeoutException as exc:
            return ProviderDispatchResult("DELIVERY_UNKNOWN", detail=f"WhatsApp timeout: {exc}", reconcilable=True)
        except Exception as exc:
            return ProviderDispatchResult("PROVIDER_FAILED", detail=f"WhatsApp error: {exc}")


class HomeWebhookProvider:
    """Allowlisted signed HTTPS home automation dispatcher (redirects disabled)."""

    def __init__(self, settings: Settings, client: httpx.Client | None = None) -> None:
        self.settings = settings
        # follow_redirects=False blocks open-redirect exfiltration
        self.client = client or httpx.Client(timeout=8.0, follow_redirects=False)

    def dispatch(
        self,
        url: str | None,
        event_id: str,
        action_type: str,
        payload: dict,
    ) -> ProviderDispatchResult:
        if not url:
            return ProviderDispatchResult("UNCONFIGURED_PROVIDER", detail="Home webhook URL not configured")
        if not self.settings.webhook_signing_secret:
            return ProviderDispatchResult("UNCONFIGURED_PROVIDER", detail="WEBHOOK_SIGNING_SECRET missing")
        if not is_allowlisted_https_url(url, self.settings):
            return ProviderDispatchResult("PROVIDER_FAILED", detail="Webhook URL is not HTTPS or not in HOME_WEBHOOK_ALLOWED_HOSTS")

        ts = int(datetime.now(timezone.utc).timestamp())
        body_bytes = json.dumps({"event_id": event_id, "action": action_type, **payload}, separators=(",", ":")).encode("utf-8")
        sig = sign_webhook_payload(self.settings.webhook_signing_secret, ts, event_id, body_bytes)
        try:
            resp = self.client.post(
                url,
                content=body_bytes,
                headers={
                    "Content-Type": "application/json",
                    "X-DiaControl-Signature": sig,
                    "Idempotency-Key": event_id,
                },
            )
            if 300 <= resp.status_code < 400:
                return ProviderDispatchResult("PROVIDER_FAILED", detail=f"Redirect blocked (HTTP {resp.status_code})")
            if 200 <= resp.status_code < 300:
                return ProviderDispatchResult("PROVIDER_ACCEPTED", provider_message_id=event_id, detail="Webhook accepted")
            return ProviderDispatchResult("PROVIDER_FAILED", detail=f"Webhook HTTP {resp.status_code}")
        except httpx.TimeoutException as exc:
            return ProviderDispatchResult("DELIVERY_UNKNOWN", detail=f"Webhook timeout: {exc}")
        except Exception as exc:
            return ProviderDispatchResult("PROVIDER_FAILED", detail=f"Webhook error: {exc}")
