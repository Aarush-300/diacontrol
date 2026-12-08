"""Backend runtime and provider configuration (all secrets injected at deployment time)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./diacontrol_dev.db")
    jwt_secret: str = os.getenv("JWT_SECRET", "")
    webhook_signing_secret: str = os.getenv("WEBHOOK_SIGNING_SECRET", "")
    app_base_url: str = os.getenv("APP_BASE_URL", "https://api.diacontrol.example.com")

    # Clinical/product release gate: disabled until verification is commissioned
    autonomous_medical_alerts_enabled: bool = (
        os.getenv("RELEASE_AUTONOMOUS_MEDICAL_ALERTS_ENABLED", "false").lower() == "true"
    )

    # Freshness policy (seconds)
    max_urgent_age_sec: int = int(os.getenv("MAX_URGENT_AGE_SEC", "900"))
    max_accept_age_sec: int = int(os.getenv("MAX_ACCEPT_AGE_SEC", "86400"))
    home_action_max_age_sec: int = int(os.getenv("HOME_ACTION_MAX_AGE_SEC", "300"))

    # FCM HTTP v1
    fcm_project_id: str = os.getenv("FCM_PROJECT_ID", "")
    fcm_service_account_json: str = os.getenv("FCM_SERVICE_ACCOUNT_JSON", "")

    # Twilio SMS (including India DLT registration parameters)
    twilio_account_sid: str = os.getenv("TWILIO_ACCOUNT_SID", "")
    twilio_auth_token: str = os.getenv("TWILIO_AUTH_TOKEN", "")
    twilio_sms_from: str = os.getenv("TWILIO_SMS_FROM", "")
    twilio_dlt_entity_id: str = os.getenv("TWILIO_DLT_ENTITY_ID", "")
    twilio_dlt_template_id: str = os.getenv("TWILIO_DLT_TEMPLATE_ID", "")

    # Twilio WhatsApp Business (approved template SID required)
    twilio_whatsapp_from: str = os.getenv("TWILIO_WHATSAPP_FROM", "")
    whatsapp_template_sid: str = os.getenv("WHATSAPP_TEMPLATE_SID", "")

    # Allowlisted HTTPS hostnames for patient-opted home webhooks (comma-separated)
    home_webhook_allowed_hosts: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            h.strip().lower()
            for h in os.getenv("HOME_WEBHOOK_ALLOWED_HOSTS", "").split(",")
            if h.strip()
        )
    )

    def provider_readiness(self) -> dict[str, dict]:
        fcm_missing = [
            k
            for k, v in (
                ("FCM_PROJECT_ID", self.fcm_project_id),
                ("FCM_SERVICE_ACCOUNT_JSON", self.fcm_service_account_json),
            )
            if not v
        ]
        sms_missing = [
            k
            for k, v in (
                ("TWILIO_ACCOUNT_SID", self.twilio_account_sid),
                ("TWILIO_AUTH_TOKEN", self.twilio_auth_token),
                ("TWILIO_SMS_FROM", self.twilio_sms_from),
            )
            if not v
        ]
        wa_missing = [
            k
            for k, v in (
                ("TWILIO_ACCOUNT_SID", self.twilio_account_sid),
                ("TWILIO_AUTH_TOKEN", self.twilio_auth_token),
                ("TWILIO_WHATSAPP_FROM", self.twilio_whatsapp_from),
                ("WHATSAPP_TEMPLATE_SID", self.whatsapp_template_sid),
            )
            if not v
        ]
        return {
            "fcm": {"ready": len(fcm_missing) == 0, "missing_env": fcm_missing},
            "sms": {
                "ready": len(sms_missing) == 0,
                "missing_env": sms_missing,
                "india_dlt_configured": bool(self.twilio_dlt_entity_id and self.twilio_dlt_template_id),
            },
            "whatsapp": {"ready": len(wa_missing) == 0, "missing_env": wa_missing},
            "home_webhook": {
                "ready": bool(self.home_webhook_allowed_hosts and self.webhook_signing_secret),
                "allowed_hosts": list(self.home_webhook_allowed_hosts),
            },
        }


def get_settings() -> Settings:
    return Settings()
