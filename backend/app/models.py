"""SQLAlchemy 2.0 relational models for DiaControl backend and transactional outbox."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    BigInteger,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    display_name: Mapped[str] = mapped_column(String(120))
    role: Mapped[str] = mapped_column(String(32), default="patient")  # patient | caregiver
    password_hash: Mapped[str] = mapped_column(String(255))
    fcm_token: Mapped[str | None] = mapped_column(String(512), nullable=True)
    phone_e164: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DeviceEnrollment(Base):
    __tablename__ = "device_enrollments"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    patient_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    band_serial: Mapped[str] = mapped_column(String(64), index=True)
    enrollment_epoch: Mapped[int] = mapped_column(Integer, default=1)
    secret_hash: Mapped[str] = mapped_column(String(128))
    model_set_revision: Mapped[int] = mapped_column(Integer, default=1)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    last_sync_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class PatientSettings(Base):
    __tablename__ = "patient_settings"
    patient_id: Mapped[str] = mapped_column(ForeignKey("users.id"), primary_key=True)
    overnight_start_min: Mapped[int] = mapped_column(Integer, default=22 * 60)
    overnight_end_min: Mapped[int] = mapped_column(Integer, default=7 * 60)
    timezone_name: Mapped[str] = mapped_column(String(64), default="Asia/Kolkata")
    location_sharing_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    home_benign_webhook_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    home_access_webhook_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    home_door_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    home_actions_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class CaregiverGrant(Base):
    __tablename__ = "caregiver_grants"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    patient_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    caregiver_user_id: Mapped[str | None] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)
    caregiver_name: Mapped[str] = mapped_column(String(120))
    caregiver_phone_e164: Mapped[str | None] = mapped_column(String(32), nullable=True)
    caregiver_fcm_token: Mapped[str | None] = mapped_column(String(512), nullable=True)
    channels_json: Mapped[str] = mapped_column(String(255), default='["fcm","sms"]')  # ordered primary/fallback
    priority_order: Mapped[int] = mapped_column(Integer, default=1)  # 1 = primary, 2+ = backup
    location_granted: Mapped[bool] = mapped_column(Boolean, default=True)
    opt_in_confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    whatsapp_opted_in: Mapped[bool] = mapped_column(Boolean, default=False)
    home_unlock_authorized: Mapped[bool] = mapped_column(Boolean, default=False)
    revoked: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Incident(Base):
    __tablename__ = "incidents"
    __table_args__ = (
        UniqueConstraint("enrollment_id", "incident_seq", name="uq_incident_dedup"),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    patient_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    enrollment_id: Mapped[str] = mapped_column(ForeignKey("device_enrollments.id"), index=True)
    incident_seq: Mapped[int] = mapped_column(BigInteger, nullable=False)
    episode_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    condition_flags: Mapped[int] = mapped_column(Integer, nullable=False)
    clock_delay_flags: Mapped[int] = mapped_column(Integer, default=0)
    model_set_revision: Mapped[int] = mapped_column(Integer, default=1)
    onset_unix_sec: Mapped[int] = mapped_column(BigInteger, default=0)
    phone_rx_unix_sec: Mapped[int] = mapped_column(BigInteger, default=0)
    server_state: Mapped[str] = mapped_column(String(40), default="SERVER_ACCEPTED")
    is_delayed: Mapped[bool] = mapped_column(Boolean, default=False)
    late_wearer_cancelled: Mapped[bool] = mapped_column(Boolean, default=False)

    # Location (belongs to the paired phone, never continuous tracking)
    lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    location_accuracy_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    location_source: Mapped[str | None] = mapped_column(String(32), nullable=True)
    location_captured_unix_sec: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    location_status: Mapped[str] = mapped_column(String(40), default="UNAVAILABLE")

    # Caregiver acknowledgment (authenticated caregiver action only)
    acknowledged_by_user_id: Mapped[str | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ack_note: Mapped[str | None] = mapped_column(String(255), nullable=True)
    opaque_access_token_hash: Mapped[str] = mapped_column(String(128))
    token_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class OutboxJob(Base):
    __tablename__ = "outbox_jobs"
    __table_args__ = (
        UniqueConstraint("incident_id", "caregiver_grant_id", "channel", name="uq_outbox_recipient_channel"),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    delivery_id: Mapped[str] = mapped_column(String(36), unique=True, index=True, default=new_id)
    incident_id: Mapped[str] = mapped_column(ForeignKey("incidents.id"), index=True)
    caregiver_grant_id: Mapped[str | None] = mapped_column(ForeignKey("caregiver_grants.id"), nullable=True, index=True)
    channel: Mapped[str] = mapped_column(String(32))  # fcm | sms | whatsapp | home_benign | home_access_request
    priority_order: Mapped[int] = mapped_column(Integer, default=1)
    state: Mapped[str] = mapped_column(String(40), default="QUEUED", index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=5)
    next_attempt_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    claim_token: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    claimed_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    provider_message_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class DeliveryAttempt(Base):
    __tablename__ = "delivery_attempts"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    outbox_job_id: Mapped[str] = mapped_column(ForeignKey("outbox_jobs.id"), index=True)
    claim_token: Mapped[str | None] = mapped_column(String(36), nullable=True)
    attempt_num: Mapped[int] = mapped_column(Integer)
    state: Mapped[str] = mapped_column(String(40))
    provider_message_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class HomeAccessRequest(Base):
    __tablename__ = "home_access_requests"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    incident_id: Mapped[str] = mapped_column(ForeignKey("incidents.id"), index=True)
    patient_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    door_name: Mapped[str] = mapped_column(String(120))
    state: Mapped[str] = mapped_column(String(40), default="ACCESS_REQUESTED")
    approved_by_caregiver_id: Mapped[str | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    provider_confirmation_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
