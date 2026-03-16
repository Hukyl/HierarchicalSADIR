import os
from pathlib import Path

from dotenv import dotenv_values

BASE_DIR = Path(__file__).resolve().parent.parent

config = {
    **dotenv_values(BASE_DIR / ".env"),
    **os.environ,
}

# Email / SMTP configuration
EMAIL_NOTIFICATIONS_ENABLED: bool = config.get(
    "EMAIL_NOTIFICATIONS_ENABLED", "1"
).strip().lower() not in ("0", "false", "no")
EMAIL_SMTP_HOST: str = config.get("EMAIL_SMTP_HOST", "")
EMAIL_SMTP_PORT: int = int(config.get("EMAIL_SMTP_PORT", "587"))
EMAIL_SENDER: str = config.get("EMAIL_SENDER", "")
EMAIL_PASSWORD: str = config.get("EMAIL_PASSWORD", "")
EMAIL_RECIPIENT: str = config.get("EMAIL_RECIPIENT", "")
EMAIL_WARNING_THRESHOLD_SECONDS: float = float(
    config.get("EMAIL_WARNING_THRESHOLD_SECONDS", "3600")  # 1 hour
)
