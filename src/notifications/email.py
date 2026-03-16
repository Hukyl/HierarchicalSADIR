import logging
import platform
import smtplib
import time
import traceback
from email.message import EmailMessage

logger = logging.getLogger(__name__)


class EmailNotificationService:
    def __init__(
        self,
        *,
        enabled: bool,
        smtp_host: str,
        smtp_port: int,
        sender: str,
        password: str,
        recipient: str,
    ):
        self._enabled = enabled
        self._smtp_host = smtp_host
        self._smtp_port = smtp_port
        self._sender = sender
        self._password = password
        self._recipient = recipient

        self._script_name: str | None = None
        self._context: dict = {}
        self._start_time: float = 0.0

    @property
    def is_configured(self) -> bool:
        if not self._enabled:
            return False
        return bool(
            self._smtp_host and self._sender and self._password and self._recipient
        )

    def configure_run(self, script_name: str, **context) -> "EmailNotificationService":
        """Set per-run params, return self for use as context manager."""
        self._script_name = script_name
        self._context = context
        return self

    def __enter__(self) -> "EmailNotificationService":
        self._start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if not self.is_configured:
            return False

        duration = time.time() - self._start_time

        if exc_type is not None:
            self._send_script_error(duration)
        else:
            self._send_script_success(duration)

        return False

    def _send_script_success(self, duration: float) -> None:
        host = platform.node()
        plat = f"{platform.system()} {platform.release()}"

        body_lines = [
            f"Script: {self._script_name}",
            "Status: SUCCESS",
            f"Duration: {self._format_duration(duration)}",
            f"Host: {host}",
            f"Platform: {plat}",
        ]
        if self._context:
            body_lines.append("\nContext:")
            for key, value in self._context.items():
                body_lines.append(f"  {key}: {value}")

        try:
            self._send_email(f"[SUCCESS] {self._script_name}", "\n".join(body_lines))
        except Exception:
            logger.warning("Failed to send success notification email", exc_info=True)

    def _send_script_error(self, duration: float) -> None:
        host = platform.node()
        plat = f"{platform.system()} {platform.release()}"
        tb = traceback.format_exc()

        body_lines = [
            f"Script: {self._script_name}",
            "Status: FAILED",
            f"Duration: {self._format_duration(duration)}",
            f"Host: {host}",
            f"Platform: {plat}",
        ]
        if self._context:
            body_lines.append("\nContext:")
            for key, value in self._context.items():
                body_lines.append(f"  {key}: {value}")
        body_lines.append(f"\nError:\n{tb}")

        try:
            self._send_email(f"[FAILED] {self._script_name}", "\n".join(body_lines))
        except Exception:
            logger.warning(
                "Failed to send failure notification email", exc_info=True
            )

    def send_experiment_duration_warning(
        self,
        *,
        decorrelation: str,
        clustering: str,
        current_experiment: int,
        total_experiments: int,
        duration_seconds: float,
    ) -> None:
        """Send a warning email about a long-running experiment. No-ops if not configured."""
        if not self.is_configured:
            return

        formatted = self._format_duration(duration_seconds)
        subject = (
            f"Experiment #{current_experiment}/{total_experiments} took {formatted}"
        )
        body = (
            f"Experiment #{current_experiment} of {total_experiments} "
            f"took longer than expected.\n\n"
            f"Decorrelation: {decorrelation}\n"
            f"Clustering: {clustering}\n"
            f"Duration: {formatted} ({duration_seconds:.1f}s)\n"
        )

        try:
            self._send_email(f"[WARNING] {subject}", body)
        except Exception:
            logger.warning(
                "Failed to send warning notification email", exc_info=True
            )

    def _send_email(self, subject: str, body: str) -> None:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self._sender
        msg["To"] = self._recipient
        msg.set_content(body)

        with smtplib.SMTP(self._smtp_host, self._smtp_port, timeout=30) as server:
            server.starttls()
            server.login(self._sender, self._password)
            server.send_message(msg)

    @staticmethod
    def _format_duration(seconds: float) -> str:
        hours, remainder = divmod(int(seconds), 3600)
        minutes, secs = divmod(remainder, 60)
        parts = []
        if hours:
            parts.append(f"{hours}h")
        if minutes:
            parts.append(f"{minutes}m")
        parts.append(f"{secs}s")
        return " ".join(parts)
