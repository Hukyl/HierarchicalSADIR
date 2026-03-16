from unittest.mock import patch

import pytest

from .email import EmailNotificationService


def _make_service(
    *,
    enabled=True,
    smtp_host="smtp.example.com",
    sender="a@b.com",
    password="pass",
    recipient="c@d.com",
):
    return EmailNotificationService(
        enabled=enabled,
        smtp_host=smtp_host,
        smtp_port=587,
        sender=sender,
        password=password,
        recipient=recipient,
    )


@patch.object(EmailNotificationService, "_send_email")
def test_skips_when_notifications_disabled(mock_send):
    # Arrange
    svc = _make_service(enabled=False)

    # Act
    with svc.configure_run("test_script"):
        pass

    # Assert
    mock_send.assert_not_called()


@patch.object(EmailNotificationService, "_send_email")
def test_skips_when_credentials_empty(mock_send):
    # Arrange
    svc = _make_service(smtp_host="", sender="", password="", recipient="")

    # Act
    with svc.configure_run("test_script"):
        pass

    # Assert
    mock_send.assert_not_called()


@patch.object(EmailNotificationService, "_send_email")
def test_sends_success_email(mock_send):
    # Arrange
    svc = _make_service()

    # Act
    with svc.configure_run("test_script", dataset="scidocs"):
        pass

    # Assert
    mock_send.assert_called_once()
    subject, body = mock_send.call_args[0]
    assert "[SUCCESS] test_script" == subject
    assert "dataset: scidocs" in body


@patch.object(EmailNotificationService, "_send_email")
def test_sends_failure_email_and_reraises(mock_send):
    # Arrange
    svc = _make_service()

    # Act & Assert
    with pytest.raises(ValueError, match="boom"):
        with svc.configure_run("test_script"):
            raise ValueError("boom")

    subject, body = mock_send.call_args[0]
    assert "[FAILED] test_script" == subject
    assert "ValueError: boom" in body


@patch.object(
    EmailNotificationService,
    "_send_email",
    side_effect=OSError("connection refused"),
)
def test_smtp_failure_does_not_mask_success(mock_send):
    # Arrange
    svc = _make_service()

    result = None
    # Act - should not raise even though _send_email fails
    with svc.configure_run("test_script"):
        result = 1 + 1

    # Assert
    assert result == 2
    mock_send.assert_called_once()


@patch.object(EmailNotificationService, "_send_email")
def test_send_experiment_duration_warning(mock_send):
    # Arrange
    svc = _make_service()

    # Act
    svc.send_experiment_duration_warning(
        decorrelation="orthogonal",
        clustering="kmeans",
        current_experiment=3,
        total_experiments=10,
        duration_seconds=725.0,
    )

    # Assert
    mock_send.assert_called_once()
    subject, body = mock_send.call_args[0]
    assert "[WARNING]" in subject
    assert "#3/10" in subject
    assert "12m 5s" in subject
    assert "orthogonal" in body
    assert "kmeans" in body
    assert "725.0" in body


@patch.object(EmailNotificationService, "_send_email")
def test_send_experiment_duration_warning_noop_when_not_configured(mock_send):
    # Arrange
    svc = _make_service(enabled=False)

    # Act
    svc.send_experiment_duration_warning(
        decorrelation="orthogonal",
        clustering="kmeans",
        current_experiment=1,
        total_experiments=5,
        duration_seconds=900.0,
    )

    # Assert
    mock_send.assert_not_called()


@patch.object(
    EmailNotificationService,
    "_send_email",
    side_effect=OSError("connection refused"),
)
def test_send_experiment_duration_warning_swallows_smtp_error(mock_send):
    # Arrange
    svc = _make_service()

    # Act - should not raise
    svc.send_experiment_duration_warning(
        decorrelation="orthogonal",
        clustering="kmeans",
        current_experiment=1,
        total_experiments=5,
        duration_seconds=900.0,
    )

    # Assert
    mock_send.assert_called_once()


def test_format_duration_seconds_only():
    # Arrange
    seconds = 45.0

    # Act
    result = EmailNotificationService._format_duration(seconds)

    # Assert
    assert result == "45s"


def test_format_duration_minutes_and_seconds():
    # Arrange
    seconds = 125.0

    # Act
    result = EmailNotificationService._format_duration(seconds)

    # Assert
    assert result == "2m 5s"


def test_format_duration_hours_minutes_seconds():
    # Arrange
    seconds = 3661.0

    # Act
    result = EmailNotificationService._format_duration(seconds)

    # Assert
    assert result == "1h 1m 1s"
