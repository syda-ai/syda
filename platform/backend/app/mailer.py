"""Outgoing email over SMTP, configured by environment variables.

    SYDA_SMTP_HOST, SYDA_SMTP_PORT (587), SYDA_SMTP_SECURITY (starttls | tls | none),
    SYDA_SMTP_USERNAME, SYDA_SMTP_PASSWORD, SYDA_EMAIL_FROM

For local development only, SYDA_EMAIL_BACKEND=console writes messages to the
server log instead of sending them.
"""

import logging
import os
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formataddr, make_msgid, parseaddr

logger = logging.getLogger(__name__)
SECURITY = ("starttls", "tls", "none")


class EmailNotConfigured(RuntimeError):
    pass


def _backend() -> str:
    return os.getenv("SYDA_EMAIL_BACKEND", "smtp").strip().lower()


def _sender() -> str:
    name, address = parseaddr(os.getenv("SYDA_EMAIL_FROM", "").strip())
    if "@" not in address:
        return ""
    return formataddr((name, address)) if name else address


def email_configured() -> bool:
    if _backend() == "console":
        return True
    return bool(os.getenv("SYDA_SMTP_HOST", "").strip() and _sender())


def send_email(to: str, subject: str, text: str, html: str | None = None) -> None:
    """Send one message. Raises EmailNotConfigured, or the SMTP error, on failure."""
    if not email_configured():
        raise EmailNotConfigured("Set SYDA_SMTP_HOST and SYDA_EMAIL_FROM to send email.")
    message = EmailMessage()
    message["From"] = _sender() or "Syda Studio <studio@localhost>"
    message["To"] = to
    message["Subject"] = subject
    message["Message-ID"] = make_msgid(domain=parseaddr(message["From"])[1].rpartition("@")[2] or None)
    message["Auto-Submitted"] = "auto-generated"
    message.set_content(text)
    if html:
        message.add_alternative(html, subtype="html")

    if _backend() == "console":
        logger.warning("SYDA_EMAIL_BACKEND=console; not sending. Email to %s:\n%s\n%s", to, subject, text)
        return

    host = os.getenv("SYDA_SMTP_HOST", "").strip()
    security = os.getenv("SYDA_SMTP_SECURITY", "starttls").strip().lower()
    if security not in SECURITY:
        raise EmailNotConfigured("SYDA_SMTP_SECURITY must be starttls, tls or none.")
    default_port = {"starttls": 587, "tls": 465, "none": 25}[security]
    port = int(os.getenv("SYDA_SMTP_PORT", "").strip() or default_port)
    username = os.getenv("SYDA_SMTP_USERNAME", "")
    password = os.getenv("SYDA_SMTP_PASSWORD", "")
    context = ssl.create_default_context()

    if security == "tls":
        client = smtplib.SMTP_SSL(host, port, timeout=20, context=context)
    else:
        client = smtplib.SMTP(host, port, timeout=20)
    with client:
        if security == "starttls":
            client.starttls(context=context)
        if username:
            client.login(username, password)
        client.send_message(message)
