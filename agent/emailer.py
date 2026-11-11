from __future__ import annotations

import json
import logging
import mimetypes
import os
import re
import shutil
import smtplib
import ssl
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Callable, Iterable

# Stay well below Gmail's 25 MB message ceiling because MIME/base64 encoding
# increases the size of file attachments. Bigger runs go through private Drive links.
MAX_ATTACHMENT_BYTES = 16 * 1024 * 1024
DRIVE_LINK_THRESHOLD_BYTES = MAX_ATTACHMENT_BYTES
logger = logging.getLogger(__name__)

# --- SMTP upload tuning -----------------------------------------------------
# Python applies the socket timeout to the WHOLE TLS upload of the message body.
# A fixed 45 s therefore kills any ~20 MB email on a normal home upstream link and
# smtplib reports it as "SMTPServerDisconnected: Server not connected".
# So: short timeout for connect/login, and a timeout that scales with message size
# for the actual upload.
SMTP_CONNECT_TIMEOUT_SECONDS = 30
SMTP_MIN_SEND_TIMEOUT_SECONDS = 120
SMTP_MAX_SEND_TIMEOUT_SECONDS = 1800
SMTP_ASSUMED_MIN_UPLOAD_BYTES_PER_SEC = 40 * 1024   # plan for a slow ~320 kbit/s upstream
SMTP_SEND_ATTEMPTS = 4
# Above this raw size the non-report files are compressed into one ZIP before sending.
EMAIL_BUNDLE_THRESHOLD_BYTES = 4 * 1024 * 1024
EMAIL_BUNDLE_NAME = "datapilot_data_files.zip"


class EmailDeliveryError(RuntimeError):
    def __init__(self, message: str, drive_folder_url: str | None = None):
        super().__init__(message)
        self.drive_folder_url = drive_folder_url


def parse_recipients(value: str | Iterable[str]) -> list[str]:
    """Parse comma/semicolon/newline-separated addresses and remove duplicates."""
    raw_values = [value] if isinstance(value, str) else list(value)
    candidates: list[str] = []
    for raw in raw_values:
        if not isinstance(raw, str):
            raise ValueError("Recipient emails must be text addresses separated by commas, semicolons, or new lines.")
        candidates.extend(part.strip() for part in re.split(r"[,;\r\n]+", raw) if part.strip())

    if not candidates:
        raise ValueError(
            "Enter at least one recipient email, e.g. name@example.com, other@example.com."
        )

    recipients: list[str] = []
    seen: set[str] = set()
    for address in candidates:
        if not re.fullmatch(r"[^@\s,;<>]+@[^@\s,;<>]+\.[^@\s,;<>]+", address):
            raise ValueError(
                f"Invalid recipient email {address!r}. Separate valid addresses with commas, semicolons, or new lines."
            )
        key = address.casefold()
        if key not in seen:
            recipients.append(address)
            seen.add(key)
    return recipients


def _attachment_priority(path: Path) -> tuple[int, int, str]:
    """Keep reports and schema image ahead of larger data exports."""
    suffix = path.suffix.lower()
    if suffix in {".pdf", ".docx"} or path.name.lower() == "model_schema.png":
        priority = 0
    elif suffix in {".json", ".dax", ".sql", ".py", ".md", ".log"}:
        priority = 1
    else:
        priority = 2
    return priority, path.stat().st_size, path.name.lower()


def _prepare_attachments(
    attachments: Iterable[str | Path],
) -> tuple[list[Path], list[Path]]:
    paths = [Path(raw_path) for raw_path in attachments]
    if not paths:
        raise ValueError("There are no generated files to send.")
    for path in paths:
        if not path.is_file() or not os.access(path, os.R_OK):
            raise FileNotFoundError(f"Email attachment is missing or unreadable: {path.name}")

    if sum(path.stat().st_size for path in paths) <= MAX_ATTACHMENT_BYTES:
        return paths, []

    selected: list[Path] = []
    omitted: list[Path] = []
    remaining = MAX_ATTACHMENT_BYTES
    for path in sorted(paths, key=_attachment_priority):
        size = path.stat().st_size
        if size <= remaining:
            selected.append(path)
            remaining -= size
        else:
            omitted.append(path)
    if not selected:
        raise ValueError("No generated file fits the safe email attachment limit.")
    return selected, omitted


def build_message(
    recipient: str | Iterable[str],
    subject: str,
    body: str,
    attachments: list[str | Path],
) -> EmailMessage:
    recipients = parse_recipients(recipient)
    message = EmailMessage()
    sender = os.getenv("EMAIL_FROM") or os.getenv("SMTP_USER", "")
    if not sender:
        raise ValueError("EMAIL_FROM or SMTP_USER is required to send the email.")
    message["From"] = sender
    if len(recipients) == 1:
        message["To"] = recipients[0]
    else:
        # Keep recipients' addresses private from one another.
        message["To"] = "undisclosed-recipients:;"
        message["Bcc"] = ", ".join(recipients)
    message["Subject"] = subject
    message.set_content(body)

    total_bytes = 0
    for raw_path in attachments:
        path = Path(raw_path)
        if not path.is_file() or not os.access(path, os.R_OK):
            raise FileNotFoundError(f"Email attachment is missing or unreadable: {path.name}")
        total_bytes += path.stat().st_size
        if total_bytes > MAX_ATTACHMENT_BYTES:
            raise ValueError("Email attachments exceed the safe 16 MiB attachment limit.")
        mime, _ = mimetypes.guess_type(str(path))
        major, minor = (mime or "application/octet-stream").split("/", 1)
        message.add_attachment(
            path.read_bytes(), maintype=major, subtype=minor, filename=path.name,
        )
    return message


def _open_smtp_connection(
    host: str, configured_port: int, username: str, password: str,
) -> tuple[smtplib.SMTP, int]:
    """Connect + STARTTLS/SSL + login. Tries the configured port, then 587, then 465."""
    ports_to_try = list(dict.fromkeys([configured_port, 587, 465]))
    connection_errors: list[str] = []
    context = ssl.create_default_context()

    for candidate_port in ports_to_try:
        candidate = None
        try:
            if candidate_port == 465:
                candidate = smtplib.SMTP_SSL(
                    host, candidate_port, timeout=SMTP_CONNECT_TIMEOUT_SECONDS, context=context,
                )
                candidate.ehlo()
            else:
                candidate = smtplib.SMTP(host, candidate_port, timeout=SMTP_CONNECT_TIMEOUT_SECONDS)
                candidate.ehlo()
                if not candidate.has_extn("starttls"):
                    raise smtplib.SMTPException("SMTP server did not offer STARTTLS")
                candidate.starttls(context=context)
                candidate.ehlo()
            candidate.login(username, password)
            return candidate, candidate_port
        except smtplib.SMTPAuthenticationError:
            if candidate is not None:
                try:
                    candidate.close()
                except Exception:
                    pass
            raise RuntimeError(
                "Gmail authentication failed. SMTP_PASS must be a Google App Password, "
                "not your normal Gmail password."
            ) from None
        except (smtplib.SMTPException, OSError, TimeoutError, ssl.SSLError) as exc:
            connection_errors.append(f"port {candidate_port}: {type(exc).__name__}: {exc}")
            if candidate is not None:
                try:
                    candidate.close()
                except Exception:
                    pass

    detail = "; ".join(connection_errors) or "no SMTP port could be reached"
    raise RuntimeError(
        f"Could not connect and authenticate to {host} on ports {', '.join(map(str, ports_to_try))}. "
        f"Details: {detail}. Check network/firewall access and Gmail App Password settings."
    )


def _send_message_via_smtp(message: EmailMessage, recipients: list[str]) -> None:
    host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    try:
        configured_port = int(os.getenv("SMTP_PORT", "587"))
    except ValueError as exc:
        raise ValueError("SMTP_PORT must be an integer.") from exc
    username = os.getenv("SMTP_USER", "")
    password = os.getenv("SMTP_PASS", "")
    if not username or not password:
        raise ValueError("SMTP_USER and SMTP_PASS are required. Use a Google App Password.")

    # Size the upload timeout from the real message size (base64 included).
    try:
        message_bytes = len(message.as_bytes())
    except Exception:
        message_bytes = MAX_ATTACHMENT_BYTES
    send_timeout = int(min(
        SMTP_MAX_SEND_TIMEOUT_SECONDS,
        max(SMTP_MIN_SEND_TIMEOUT_SECONDS,
            message_bytes / SMTP_ASSUMED_MIN_UPLOAD_BYTES_PER_SEC + 30),
    ))
    message_mb = message_bytes / (1024 * 1024)

    last_error: Exception | None = None
    last_port: int | None = None

    for attempt in range(1, SMTP_SEND_ATTEMPTS + 1):
        # Auth / connect failures raise RuntimeError here and are NOT retried.
        retry_port = (465 if last_port == 587 else 587) if last_port is not None else configured_port
        server, port = _open_smtp_connection(host, retry_port, username, password)
        last_port = port
        try:
            sock = getattr(server, "sock", None)
            if sock is not None:
                sock.settimeout(send_timeout)   # generous timeout only for the upload itself
            refused = server.send_message(message, to_addrs=recipients)
            if refused:
                accepted = [address for address in recipients if address not in refused]
                accepted_text = ", ".join(accepted) if accepted else "none"
                raise RuntimeError(
                    "SMTP accepted the message for " + accepted_text
                    + " but rejected: " + ", ".join(refused)
                )
            return  # success
        except smtplib.SMTPRecipientsRefused:
            raise RuntimeError("Gmail rejected all recipient addresses; submission was not confirmed.") from None
        except smtplib.SMTPResponseException as exc:
            # The server answered with an explicit code. 4xx = temporary -> retry. 5xx = permanent.
            if 400 <= exc.smtp_code < 500:
                last_error = exc
                logger.warning("SMTP temporary error on attempt %d/%d: %s", attempt, SMTP_SEND_ATTEMPTS, exc)
            else:
                text = exc.smtp_error.decode("utf-8", "replace") if isinstance(exc.smtp_error, bytes) else str(exc.smtp_error)
                raise RuntimeError(
                    f"The SMTP server rejected the email ({exc.smtp_code}): {text[:300]}. "
                    f"Message size was {message_mb:.1f} MB (Gmail limit is 25 MB)."
                ) from None
        except RuntimeError:
            raise
        except (smtplib.SMTPException, OSError, TimeoutError) as exc:
            # Includes SMTPServerDisconnected ("Server not connected") and socket timeouts.
            last_error = exc
            logger.warning(
                "SMTP upload failed on attempt %d/%d (port %s, %.1f MB, timeout %ss): %s: %s",
                attempt, SMTP_SEND_ATTEMPTS, port, message_mb, send_timeout, type(exc).__name__, exc,
            )
        finally:
            try:
                server.quit()
            except Exception:
                try:
                    server.close()
                except Exception:
                    pass

        if attempt < SMTP_SEND_ATTEMPTS:
            time.sleep(2 * attempt)

    raise RuntimeError(
        f"SMTP disconnected while submitting on port {last_port} after {SMTP_SEND_ATTEMPTS} attempts "
        f"(message size {message_mb:.1f} MB, upload timeout {send_timeout}s). "
        f"Details: {type(last_error).__name__}: {last_error}. "
        "Check your internet connection, and temporarily disable antivirus 'email/web shield' "
        "or VPN, then try again."
    )


def _upload_drive_bundle(
    paths: list[Path],
    recipients: list[str],
    notify: Callable[[str, int, int, str], None],
) -> dict[str, Any]:
    """Compress a large run outside outputs/ and upload one resumable Drive file."""
    from .drive_delivery import upload_and_share_run

    total_bytes = sum(path.stat().st_size for path in paths)
    processed = 0
    run_label = re.sub(r"[^A-Za-z0-9._-]+", "_", paths[0].parent.name).strip("._-")
    archive_name = f"{run_label or 'datapilot'}_deliverables.zip"

    names = [path.name.casefold() for path in paths]
    if len(names) != len(set(names)):
        raise ValueError("Output files have duplicate names and cannot be bundled safely.")

    # Keep temporary data in the user's local temp directory, outside OneDrive.
    # OneDrive can otherwise briefly lock newly-created ZIPs while syncing them.
    temp_dir = Path(tempfile.mkdtemp(prefix="datapilot_drive_"))
    archive_path = temp_dir / archive_name
    try:
        notify("package", 0, max(1, total_bytes), "Compressing all output files into one temporary Drive package…")
        with zipfile.ZipFile(
            archive_path, mode="w", compression=zipfile.ZIP_DEFLATED,
            compresslevel=1, allowZip64=True,
        ) as archive:
            for index, path in enumerate(paths, start=1):
                archive.write(path, arcname=path.name)
                processed += path.stat().st_size
                notify(
                    "package", processed, max(1, total_bytes),
                    f"Packaged {index}/{len(paths)} files for Drive delivery",
                )

        archive_size = archive_path.stat().st_size
        notify("drive_upload", 0, max(1, archive_size), "Uploading one compressed package to Google Drive…")
        drive_result = upload_and_share_run(
            [archive_path], recipients, progress_callback=notify
        )
        drive_result.update({
            "bundled": True,
            "archive_name": archive_name,
            "archive_size_bytes": archive_size,
            "drive_file_count": drive_result["file_count"],
            "file_count": len(paths),
            "files": [path.name for path in paths],
            "total_bytes": total_bytes,
        })
        return drive_result
    finally:
        # Retrying handles short Windows antivirus/indexer locks. Cleanup failure
        # must not turn a successful Drive upload into a failed email submission.
        for attempt in range(8):
            try:
                shutil.rmtree(temp_dir)
                break
            except FileNotFoundError:
                break
            except PermissionError as exc:
                if attempt == 7:
                    logger.warning(
                        "Could not remove temporary Drive package directory %s after retries: %s",
                        temp_dir, exc,
                    )
                    break
                time.sleep(min(0.25 * (attempt + 1), 1.5))
            except OSError as exc:
                logger.warning(
                    "Could not remove temporary Drive package directory %s: %s",
                    temp_dir, exc,
                )
                break

def _is_report_file(path: Path) -> bool:
    return path.suffix.lower() in {".pdf", ".docx"} or path.name.lower() == "model_schema.png"


def _bundle_for_email(paths: list[Path], temp_dir: Path) -> tuple[list[Path], str | None]:
    """Keep reports as separate attachments; compress the other files into one ZIP.

    Only used when the run is big enough for the upload to be slow/fragile. The ZIP is
    used only if it really makes the email smaller. Returns (files_to_attach, zip_name).
    """
    total = sum(path.stat().st_size for path in paths)
    if total <= EMAIL_BUNDLE_THRESHOLD_BYTES:
        return paths, None
    reports = [path for path in paths if _is_report_file(path)]
    data_files = [path for path in paths if not _is_report_file(path)]
    if len(data_files) < 2:
        return paths, None
    names = [path.name.casefold() for path in data_files]
    if len(names) != len(set(names)):
        return paths, None

    archive = temp_dir / EMAIL_BUNDLE_NAME
    with zipfile.ZipFile(archive, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in sorted(data_files, key=lambda item: item.name.lower()):
            bundle.write(path, arcname=path.name)

    bundled = reports + [archive]
    if sum(path.stat().st_size for path in bundled) >= total:
        return paths, None
    return bundled, archive.name


def submit_email(
    recipient: str | Iterable[str],
    attachments: list[str | Path],
    outdir: str | Path,
    dry_run: bool = False,
    progress_callback: Callable[[str, int, int, str], None] | None = None,
) -> dict[str, Any]:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    recipients = parse_recipients(recipient)
    paths = [Path(raw_path) for raw_path in attachments]
    if not paths:
        raise ValueError("There are no generated files to send.")
    for path in paths:
        if not path.is_file() or not os.access(path, os.R_OK):
            raise FileNotFoundError(f"Generated file is missing or unreadable: {path.name}")

    total_bytes = sum(path.stat().st_size for path in paths)
    drive_result: dict[str, Any] | None = None
    omitted_names: list[str] = []

    def notify(phase: str, current: int, total: int, message: str) -> None:
        if progress_callback:
            try:
                progress_callback(phase, current, total, message)
            except Exception:
                pass
    attachment_paths: list[Path] = []
    bundle_name: str | None = None

    if dry_run:
        attachment_paths, omitted_paths = _prepare_attachments(paths)
        omitted_names = [path.name for path in omitted_paths]
        body = ["Your DataPilot AI analysis is complete.",
                f"Dry run only: {len(attachment_paths)} output file(s) would be attached."]
        if omitted_names:
            body.extend(["Large files would use private Google Drive link delivery:",
                         *[f"- {name}" for name in omitted_names]])
        message = build_message(recipients, "DataPilot AI: your analytics reports are ready",
                                "\n".join(body), attachment_paths)
        preview = out / "email_preview.eml"
        preview.write_bytes(message.as_bytes())
        status = "dry_run_not_sent"
    else:
        # Fail fast on SMTP configuration before uploading large files to Drive.
        if not os.getenv("SMTP_USER", "").strip() or not os.getenv("SMTP_PASS", "").strip():
            raise ValueError("SMTP_USER and SMTP_PASS are required. Use a Google App Password.")
        drive_mode = total_bytes > DRIVE_LINK_THRESHOLD_BYTES
        if drive_mode:
            drive_result = _upload_drive_bundle(paths, recipients, notify)
            body = [
                "Your DataPilot AI analysis is complete.",
                f"All {len(paths)} output files are bundled in {drive_result['archive_name']}.",
                "The package is in a private Google Drive folder shared with the requested recipient(s) as viewers.",
                "Open the output folder:",
                drive_result["folder_url"],
            ]
            message = build_message(
                recipients, "DataPilot AI: your output files are ready in Google Drive",
                "\n".join(body), [],
            )
        else:
            # build_message() reads every file into memory, so the temporary ZIP can be
            # deleted as soon as the message object exists.
            with tempfile.TemporaryDirectory(prefix="datapilot_mail_", ignore_cleanup_errors=True) as tmp:
                to_attach, bundle_name = _bundle_for_email(paths, Path(tmp))
                attachment_paths, omitted_paths = _prepare_attachments(to_attach)
                omitted_names = [path.name for path in omitted_paths]
                body = ["Your DataPilot AI analysis is complete.",
                        f"Attached: {len(attachment_paths)} file(s)."]
                if bundle_name:
                    body.append(
                        f"The data files and charts are compressed inside {bundle_name}; "
                        "extract it to open them."
                    )
                message = build_message(
                    recipients, "DataPilot AI: your analytics reports are ready",
                    "\n".join(body), attachment_paths,
                )

        notify("email_submit", 0, 1, f"Submitting one email to {len(recipients)} recipient(s)…")
        try:
            _send_message_via_smtp(message, recipients)
            notify("email_submit", 1, 1, "Email accepted by the SMTP server")
        except Exception as exc:
            if drive_result:
                raise EmailDeliveryError(
                    "All output files were uploaded to Drive and shared with the requested recipients, "
                    f"but the email link could not be submitted. Details: {exc}",
                    drive_folder_url=drive_result["folder_url"],
                ) from exc
            raise
        status = "drive_link_submitted" if drive_result else "submitted_to_smtp"
        preview = None

    result = {
        "status": status,
        "recipient": recipients[0] if len(recipients) == 1 else ", ".join(recipients),
        "recipients": recipients,
        "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
        "attachments": [path.name for path in attachment_paths],
        "included_files": (
            drive_result["files"] if drive_result
            else [path.name for path in paths if path.name not in set(omitted_names)] if bundle_name
            else [path.name for path in attachment_paths]
        ),
        "email_bundle": bundle_name,
        "omitted_files": omitted_names,
        "drive_delivery": drive_result,
        "zipped": bool(drive_result and drive_result.get("bundled")),
        "email_count": 1 if not dry_run else 0,
        "preview_file": str(preview) if preview else None,
        "delivery_confirmed": False,
    }
    (out / "email_status.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result