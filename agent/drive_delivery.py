from __future__ import annotations

import mimetypes
import os
import re
import socket
import threading
import time
from queue import Empty, Queue
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.file"
PROJECT_DIR = Path(__file__).resolve().parent.parent


class DriveDeliveryError(RuntimeError):
    """Raised when Drive OAuth, upload, or recipient sharing fails."""

    def __init__(self, message: str, drive_folder_url: str | None = None):
        super().__init__(message)
        self.drive_folder_url = drive_folder_url


def _configured_path(env_name: str, default: str) -> Path:
    raw = os.getenv(env_name, default).strip() or default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (PROJECT_DIR / path).resolve()


def _drive_service() -> Any:
    try:
        import httplib2
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_httplib2 import AuthorizedHttp
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise DriveDeliveryError(
            "Google Drive packages are missing. Run: "
            ".\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt"
        ) from exc

    client_secrets = _configured_path("GOOGLE_DRIVE_CLIENT_SECRETS", "credentials.json")
    token_path = _configured_path("GOOGLE_DRIVE_TOKEN", "token.json")
    if not client_secrets.is_file():
        raise DriveDeliveryError(
            "This run is larger than the safe Gmail attachment limit. To email it, "
            "enable Google Drive API, create a Desktop OAuth credential, save its JSON "
            f"as {client_secrets}, and retry. See Google's Drive API Python quickstart."
        )

    credentials = None
    if token_path.is_file():
        try:
            credentials = Credentials.from_authorized_user_file(str(token_path), [DRIVE_SCOPE])
        except (ValueError, OSError):
            credentials = None

    try:
        token_changed = False
        if credentials and credentials.expired and credentials.refresh_token:
            credentials.refresh(Request())
            token_changed = True
        if not credentials or not credentials.valid:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(client_secrets), [DRIVE_SCOPE]
            )
            credentials = flow.run_local_server(port=0)
            token_changed = True
        if token_changed or not token_path.is_file():
            token_path.parent.mkdir(parents=True, exist_ok=True)
            token_path.write_text(credentials.to_json(), encoding="utf-8")
        try:
            timeout_seconds = int(os.getenv("DRIVE_HTTP_TIMEOUT_SECONDS", "240"))
        except ValueError as exc:
            raise DriveDeliveryError("DRIVE_HTTP_TIMEOUT_SECONDS must be an integer.") from exc
        timeout_seconds = max(60, min(timeout_seconds, 600))
        # Drive uses HTTP 308 for "Resume Incomplete" during a resumable
        # upload. httplib2 also treats 308 as a redirect and then requires a
        # Location header, which Drive does not send on these progress replies.
        # Let googleapiclient receive 308 so HttpRequest.next_chunk can read the
        # Range header and continue the upload. Keep other redirect handling.
        transport = httplib2.Http(timeout=timeout_seconds)
        redirect_codes = getattr(transport, "redirect_codes", None)
        if redirect_codes is not None and 308 in redirect_codes:
            transport.redirect_codes = frozenset(
                code for code in redirect_codes if code != 308
            )
        authorized_http = AuthorizedHttp(credentials, http=transport)
        return build("drive", "v3", http=authorized_http, cache_discovery=False)
    except Exception as exc:
        raise DriveDeliveryError(
            "Google Drive sign-in/API setup failed. Confirm Drive API is enabled, "
            "the OAuth Desktop credentials are valid, and your account is added as "
            f"an OAuth test user. Details: {type(exc).__name__}: {exc}"
        ) from exc


def _normalize_recipients(value: str | Iterable[str]) -> list[str]:
    raw_values = [value] if isinstance(value, str) else list(value)
    candidates: list[str] = []
    for raw in raw_values:
        if not isinstance(raw, str):
            raise DriveDeliveryError("Drive recipients must be email addresses.")
        candidates.extend(part.strip() for part in re.split(r"[,;\r\n]+", raw) if part.strip())

    if not candidates:
        raise DriveDeliveryError("Enter at least one recipient email address.")

    recipients: list[str] = []
    seen: set[str] = set()
    for address in candidates:
        if not re.fullmatch(r"[^@\s,;<>]+@[^@\s,;<>]+\.[^@\s,;<>]+", address):
            raise DriveDeliveryError(f"Invalid Drive recipient email: {address!r}.")
        key = address.casefold()
        if key not in seen:
            recipients.append(address)
            seen.add(key)
    return recipients


def upload_and_share_run(
    files: list[str | Path],
    recipient: str | Iterable[str],
    run_label: str = "DataPilot AI outputs",
    progress_callback: Callable[[str, int, int, str], None] | None = None,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Upload output files concurrently, then share one private folder.

    Each worker owns its own Google API service/client because the underlying
    HTTP transport is not shared across threads. Progress notifications run on
    the caller thread so UI consumers can update safely.
    """
    recipients = _normalize_recipients(recipient)
    try:
        from googleapiclient.http import MediaIoBaseUpload
    except ImportError as exc:
        raise DriveDeliveryError(
            "Install Google Drive packages from requirements.txt first."
        ) from exc

    paths = [Path(item) for item in files]
    if not paths:
        raise DriveDeliveryError("There are no generated files to upload to Google Drive.")
    for path in paths:
        if not path.is_file():
            raise DriveDeliveryError(f"Output file is missing: {path.name}")

    def notify(phase: str, current: int, total: int, message: str) -> None:
        if progress_callback:
            try:
                progress_callback(phase, current, total, message)
            except Exception:
                # UI progress must never interrupt a valid Drive delivery.
                pass

    total_bytes = sum(path.stat().st_size for path in paths)
    progress_total = max(1, total_bytes)
    notify("drive_upload", 0, progress_total, "Connecting to Google Drive…")

    service = _drive_service()
    stamp = datetime.now().strftime("%Y-%m-%d %H-%M-%S")
    folder_name = f"{run_label} - {stamp}"
    folder = service.files().create(
        body={"name": folder_name, "mimeType": "application/vnd.google-apps.folder"},
        fields="id,name,webViewLink",
    ).execute(num_retries=3)
    folder_id = folder["id"]

    # Resumable upload progress is reported by bytes so large files visibly move
    # even when the run contains only a few files.
    worker_state = threading.local()
    byte_progress: Queue[int] = Queue()

    def upload_one(index: int, path: Path) -> tuple[int, str, str, int]:
        worker_service = getattr(worker_state, "service", None)
        if worker_service is None:
            worker_service = _drive_service()
            worker_state.service = worker_service

        mime_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        response = None
        reported = 0
        transient_failures = 0
        # Keep the file stream open only while the resumable request is active.
        # Explicit context management is important on Windows, where an open ZIP
        # cannot be deleted from the temporary directory.
        with path.open("rb") as upload_stream:
            media = MediaIoBaseUpload(
                upload_stream,
                mimetype=mime_type,
                chunksize=16 * 1024 * 1024,
                resumable=True,
            )
            request = worker_service.files().create(
                body={"name": path.name, "parents": [folder_id]},
                media_body=media,
                fields="id,name,size",
            )

            while response is None:
                try:
                    status, response = request.next_chunk(num_retries=5)
                    transient_failures = 0
                except (TimeoutError, socket.timeout, ConnectionError):
                    transient_failures += 1
                    if transient_failures > 4:
                        raise
                    # Retry the same resumable request; Drive confirms the last accepted
                    # byte range, so a read timeout does not restart the whole file.
                    time.sleep(min(2 ** transient_failures, 8))
                    continue
                if status is not None and status.resumable_progress is not None:
                    sent = int(status.resumable_progress)
                    if sent > reported:
                        byte_progress.put(sent - reported)
                        reported = sent

        file_size = path.stat().st_size
        if file_size > reported:
            byte_progress.put(file_size - reported)
        return index, path.name, response.get("id", ""), file_size

    configured_workers = max_workers
    if configured_workers is None:
        try:
            configured_workers = int(os.getenv("DRIVE_UPLOAD_WORKERS", "4"))
        except ValueError as exc:
            raise DriveDeliveryError("DRIVE_UPLOAD_WORKERS must be an integer.") from exc
    workers = max(1, min(configured_workers, 8, len(paths)))

    future_metadata: dict[Any, tuple[int, Path]] = {}
    uploaded_by_index: dict[int, tuple[str, str, int]] = {}
    upload_errors: list[str] = []
    completed = 0
    bytes_sent = 0

    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="drive-upload"
    ) as pool:
        pending = set()
        for index, path in enumerate(paths):
            future = pool.submit(upload_one, index, path)
            future_metadata[future] = (index, path)
            pending.add(future)

        while pending:
            done, pending = wait(
                pending, timeout=0.5, return_when=FIRST_COMPLETED
            )
            made_progress = False
            while True:
                try:
                    bytes_sent += byte_progress.get_nowait()
                    made_progress = True
                except Empty:
                    break

            for future in done:
                index, path = future_metadata[future]
                try:
                    result_index, name, file_id, file_size = future.result()
                    uploaded_by_index[result_index] = (name, file_id, file_size)
                except Exception as exc:
                    upload_errors.append(
                        f"{path.name}: {type(exc).__name__}: {exc}"
                    )
                completed += 1
                made_progress = True

            if made_progress:
                if total_bytes:
                    current = min(bytes_sent, total_bytes)
                    message = (
                        f"Uploaded {current / (1024 * 1024):.1f} / "
                        f"{total_bytes / (1024 * 1024):.1f} MB; "
                        f"{completed}/{len(paths)} files complete"
                    )
                    notify("drive_upload", current, progress_total, message)
                else:
                    notify(
                        "drive_upload",
                        completed,
                        max(1, len(paths)),
                        f"{completed}/{len(paths)} empty files uploaded",
                    )

    uploaded_records = [
        uploaded_by_index[index] for index in sorted(uploaded_by_index)
    ]
    uploaded = [record[0] for record in uploaded_records]
    if upload_errors:
        folder_url = folder.get("webViewLink") or f"https://drive.google.com/drive/folders/{folder_id}"
        raise DriveDeliveryError(
            f"Google Drive upload completed {len(uploaded)} of {len(paths)} files; "
            + "; ".join(upload_errors[:5])
            + (" …" if len(upload_errors) > 5 else "")
            + f". The Drive folder is available at {folder_url}.",
            drive_folder_url=folder_url,
        )

    public_link = os.getenv("DATAPILOT_DRIVE_PUBLIC_LINK", "").strip().casefold() in {"1", "true", "yes"}
    try:
        if public_link:
            notify("drive_share", 0, 1, "Enabling public viewer access by server configuration…")
            service.permissions().create(
                fileId=folder_id,
                body={
                    "type": "anyone",
                    "role": "reader",
                    "allowFileDiscovery": False,
                },
                fields="id",
            ).execute(num_retries=3)
            notify("drive_share", 1, 1, "The Drive folder is viewable by anyone with its link")
        else:
            for index, address in enumerate(recipients, start=1):
                service.permissions().create(
                    fileId=folder_id,
                    body={
                        "type": "user",
                        "role": "reader",
                        "emailAddress": address,
                    },
                    sendNotificationEmail=False,
                    fields="id",
                ).execute(num_retries=3)
                notify("drive_share", index, len(recipients), f"Granted folder access to {index}/{len(recipients)} recipients")
    except Exception as exc:
        folder_url = folder.get("webViewLink") or f"https://drive.google.com/drive/folders/{folder_id}"
        action = "public link access" if public_link else "recipient-only access"
        raise DriveDeliveryError(
            f"All {len(paths)} output files were uploaded, but Google Drive could not configure {action}. "
            f"Check your Drive sharing policy. The uploaded folder is at {folder_url}. "
            f"Details: {type(exc).__name__}: {exc}",
            drive_folder_url=folder_url,
        ) from exc

    notify(
        "email_submit",
        0,
        1,
        "Drive upload finished; submitting one email to all recipients…",
    )
    folder_url = folder.get("webViewLink") or (
        f"https://drive.google.com/drive/folders/{folder_id}"
    )
    return {
        "folder_id": folder_id,
        "folder_name": folder_name,
        "folder_url": folder_url,
        "files": uploaded,
        "file_count": len(uploaded),
        "total_bytes": sum(record[2] for record in uploaded_records),
        "shared_with": "anyone with the link" if public_link else "listed recipients",
        "shared_with_recipients": recipients,
        "sharing": "anyone_with_link_reader" if public_link else "restricted_recipient_readers",
        "upload_workers": workers,
    }
