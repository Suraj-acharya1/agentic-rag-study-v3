from __future__ import annotations

import logging
import mimetypes
import re
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_filename(name: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", (name or "file.pdf").strip())
    return cleaned[:140] or "file.pdf"


class SupabaseStorageClient:
    """
    Lightweight REST client for Supabase Storage (free tier compatible).
    Uses httpx directly so no extra heavy SDK is required.
    When SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY is unset, all calls no-op cleanly.
    """

    def __init__(
        self,
        supabase_url: Optional[str],
        service_role_key: Optional[str],
        bucket: str = "study-pdfs",
        timeout: float = 45.0,
    ) -> None:
        self.supabase_url = (supabase_url or "").strip().rstrip("/")
        self.service_role_key = (service_role_key or "").strip()
        self.bucket = (bucket or "study-pdfs").strip() or "study-pdfs"
        self.timeout = timeout
        self._bucket_checked = False

    @property
    def enabled(self) -> bool:
        return bool(
            self.supabase_url
            and self.service_role_key
            and not self.supabase_url.startswith("your_")
            and not self.service_role_key.startswith("your_")
        )

    def _headers(self, content_type: Optional[str] = None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.service_role_key}",
            "apikey": self.service_role_key,
        }
        if content_type:
            headers["Content-Type"] = content_type
        return headers

    def build_object_path(self, user_id: str, doc_id: str, file_name: str) -> str:
        safe_user = _safe_filename(user_id or "default")
        safe_doc = _safe_filename(doc_id)
        safe_name = _safe_filename(file_name)
        return f"{safe_user}/{safe_doc}/{safe_name}"

    def _ensure_bucket(self) -> None:
        if not self.enabled or self._bucket_checked:
            return
        self._bucket_checked = True
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(
                    f"{self.supabase_url}/storage/v1/bucket/{self.bucket}",
                    headers=self._headers(),
                )
                if resp.status_code == 200:
                    return
                client.post(
                    f"{self.supabase_url}/storage/v1/bucket",
                    headers=self._headers("application/json"),
                    json={"id": self.bucket, "name": self.bucket, "public": False},
                )
        except Exception as exc:
            logger.debug("Supabase bucket check skipped: %s", exc)

    def upload_bytes(
        self,
        *,
        user_id: str,
        doc_id: str,
        file_name: str,
        data: bytes,
        content_type: Optional[str] = None,
    ) -> Optional[str]:
        if not self.enabled or not data:
            return None
        self._ensure_bucket()
        object_path = self.build_object_path(user_id, doc_id, file_name)
        mime = (
            content_type
            or mimetypes.guess_type(file_name)[0]
            or "application/octet-stream"
        )
        url = f"{self.supabase_url}/storage/v1/object/{self.bucket}/{object_path}"
        headers = self._headers(mime)
        headers["x-upsert"] = "true"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, headers=headers, content=data)
                if resp.status_code in (200, 201):
                    return object_path
                logger.warning(
                    "Supabase Storage upload HTTP %s for %s: %s",
                    resp.status_code,
                    object_path,
                    resp.text[:200],
                )
        except Exception as exc:
            logger.warning("Supabase Storage upload failed for %s: %s", object_path, exc)
        return None

    def download_bytes(self, object_path: str) -> Optional[bytes]:
        if not self.enabled or not object_path:
            return None
        clean_path = object_path.lstrip("/")
        urls = [
            f"{self.supabase_url}/storage/v1/object/authenticated/{self.bucket}/{clean_path}",
            f"{self.supabase_url}/storage/v1/object/{self.bucket}/{clean_path}",
        ]
        try:
            with httpx.Client(timeout=self.timeout) as client:
                for url in urls:
                    resp = client.get(url, headers=self._headers())
                    if resp.status_code == 200:
                        return resp.content
                    logger.warning(
                        "Supabase Storage download HTTP %s for %s (%s)",
                        resp.status_code,
                        clean_path,
                        url,
                    )
        except Exception as exc:
            logger.warning("Supabase Storage download failed for %s: %s", clean_path, exc)
        return None

    def delete_object(self, object_path: str) -> bool:
        if not self.enabled or not object_path:
            return False
        clean_path = object_path.lstrip("/")
        url = f"{self.supabase_url}/storage/v1/object/{self.bucket}/{clean_path}"
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.delete(url, headers=self._headers())
                return resp.status_code in (200, 204, 404)
        except Exception as exc:
            logger.warning("Supabase Storage delete failed for %s: %s", clean_path, exc)
            return False
