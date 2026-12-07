"""In-memory blob store and job records for the job-storage tests."""

from typing import Any

from lumilake_server.records import JobRecord
from lumilake_server.utils.lumid_data_client import BlobNotFound


class MemBlobStore:
    """In-memory drop-in for the lumid_data_client put_blob/get_blob seam."""

    def __init__(self) -> None:
        self.store: dict[str, tuple[bytes, str]] = {}

    def put_blob(self, key: str, body: bytes, content_type: str) -> None:
        self.store[key] = (body, content_type)

    def get_blob(self, key: str) -> tuple[bytes, str]:
        if key not in self.store:
            raise BlobNotFound(key)
        return self.store[key]


def job_record(job_id: str, **changes: Any) -> JobRecord:
    return JobRecord(
        job_id=job_id,
        status=changes.pop("status", "pending"),
        submitted_at=changes.pop("submitted_at", "2026-01-01T00:00:00+00:00"),
        inputs={},
        output_location=changes.pop(
            "output_location", {"g": {"type": "s3", "prefix": "out/"}}
        ),
        org_id=changes.pop("org_id", "test-org"),
        user_id=changes.pop("user_id", "test-user"),
        **changes,
    )
