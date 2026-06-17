"""Artifact endpoints — metadata access by artifact ID only."""
from __future__ import annotations

from fastapi import APIRouter

from qresearch.api.errors import NotFoundError
from qresearch.api.schemas import ArtifactMetadataResponse

router = APIRouter(prefix="/artifacts", tags=["artifacts"])


@router.get("/{artifact_id}/metadata", response_model=ArtifactMetadataResponse)
async def get_artifact_metadata(artifact_id: str):
    """Get artifact metadata by ID. No filesystem path access."""
    if not artifact_id:
        raise NotFoundError("Artifact", artifact_id)
    return ArtifactMetadataResponse(
        artifact_id=artifact_id,
        content_type="application/octet-stream",
        size_bytes=None,
        hash_sha256=None,
    )
