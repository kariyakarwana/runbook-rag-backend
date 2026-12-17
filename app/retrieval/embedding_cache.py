import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from app.ingestion.models import Chunk


CACHE_VERSION = 1


def build_manifest(
    chunks: list[Chunk],
    *,
    model_name: str,
    model_revision: str,
    dimensions: int,
    encoder_version: str,
) -> dict:
    """Describe exactly which document embeddings the cache contains."""
    if not chunks:
        raise ValueError("At least one chunk is required")

    if not model_name or not model_revision or not encoder_version:
        raise ValueError("Model and encoder versions must be specified")

    if dimensions <= 0:
        raise ValueError("dimensions must be greater than zero")

    return {
        "cache_version": CACHE_VERSION,
        "model_name": model_name,
        "model_revision": model_revision,
        "encoder_version": encoder_version,
        "dimensions": dimensions,
        "normalize_embeddings": True,
        "dtype": "float32",
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "content_hash": sha256(
                    chunk.content.encode("utf-8")
                ).hexdigest(),
            }
            for chunk in chunks
        ],
    }


def serialize_manifest(manifest: dict) -> str:
    """Produce a stable representation for hashing and comparison."""
    return json.dumps(
        manifest,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def cache_path(directory: Path, manifest: dict) -> Path:
    fingerprint = sha256(
        serialize_manifest(manifest).encode("utf-8")
    ).hexdigest()

    return directory / f"{fingerprint}.npz"


def validate_embeddings(
    embeddings: np.ndarray,
    manifest: dict,
) -> None:
    expected_shape = (
        len(manifest["chunks"]),
        manifest["dimensions"],
    )

    if embeddings.shape != expected_shape:
        raise ValueError("Cached embedding shape does not match the manifest")

    if embeddings.dtype != np.dtype("float32"):
        raise ValueError("Embeddings must use float32")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain non-finite values")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-4, rtol=1e-4):
        raise ValueError("Embeddings must be normalized")


def save_embeddings(
    directory: Path,
    manifest: dict,
    embeddings: np.ndarray,
) -> Path:
    validate_embeddings(embeddings, manifest)
    directory.mkdir(parents=True, exist_ok=True)

    destination = cache_path(directory, manifest)
    temporary_path = None

    try:
        # Write beside the destination so replacement stays on one filesystem.
        with NamedTemporaryFile(
            dir=directory,
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)

            np.savez_compressed(
                temporary,
                embeddings=embeddings,
                manifest=np.array(serialize_manifest(manifest)),
            )

        # Close the temporary file before replacement, including on Windows.
        os.replace(temporary_path, destination)

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return destination


def load_embeddings(
    directory: Path,
    manifest: dict,
) -> np.ndarray | None:
    path = cache_path(directory, manifest)

    if not path.exists():
        return None

    with np.load(path, allow_pickle=False) as stored:
        saved_manifest = stored["manifest"].item()

        if saved_manifest != serialize_manifest(manifest):
            raise ValueError("Cached manifest does not match the request")

        embeddings = stored["embeddings"].copy()

    validate_embeddings(embeddings, manifest)

    return embeddings