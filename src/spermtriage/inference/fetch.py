"""Download and SHA-256-verify registered model weights from release assets."""

from __future__ import annotations

import logging
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path

from spermtriage.config import project_root
from spermtriage.data.download import IntegrityError
from spermtriage.inference.model_registry import ModelRegistry, RegisteredModel
from spermtriage.repro import sha256_file

log = logging.getLogger(__name__)

DEFAULT_RELEASE_TAG = "v1.0.0-paper"
DEFAULT_BASE_URL = (
    f"https://github.com/r-json/sperm-morphology-triage/releases/download/{DEFAULT_RELEASE_TAG}"
)
ENV_BASE_URL = "SPERMTRIAGE_WEIGHTS_URL"


def resolve_base_url(base_url: str | None = None) -> str:
    """Return the configured release asset base URL (without trailing slash)."""
    url = base_url or os.environ.get(ENV_BASE_URL) or DEFAULT_BASE_URL
    return url.rstrip("/")


def asset_url(entry: RegisteredModel, base_url: str | None = None) -> str:
    """Build the download URL for a registered model's weight file."""
    filename = Path(entry.weights_path).name
    return f"{resolve_base_url(base_url)}/{filename}"


def fetch_model_weights(
    entry: RegisteredModel,
    *,
    base_url: str | None = None,
    force: bool = False,
    root: Path | None = None,
    timeout: float = 60.0,
) -> Path:
    """Ensure ``entry``'s weights exist locally and match its pinned SHA-256."""
    dest = entry.resolved_weights(root or project_root())
    if dest.exists() and not force:
        digest = sha256_file(dest)
        if digest == entry.weights_sha256:
            log.info("Weights for %s already present and verified: %s", entry.id, dest)
            return dest
        log.warning(
            "Existing weights for %s have SHA-256 %s (expected %s); re-downloading.",
            entry.id,
            digest,
            entry.weights_sha256,
        )

    url = asset_url(entry, base_url=base_url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    log.info("Downloading %s -> %s", url, dest)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, open(part, "wb") as fh:
            shutil.copyfileobj(resp, fh)
    except (urllib.error.URLError, OSError) as exc:
        part.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download weights for '{entry.id}' from {url}: {exc}. "
            "Check your network connection, pass --base-url, or train locally with "
            "`spermtriage train` and `spermtriage register`."
        ) from exc

    digest = sha256_file(part)
    if digest != entry.weights_sha256:
        part.unlink(missing_ok=True)
        raise IntegrityError(
            f"Downloaded weights for '{entry.id}' from {url} have SHA-256 {digest}, "
            f"expected {entry.weights_sha256}"
        )
    part.replace(dest)
    log.info("Verified weights for %s (%s)", entry.id, digest[:12])
    return dest


def fetch_weights(
    registry: ModelRegistry,
    model_ids: list[str] | None = None,
    *,
    base_url: str | None = None,
    force: bool = False,
    root: Path | None = None,
) -> dict[str, Path]:
    """Download and verify weights for selected (or all) models in ``registry``."""
    selected = [registry.get(mid) for mid in model_ids] if model_ids else list(registry.models)
    if not selected:
        raise ValueError("No models found in registry.")
    return {
        entry.id: fetch_model_weights(entry, base_url=base_url, force=force, root=root)
        for entry in selected
    }
