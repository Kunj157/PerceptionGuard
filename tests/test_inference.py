import hashlib

import pytest

from src.inference import ensure_weights


def test_ensure_weights_accepts_matching_hash(tmp_path):
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    assert ensure_weights(weights, url="unused://", sha256=digest) == weights


def test_ensure_weights_rejects_changed_file(tmp_path):
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="SHA-256"):
        ensure_weights(weights, url="unused://", sha256="0" * 64)
