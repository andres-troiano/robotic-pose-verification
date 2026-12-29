from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))

from pose_verification.cli import reconstruct_features

from feature_fixtures import locked_identity_record


@pytest.fixture
def stand_in_identities(monkeypatch):
    monkeypatch.setattr(reconstruct_features, "verify_locked_identities", locked_identity_record)
