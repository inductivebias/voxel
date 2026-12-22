import pytest

from vxl._utils import software
from vxl._utils.software import software_version


def test_software_version_configured_commit_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOXEL_GIT_COMMIT", "0123abc")
    software._software_at_first_call.cache_clear()
    try:
        assert software_version()["commit"] == "0123abc"
        monkeypatch.setenv("VOXEL_GIT_COMMIT", "set-after-the-first-call")
        assert software_version()["commit"] == "0123abc", "the answer is fixed at the first call"
        software_version()["commit"] = "changed by a caller"
        assert software_version()["commit"] == "0123abc", "each caller gets its own copy"
    finally:
        software._software_at_first_call.cache_clear()
