"""Which Voxel is running: the name, package version and git commit that records carry."""

import os
import shutil
import subprocess
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _git(*args: str) -> str | None:
    if (git := shutil.which("git")) is None:
        return None
    try:
        done = subprocess.run(  # noqa: S603 - resolved executable, fixed argument list, and no shell
            [git, "-C", str(Path(__file__).parent), *args], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


@cache
def _software_at_first_call() -> tuple[str | None, str, bool | None]:
    try:
        package_version = version("vxl")
    except PackageNotFoundError:
        package_version = None
    commit, dirty = os.environ.get("VOXEL_GIT_COMMIT"), None
    # An installed copy can sit inside some other project's checkout; only a repository that tracks this
    # file is Voxel's own.
    if not commit and _git("ls-files", "--error-unmatch", Path(__file__).name) is not None:
        commit = _git("rev-parse", "HEAD")
        status = _git("status", "--porcelain", "--untracked-files=no")
        dirty = None if status is None else bool(status)
    return package_version, commit or "unknown", dirty


def software_version() -> dict[str, str | bool | None]:
    """The running Voxel's name, package version, git commit and whether its checkout has local changes.

    Looked up at the first call in a process and the same from then on. A long-running process calls this
    when it starts, so that records it writes days later name the code it loaded and not whatever its
    checkout holds by then.

    ``commit`` is ``VOXEL_GIT_COMMIT`` when set (for installs without a checkout), else the checkout's
    ``HEAD``, else ``"unknown"``. ``dirty`` is ``None`` when there is no checkout to compare against.
    """
    package_version, commit, dirty = _software_at_first_call()
    return {"name": "voxel", "version": package_version, "commit": commit, "dirty": dirty}
