"""Refuse access to local datasets and stored outputs from tests and their subprocesses.

``tests/conftest.py`` installs the guard in the test process and puts this folder on
``PYTHONPATH``, so every spawned Python process installs it at start-up. Opening,
listing, globbing and ``stat`` are refused. Native code is outside its reach.
"""

import os
import sys

FORBIDDEN_VARIABLE = "POSE_VERIFICATION_FORBIDDEN_ROOTS"
ALLOWED_VARIABLE = "POSE_VERIFICATION_ALLOWED_FILES"
EVENTS = frozenset({"open", "os.listdir", "os.scandir", "glob.glob", "glob.glob/2", "shutil.copyfile"})


class ForbiddenDataAccess(BaseException):
    """Not an ``Exception``, so code under test cannot treat it as an unreadable file."""


def _paths(variable):
    return tuple(item for item in os.environ.get(variable, "").split(os.pathsep) if item)


def is_forbidden(path, forbidden, allowed) -> bool:
    if not isinstance(path, (str, bytes, os.PathLike)):
        return False
    full = os.path.normpath(os.path.join(os.getcwd(), os.fsdecode(path)))
    # The usual macOS volume ignores case, so another spelling names the same file.
    folded = full.casefold()
    if folded in {item.casefold() for item in allowed}:
        return False
    return any(
        folded == root.casefold() or folded.startswith(root.casefold() + os.sep) for root in forbidden
    )


def install() -> None:
    forbidden, allowed = _paths(FORBIDDEN_VARIABLE), _paths(ALLOWED_VARIABLE)
    if not forbidden or getattr(sys, "_data_access_guard", False):
        return
    sys._data_access_guard = True

    def refuse(event, path):
        if is_forbidden(path, forbidden, allowed):
            raise ForbiddenDataAccess(f"{event} is forbidden in tests: {os.fsdecode(path)}")

    def hook(event, arguments):
        if event in EVENTS and arguments:
            refuse(event, arguments[0])

    def guarded(name, original):
        def call(path, *args, **kwargs):
            refuse(name, path)
            return original(path, *args, **kwargs)

        return call

    sys.addaudithook(hook)
    # ``stat`` raises no audit event.
    os.stat = guarded("os.stat", os.stat)
    os.lstat = guarded("os.lstat", os.lstat)


install()
