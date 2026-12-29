"""Apply one-thread numerical library limits before NumPy or native imports."""

from __future__ import annotations

import os

THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def apply_thread_limits(environ: dict[str, str] | None = None) -> dict[str, str]:
    target = os.environ if environ is None else environ
    for name, value in THREAD_ENV.items():
        target[name] = value
    return {name: str(target.get(name)) for name in THREAD_ENV}
