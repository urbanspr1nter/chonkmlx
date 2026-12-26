#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Verify the pinned ChonkMLX Mac runtime (versions + tested libmlx patch)."""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import sys
from pathlib import Path

EXPECTED = {
    "mlx": "0.33.0",
    "numpy": "2.5.5",
    "pillow": "13.0.0",
    "opencv-python-headless": "5.1.0.95",
    "mistral_common": "2.0.0rc1",
}
TESTED_LIBMLX_MD5 = "b887ecf56453f48ba74ac6fa0e5f3fd0"


def main() -> int:
    bad = 0
    for name, want in EXPECTED.items():
        try:
            got = md.version(name)
        except md.PackageNotFoundError:
            got = "MISSING"
        ok = got == want
        print(f"{'OK ' if ok else 'BAD'} {name}: {got} (want {want})")
        if not ok:
            bad += 1
    try:
        dist = md.distribution("mlx")
        lib = Path(dist.locate_file("mlx/lib/libmlx.dylib"))
        if lib.exists():
            digest = hashlib.md5(lib.read_bytes()).hexdigest()
            status = "OK " if digest == TESTED_LIBMLX_MD5 else "WARN"
            print(f"{status} libmlx.dylib: {digest} "
                  f"(tested patched {TESTED_LIBMLX_MD5})")
        else:
            print(f"WARN libmlx.dylib not found under {lib}")
    except Exception as e:  # noqa: BLE001
        print(f"WARN could not inspect libmlx: {e}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
