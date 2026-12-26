#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Environment-driven entry point used by scripts/run_server.sh / launchd.

Works for both single-node and TP2 (mlx.launch invokes this same script on every
rank).  All runtime knobs come from CHONKMLX_* environment variables so the
same script serves interactive use, launchd, and mlx.launch.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chonkmlx.cli import main  # noqa: E402


def _truthy(v: str | None) -> bool:
    return str(v or "").strip().lower() in ("1", "true", "yes", "on")


def main_entry():
    env = os.environ
    weights = env.get(
        "CHONKMLX_WEIGHTS",
        str(Path.home() / ".chonkmlx" / "models" / "converted"))
    av = ["--weights", weights]
    if env.get("CHONKMLX_TOKENIZER"):
        av += ["--tokenizer", env["CHONKMLX_TOKENIZER"]]
    if env.get("CHONKMLX_MAX_MODEL_LEN"):
        av += ["--max-model-len", env["CHONKMLX_MAX_MODEL_LEN"]]
    if env.get("CHONKMLX_APPROX_PREFILL"):
        av += ["--approx-prefill", env["CHONKMLX_APPROX_PREFILL"]]
    if env.get("CHONKMLX_APPROX_THRESHOLD"):
        av += ["--approx-threshold", env["CHONKMLX_APPROX_THRESHOLD"]]
    if _truthy(env.get("CHONKMLX_MTP")) or _truthy(env.get("CHONKMLX_USE_MTP")):
        av.append("--use-mtp")
    if _truthy(env.get("CHONKMLX_STRIP_REASONING")):
        av.append("--strip-reasoning")
    if env.get("CHONKMLX_MTP_DEPTH"):
        av += ["--mtp-depth", env["CHONKMLX_MTP_DEPTH"]]
    av += [
        "serve",
        "--host", env.get("CHONKMLX_HOST", "127.0.0.1"),
        "--port", env.get("CHONKMLX_PORT", "8000"),
    ]
    return main(av)


if __name__ == "__main__":
    raise SystemExit(main_entry())
