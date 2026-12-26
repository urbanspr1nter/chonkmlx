#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Greedy long-prompt prefill parity check, single-node or under mlx.launch.

Uses a 2600-token prompt (> index_topk) to exercise the exact sparse prefill
path and prints output token IDs for single-node vs TP2 comparison.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chonkmlx.engine import Engine
from chonkmlx.sampling import SamplingParams


def main() -> None:
    eng = Engine(os.path.expanduser("~/.chonkmlx/models/converted"),
                 max_model_len=8192, verbose=False, use_mtp=False)
    tok = eng.tokenizer
    base = tok.encode_text(
        "The quick brown fox jumps over the lazy dog. ", bos=True, eos=False)
    ids = (base * ((2600 // len(base)) + 1))[:2600]
    out = eng.generate(
        prompt_ids=ids,
        params=SamplingParams(temperature=0.0, max_tokens=4))
    if eng.tp_size == 1 or eng.tp_rank == 0:
        print(json.dumps({
            "tp_size": eng.tp_size,
            "prompt_tokens": out.prompt_tokens,
            "tokens": list(out.tokens),
            "text": out.text,
        }), flush=True)


if __name__ == "__main__":
    main()
