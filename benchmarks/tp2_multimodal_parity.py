#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Greedy multimodal parity check runnable single-node or under mlx.launch (TP2).

Prints prompt/output token IDs for two image prompts so single-node and TP2
runs can be compared. Example:
  python benchmarks/tp2_multimodal_parity.py --out /tmp/mm_single.json
  mlx.launch --hostfile /tmp/hostfile_jaccl.json \
    --python ~/.chonkmlx/venv/bin/python --cwd ~/.chonkmlx/engine \
    benchmarks/tp2_multimodal_parity.py --out /tmp/mm_tp2.json
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from chonkmlx.engine import Engine
from chonkmlx.sampling import SamplingParams


def _data_url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.expanduser(
        "~/.chonkmlx/models/converted"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    eng = Engine(args.weights, max_model_len=8192, verbose=False)
    fixture = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "images" / "unicorn_bunny_dalia.png"
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    arr[:112, :112] = (0, 0, 255)
    arr[:112, 112:] = (255, 0, 0)
    arr[112:, :112] = (0, 220, 0)
    arr[112:, 112:] = (255, 220, 0)
    cases = [
        ("fixture", str(fixture),
         "What word is written on the bunny's purple dress? "
         "Answer with just the word."),
        ("quadrant", _data_url(Image.fromarray(arr, "RGB")),
         "What color is the top-left quadrant? Answer with one color word."),
    ]
    results = []
    for name, url, prompt in cases:
        msgs = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": prompt}]}]
        out = eng.generate(
            messages=msgs, reasoning_effort="low",
            params=SamplingParams(temperature=0.0, max_tokens=16))
        results.append({
            "case": name,
            "tp_size": eng.tp_size,
            "prompt_tokens": out.prompt_tokens,
            "completion_tokens": out.completion_tokens,
            "tokens": list(out.tokens),
            "text": out.text,
            "reasoning": out.reasoning_content or "",
            "finish_reason": out.finish_reason,
        })
    if eng.tp_size == 1 or eng.tp_rank == 0:
        payload = {"tp_size": eng.tp_size, "results": results}
        if args.out:
            Path(args.out).write_text(json.dumps(payload, indent=2))
        print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
