# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Roger Ngo

"""Minimal mmap safetensors reader/writer helpers (numpy based, BF16 aware)."""
from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path

import numpy as np

_DTYPE_MAP = {
    "BF16": ("<u2", 2, "bf16"),
    "F32": ("<f4", 4, "f32"),
    "F16": ("<f2", 2, "f16"),
    "U8": ("u1", 1, "u8"),
    "I8": ("i1", 1, "i8"),
    "I32": ("<i4", 4, "i32"),
    "I64": ("<i8", 8, "i64"),
    "F8_E4M3": ("u1", 1, "u8"),
}


class SafeTensorsFile:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self._f = open(self.path, "rb")
        self._header_len = struct.unpack("<Q", self._f.read(8))[0]
        self.header = json.loads(self._f.read(self._header_len))
        self._data_start = 8 + self._header_len
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.keys = [k for k in self.header if k != "__metadata__"]

    def has(self, name: str) -> bool:
        return name in self.header

    def info(self, name: str):
        v = self.header[name]
        return v["dtype"], tuple(v["shape"])

    def raw(self, name: str) -> np.ndarray:
        v = self.header[name]
        dtype_str, itemsize, kind = _DTYPE_MAP[v["dtype"]]
        n = int(np.prod(v["shape"])) if v["shape"] else 1
        start = self._data_start + v["data_offsets"][0]
        arr = np.frombuffer(self._mm, dtype=dtype_str, count=n, offset=start)
        return arr.reshape(v["shape"])

    def bf16_to_f32(self, name: str) -> np.ndarray:
        a = self.raw(name)
        # uint16 bits -> float32 bits
        b = a.astype(np.uint32) << 16
        return b.view(np.float32)

    def get_f32(self, name: str) -> np.ndarray:
        dt, _ = self.info(name)
        if dt == "BF16":
            return self.bf16_to_f32(name)
        return self.raw(name).astype(np.float32)

    def get_u8(self, name: str) -> np.ndarray:
        return self.raw(name)

    def close(self):
        try:
            self._mm.close()
        except Exception:
            pass
        self._f.close()


class ShardedSafeTensors:
    """Access tensors across a consolidated.safetensors.index.json layout."""

    def __init__(self, model_dir: str | Path):
        self.dir = Path(model_dir)
        idx_path = self.dir / "consolidated.safetensors.index.json"
        self.index = json.loads(idx_path.read_text())
        self.weight_map: dict[str, str] = self.index["weight_map"]
        self._files: dict[str, SafeTensorsFile] = {}

    def _file(self, shard: str) -> SafeTensorsFile:
        if shard not in self._files:
            self._files[shard] = SafeTensorsFile(self.dir / shard)
        return self._files[shard]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get_f32(self, name: str) -> np.ndarray:
        shard = self.weight_map[name]
        return self._file(shard).get_f32(name)

    def get_u8(self, name: str) -> np.ndarray:
        shard = self.weight_map[name]
        return self._file(shard).get_u8(name)

    def raw(self, name: str) -> np.ndarray:
        shard = self.weight_map[name]
        return self._file(shard).raw(name)

    def info(self, name: str):
        shard = self.weight_map[name]
        return self._file(shard).info(name)

    def close(self):
        for f in self._files.values():
            f.close()
        self._files.clear()
