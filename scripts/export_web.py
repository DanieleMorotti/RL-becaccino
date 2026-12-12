"""Exports the policy network for the local web app (web/rlBot.ts reads this file).

    python scripts/export_web.py runs/v2/latest.pt            # -> web/becaccino-rl.bin

File layout: "BRL1" | uint32 header length | JSON header | float16 little-endian tensors.
Only what is needed to play is exported (trunk, card head, trump head, and the call head of a
network trained with calls); about 4 MB.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

RL = Path(__file__).resolve().parents[1]


def main(ckpt: str, out: str | None = None):
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = payload["actor"]
    tensors, chunks, offset = [], [], 0
    for name, value in state.items():
        if name.startswith("belief_head"):
            continue
        arr = value.detach().float().numpy().astype("<f2").ravel()
        tensors.append({"name": name, "shape": list(value.shape), "offset": offset, "length": int(arr.size)})
        chunks.append(arr.tobytes())
        offset += int(arr.size)
    header = json.dumps({**payload["actor_cfg"], "tensors": tensors}).encode()
    header += b" " * (-(8 + len(header)) % 2)  # keep the tensor data 2-byte aligned
    path = Path(out) if out else RL / "web/becaccino-rl.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"BRL1" + struct.pack("<I", len(header)) + header + b"".join(chunks))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB, {offset:,} weights)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
