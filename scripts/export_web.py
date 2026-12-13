"""Exports the policy network for the local web app (web/rlBot.ts reads this file).

    python scripts/export_web.py runs/v2/latest.pt                     # int8 -> web/becaccino-rl.bin
    python scripts/export_web.py runs/v2/latest.pt out.bin --fp16      # float16, twice the size

File layout: magic | uint32 header length | JSON header | tensor data, little-endian.
- "BRL2" (default): every matrix as int8 with one float16 scale per output row (weight = q * scale),
  vectors (biases, norms) as float16. The header gives each tensor's dtype and byte offsets.
  It plays the same as the full network (EXPERIMENTS Q1) at half the size of float16.
- "BRL1" (--fp16): every tensor as float16; offsets counted in float16 values.
Only what is needed to play is exported (trunk, card head, trump head, and the call head of a
network trained with calls); about 2.3 MB in int8 for the 512 x 3 network.
"""
import json
import struct
import sys
from pathlib import Path

import torch

RL = Path(__file__).resolve().parents[1]


def quantize_rows(w: torch.Tensor):
    """int8 values and float16 scales, one per output row (symmetric, no zero point)."""
    scale = (w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127).half()
    q = (w / scale.float()).round().clamp(-127, 127).to(torch.int8)
    return q, scale.squeeze(1)


def main(ckpt: str, out: str | None = None, fp16: bool = False):
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    tensors, chunks, offset = [], [], 0
    for name, value in payload["actor"].items():
        if name.startswith("belief_head"):
            continue
        w = value.detach().float()
        info = {"name": name, "shape": list(w.shape), "length": w.numel()}
        if fp16 or w.dim() < 2:
            data = w.numpy().astype("<f2").tobytes()
            info.update(dtype="f16", offset=offset // 2 if fp16 else offset)
        else:
            q, scale = quantize_rows(w)
            data = q.numpy().tobytes()
            info.update(dtype="i8", offset=offset, scaleOffset=offset + len(data))
            data += scale.numpy().astype("<f2").tobytes()
        tensors.append(info)
        chunks.append(data)
        offset += len(data)
    header = json.dumps({**payload["actor_cfg"], "tensors": tensors}).encode()
    header += b" " * (-(8 + len(header)) % 2)  # keep the tensor data 2-byte aligned
    path = Path(out) if out else RL / "web/becaccino-rl.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write((b"BRL1" if fp16 else b"BRL2") + struct.pack("<I", len(header)) + header + b"".join(chunks))
    n = sum(t["length"] for t in tensors)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB, {n:,} weights, {'float16' if fp16 else 'int8'})")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--fp16"]
    main(*args[:2], fp16="--fp16" in sys.argv)
