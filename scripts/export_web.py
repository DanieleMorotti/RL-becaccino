"""Exports the policy network for the web app (web/rlBot.ts reads this file).

    python scripts/export_web.py runs/v1/latest.pt              # -> web/weights.safetensors, used by npm run ui
    python scripts/export_web.py runs/v1/latest.pt --out FILE

The file is a standard .safetensors. Every matrix is int8 with one float16 scale per output row, stored
as `<name>.scale` (weight = value * scale); vectors (biases, norms) are float16. It plays the same as the
full network (Q1 in EXPERIMENTS.md) in about 2.3 MB. Only what is needed to play is in it: trunk, card
head, briscola head, and the call head of a network trained with calls. The network's shape is in the
metadata, as JSON under `config`.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from becaccino.nets import read_checkpoint  # noqa: E402


def quantize_rows(w: torch.Tensor):
    """int8 values and float16 scales, one per output row (symmetric, no zero point)."""
    scale = (w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127).half()
    q = (w / scale.float()).round().clamp(-127, 127).to(torch.int8)
    return q, scale.squeeze(1)


def export_web(ckpt, out):
    payload = read_checkpoint(ckpt)
    tensors = {}
    for name, value in payload["actor"].items():
        if name.startswith("belief_head"):
            continue
        if value.dim() < 2:
            tensors[name] = value.half()
        else:
            tensors[name], tensors[f"{name}.scale"] = quantize_rows(value.float())
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, out, metadata={"config": json.dumps(payload["actor_cfg"])})
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", help="training checkpoint (.pt) or published weights (.safetensors)")
    p.add_argument("--out", default=ROOT / "web/weights.safetensors")
    args = p.parse_args()
    export_web(args.ckpt, args.out)
