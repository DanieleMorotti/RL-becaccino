"""Writes the two files to publish on Hugging Face for a network, from its training checkpoint:

    python scripts/export_weights.py runs/k2b_busso/ckpt_01200.pt --name becaccino_k2

- weights/<name>.safetensors       policy and critic, for Python (play, evaluate, train --init)
- weights/<name>_int8.safetensors  the policy in int8, for the browser (export_web.py)

A published file never changes: a new network gets a new name, in DEFAULT_NET (becaccino/paths.py) and
PUBLISHED_WEIGHTS (web/LocalAgentApp.tsx).
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from becaccino.nets import export_checkpoint, read_checkpoint  # noqa: E402
from becaccino.paths import WEIGHTS  # noqa: E402
from export_web import export_web  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--name", required=True, help="file name without extension, e.g. becaccino_k2")
    args = p.parse_args()
    WEIGHTS.mkdir(exist_ok=True)
    out = WEIGHTS / f"{args.name}.safetensors"
    payload = read_checkpoint(args.ckpt)
    export_checkpoint(payload, out)
    saved = read_checkpoint(out)
    for net in ("actor", "critic"):
        assert saved[f"{net}_cfg"] == payload[f"{net}_cfg"] and saved[net].keys() == payload[net].keys()
        assert all(torch.equal(saved[net][k], v) for k, v in payload[net].items())
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), identical to the checkpoint")
    export_web(out, WEIGHTS / f"{args.name}_int8.safetensors")


if __name__ == "__main__":
    main()
