"""Checks that the web app's network bot (web/rlBot.ts + exported weights) picks the
same briscola and the same cards as the Python network, on full hands.

    python scripts/export_web.py runs/v2/latest.pt
    python scripts/check_web_export.py runs/v2/latest.pt 200
    python scripts/check_web_export.py runs/<run>/latest.pt 200 runs/<run>/web.bin   # another export
"""
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from becaccino.agents import NNAgent, trump_candidates  # noqa: E402
from becaccino.bridge import TSBotAgent  # noqa: E402
from becaccino.nets import load_checkpoint  # noqa: E402
from becaccino.venv import VecEnv  # noqa: E402


@torch.no_grad()
def main(ckpt: str, n: int = 200, web_bin: str | None = None):
    if web_bin:
        os.environ["RL_WEB_BIN"] = str(Path(web_bin).resolve())  # read by bridge/bot_server.ts
    actor = load_checkpoint(ckpt, "cpu")
    py, web = NNAgent(actor), TSBotAgent(workers=4, bot="rl")
    env = VecEnv(n, seed=7)
    total = diff = close = 0

    cand, _, _ = trump_candidates(env)
    top2 = actor.trump_logits(cand).topk(2, dim=1).values
    a, b = py.choose_trump(env), web.choose_trump(env)
    total += n
    diff += int((a != b).sum())
    close += int(((a != b) & (top2[:, 0] - top2[:, 1] < 1e-2)).sum())
    env.choose_trump(a)

    for _ in range(40):
        obs, _, legal = env.observe()
        logits = actor(obs, legal)
        a, b = logits.argmax(1), web.act(env, obs, legal)
        forced = legal.sum(1) == 1
        top2 = logits.topk(2, dim=1).values
        total += int((~forced).sum())
        diff += int((a != b).sum())
        close += int(((a != b) & (top2[:, 0] - top2[:, 1] < 1e-2)).sum())
        # follow a sampled move so that unusual positions are covered too
        env.step(torch.multinomial(logits.softmax(-1), 1, generator=env.gen).squeeze(1))
    web.close()
    print(f"{total} decisions compared, {diff} differ ({close} of those are near-ties from float16 rounding)")
    sys.exit(1 if diff - close else 0)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200, sys.argv[3] if len(sys.argv) > 3 else None)
