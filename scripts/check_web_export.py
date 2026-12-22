"""Checks that the web app's network bot (web/rlBot.ts + exported weights) picks the
same briscola, the same cards and (for a network trained with calls) the same calls as the
Python network, on full hands where everyone plays like the network and says its words.

    python scripts/export_web.py runs/v1/latest.pt
    python scripts/check_web_export.py runs/v1/latest.pt --web web/weights.safetensors

The int8 weights turn a few near-ties the other way: expect a different card in fewer than 1 decision in 100.
"""
import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from becaccino.agents import NNAgent, trump_candidates  # noqa: E402
from becaccino.bridge import TSBotAgent  # noqa: E402
from becaccino.nets import load_checkpoint  # noqa: E402
from becaccino.venv import VecEnv  # noqa: E402

CALL_BIAS = 2.0  # the browser's default word level; the check is the same at any bias


@torch.no_grad()
def main(ckpt: str, web: str, n: int):
    os.environ["RL_WEB_WEIGHTS"] = str(Path(web).resolve())  # read by bridge/bot_server.ts
    actor = load_checkpoint(ckpt, "cpu")
    py, web = NNAgent(actor), TSBotAgent(workers=4, bot="rl", call_bias=CALL_BIAS)
    env = VecEnv(n, seed=7)
    total = diff = close = 0
    calls = calls_diff = calls_close = said = 0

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
        call = None
        if actor.calls and env.t % 4 == 0:
            # the web bot's call goes with its own card: compare where both chose the same card
            same = a == b
            cl = actor.call_logits(actor.hidden(obs), a, env.call_mask(a))  # as Actor.choose_call
            cl[:, 0] += CALL_BIAS
            ca, cb = cl.argmax(1), web.call(env, obs, b)
            top2 = cl.topk(2, dim=1).values
            calls += int(same.sum())
            calls_diff += int((same & (ca != cb)).sum())
            calls_close += int((same & (ca != cb) & (top2[:, 0] - top2[:, 1] < 1e-2)).sum())
            said += int((same & (ca > 0)).sum())
        # follow a sampled move (and word) so that unusual positions are covered too
        move = torch.multinomial(logits.softmax(-1), 1, generator=env.gen).squeeze(1)
        if actor.calls and env.t % 4 == 0:
            cl = actor.call_logits(actor.hidden(obs), move, env.call_mask(move))
            call = torch.multinomial(cl.softmax(-1), 1, generator=env.gen).squeeze(1)
        env.step(move, call)
    web.close()
    print(f"{total} decisions compared, {diff} differ ({close} of those are near-ties)")
    if actor.calls:
        print(f"{calls} calls compared ({said} with a word), {calls_diff} differ ({calls_close} near-ties)")
    sys.exit(1 if diff + calls_diff > 0.01 * (total + calls) else 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--web", default="web/weights.safetensors", help="the exported file")
    p.add_argument("--hands", type=int, default=200)
    args = p.parse_args()
    main(args.ckpt, args.web, args.hands)
