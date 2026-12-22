"""Head-to-head evaluation on duplicate deals.

    python -m becaccino.evaluate --x weights/becaccino_k2.safetensors --y heuristic --deals 5000
    python -m becaccino.evaluate --x weights/becaccino_k2.safetensors --y ts:500 --deals 200
    python -m becaccino.evaluate --x runs/v1/latest.pt:search:k=64 --y runs/v1/latest.pt --deals 500

Agent specs (NET = a .safetensors or .pt file):
    random | heuristic
    ts[:simulations]        the original app's MCTS bot
    NET                     the network's most likely move
    NET:sample              the network, sampling its moves
    NET:search[:OPTIONS]    network + search, OPTIONS as in k=128,pool=2048,z=2 (all of them: SEARCH_OPTIONS)
    NET:qsearch:q=FILE[,OPTIONS]  the search with learned per-card values instead of play-outs (experiments/oracle_q.py)
    SPEC+SPEC               a team of two different players (the first in seat 0/1, the second in seat 2/3)
"""
from __future__ import annotations

import argparse
import time

import torch

from .agents import HeuristicAgent, NNAgent, PairAgent, RandomAgent
from .arena import fmt, match_win_rate, play_duplicate
from .device import pick_device
from .nets import load_checkpoint


# option of a search spec -> (argument of SearchAgent, how to read its value)
SEARCH_OPTIONS = {
    "k": ("worlds", int),            # deals played out for every card
    "pool": ("pool", int),           # deals sampled and weighted to pick them from
    "z": ("z", float),               # standard errors another card must be better by
    "margin": ("margin", float),     # hand points another card must be better by, on top of that
    "beta": ("beta", float),         # weight of the evidence in the others' play
    "gamma": ("gamma", float),
    "proposal": ("proposal", str),   # belief | uniform
    "trust": ("trust", lambda v: v == "1"),
    "trump": ("critic_trump", lambda v: v == "critic"),  # net | critic
    "callbias": ("call_bias", float),
    "batch": ("max_batch", int),
}


def search_options(items: dict) -> dict:
    unknown = set(items) - set(SEARCH_OPTIONS)
    if unknown:
        raise ValueError(f"unknown search options {sorted(unknown)}; known: {', '.join(SEARCH_OPTIONS)}")
    return {SEARCH_OPTIONS[k][0]: SEARCH_OPTIONS[k][1](v) for k, v in items.items()}


def make_agent(spec: str, device, workers: int = 8):
    if "+" in spec:
        first, second = spec.split("+", 1)
        return PairAgent(make_agent(first, device, workers), make_agent(second, device, workers))
    if spec == "random":
        return RandomAgent()
    if spec == "heuristic":
        return HeuristicAgent()
    path, mode, options = (spec.split(":") + ["", ""])[:3]
    if path == "ts":
        from .bridge import TSBotAgent
        return TSBotAgent(workers=workers, settings={"iterations": int(mode)} if mode else None)
    if mode in ("", "sample"):
        return NNAgent(load_checkpoint(path, device), greedy=mode == "", name=path)
    items = dict(item.split("=") for item in options.split(",") if item)
    actor, critic = load_checkpoint(path, device, with_critic=True)
    if mode == "search":
        from .search import SearchAgent
        return SearchAgent(actor, critic, **search_options(items))
    if mode == "qsearch":
        from .experiments.oracle_q import QSearchAgent, load_oracle_q
        net = load_oracle_q(items.pop("q"), device)
        return QSearchAgent(actor, critic, net, **search_options(items))
    raise ValueError(f"unknown agent {spec!r}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--x", required=True)
    p.add_argument("--y", required=True)
    p.add_argument("--deals", type=int, default=2000)
    p.add_argument("--chunk", type=int, default=0, help="play in chunks of this many deals (0 = all at once)")
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    dev = pick_device(args.device)
    x, y = make_agent(args.x, dev, args.workers), make_agent(args.y, dev, args.workers)
    chunk = args.chunk or args.deals
    t0 = time.time()
    tot_n, tot_m, tot_var = 0, 0.0, 0.0
    hands = []
    done = 0
    while done < args.deals:
        n = min(chunk, args.deals - done)
        r = play_duplicate(x, y, n, device=dev, seed=args.seed + done)
        tot_m += r["margin"] * n
        tot_var += (r["se"] ** 2) * n * n
        tot_n += n
        done += n
        agg = {"x_points": (tot_m / tot_n + 11) / 2, "margin": tot_m / tot_n,
               "se": (tot_var ** 0.5) / tot_n, "deals": tot_n}
        hands.append(r["hand_points"])
        print(f"[{time.time() - t0:7.1f}s] X={args.x} vs Y={args.y}: X scores {fmt(agg)}", flush=True)
    print(f"X wins about {100 * match_win_rate(torch.cat(hands)):.0f}% of matches to 31 "
          f"(bootstrap over the {2 * tot_n} hands played)")
    for agent in (x, y):
        if hasattr(agent, "summary"):
            print(agent.summary())
        if hasattr(agent, "close"):
            agent.close()


if __name__ == "__main__":
    main()
