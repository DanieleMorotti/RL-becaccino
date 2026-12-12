"""Head-to-head evaluation on duplicate deals.

    python -m becaccino.evaluate --x runs/v1/latest.pt --y heuristic --deals 5000
    python -m becaccino.evaluate --x runs/v1/latest.pt:search:k=64 --y runs/v1/latest.pt --deals 500
    python -m becaccino.evaluate --x runs/v1/latest.pt --y ts:500 --deals 200

Agent specs:
    random | heuristic | ts[:iterations]              (ts = the repo's current TypeScript bot)
    <checkpoint.pt>                                    greedy policy network
    <checkpoint.pt>:sample                             policy network, sampling
    <checkpoint.pt>:qsearch:q=<oracle_q.pt>[,k=..,pool=..,z=..,beta=..]  same search, learned per-card values instead of play-outs
    SPEC_A+SPEC_B                                      a team of two different players (A in seat 0/1, B in seat 2/3)
    <checkpoint.pt>:search[:k=128,pool=2048,z=2,beta=1,margin=0,proposal=belief|uniform,trump=net|critic,trust=0|1,callbias=0]  network + search (trump: network head by default;
                                                       callbias > 0: fewer calls)
"""
from __future__ import annotations

import argparse
import time

import torch

from .agents import HeuristicAgent, NNAgent, PairAgent, RandomAgent
from .arena import fmt, match_win_rate, play_duplicate
from .device import pick_device
from .nets import load_checkpoint


def make_agent(spec: str, device, workers: int = 8):
    if "+" in spec:
        first, second = spec.split("+", 1)
        return PairAgent(make_agent(first, device, workers), make_agent(second, device, workers))
    if spec == "random":
        return RandomAgent()
    if spec == "heuristic":
        return HeuristicAgent()
    if spec.startswith("ts"):
        from .bridge import TSBotAgent
        parts = spec.split(":")
        return TSBotAgent(workers=workers, settings={"iterations": int(parts[1])} if len(parts) > 1 else None)
    parts = spec.split(":")
    path, mode = parts[0], (parts[1] if len(parts) > 1 else "greedy")
    if mode == "search":
        from .search import SearchAgent
        actor, critic = load_checkpoint(path, device, with_critic=True)
        kw = dict(item.split("=") for item in parts[2].split(",")) if len(parts) > 2 else {}
        return SearchAgent(actor, critic, critic_trump=kw.get("trump", "net") == "critic",
                           call_bias=float(kw.get("callbias", 0.0)),
                           worlds=int(kw.get("k", 128)), beta=float(kw.get("beta", 1.0)),
                           margin=float(kw.get("margin", 0.0)), z=float(kw.get("z", 2.0)),
                           proposal=kw.get("proposal", "belief"), gamma=float(kw.get("gamma", 1.0)),
                           pool=int(kw["pool"]) if "pool" in kw else None, trust=kw.get("trust") == "1",
                           max_batch=int(kw.get("batch", 32768)))
    if mode == "qsearch":  # search with learned per-card values instead of play-outs (B3)
        from .oracle_q import QSearchAgent, load_oracle_q
        actor, critic = load_checkpoint(path, device, with_critic=True)
        kw = dict(item.split("=") for item in parts[2].split(","))
        return QSearchAgent(actor, critic, load_oracle_q(kw["q"], device), worlds=int(kw.get("k", 128)),
                            beta=float(kw.get("beta", 1.0)), z=float(kw.get("z", 2.0)),
                            pool=int(kw["pool"]) if "pool" in kw else None, trust=kw.get("trust") == "1")
    return NNAgent(load_checkpoint(path, device), greedy=(mode != "sample"), name=path)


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
