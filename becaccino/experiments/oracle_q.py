"""Per-card values with all four hands visible (B3).

For a position of the base network's self-play, `lookahead_values` plays every legal card on
the deal as it really is and finishes the hand with the base network in every seat.  With the
deal known and the continuation greedy, the result of each card is a fixed number, not a
noisy sample.  A network that sees all hands (like the training critic) learns these numbers
by regression.

Used inside the search, it replaces the play-outs: one forward pass per sampled deal instead
of one play-out per legal card.  This script trains it and measures how close it gets to the
exact values, on held-out positions and in play (a player that uses it on the true deal; it
sees the hidden hands, so it is a diagnostic, not an agent).

    python -m becaccino.experiments.oracle_q --base runs/v2/ckpt_01200.pt --run b3_oracle_q --iters 120
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch
import torch.nn as nn

from ..agents import NNAgent, trump_candidates
from ..arena import play_duplicate
from ..device import pick_device
from ..nets import Trunk, load_checkpoint
from ..paths import RUNS
from ..search import SearchAgent
from ..rollout import lookahead_values
from ..venv import ACTOR_DIM, CRITIC_EXTRA, VecEnv


class OracleQ(nn.Module):
    """Value of each card for the player to move, in hand points, up to a constant per position."""

    def __init__(self, width: int = 512, blocks: int = 3):
        super().__init__()
        self.cfg = {"width": width, "blocks": blocks}
        self.trunk = Trunk(ACTOR_DIM + CRITIC_EXTRA, width, blocks)
        self.head = nn.Linear(width, 40)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, obs: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(torch.cat([obs[:, :ACTOR_DIM], extra], dim=-1))).float()  # it does not read calls


def load_oracle_q(path, device="cpu") -> OracleQ:
    payload = torch.load(path, map_location=device, weights_only=True)
    net = OracleQ(**payload["cfg"]).to(device)
    net.load_state_dict(payload["net"])
    return net.eval()


class OracleQAgent(NNAgent):
    """Plays the card with the best predicted value on the true deal (diagnostic only)."""

    def __init__(self, actor, net: OracleQ, name: str = "oracle_q"):
        super().__init__(actor, greedy=True, name=name)
        self.net = net

    @torch.no_grad()
    def act(self, env, obs, legal, mask=None):
        _, extra, _ = env.observe()
        return self.net(obs, extra).masked_fill(~legal, float("-inf")).argmax(1)


class QSearchAgent(SearchAgent):
    """The search of `search.py` with the play-outs replaced by the learned per-card values:
    one forward pass per sampled deal instead of one play-out per legal card."""

    def __init__(self, actor, critic, net: OracleQ, **kw):
        super().__init__(actor, critic, name="qsearch", **kw)
        self.net = net

    def _search(self, env: VecEnv, idx, legal, prior_action, marginals=None):
        k, g = self.k, idx.numel()
        sim, w, dead, ess = self.belief(env, idx, marginals)
        obs, extra, _ = sim.observe()
        q = self.net(obs, extra).view(g, k, 40).transpose(1, 2)            # [G, 40, K]
        diff = q - q.gather(1, prior_action[:, None, None].expand(g, 1, k))
        mean = (w[:, None, :] * diff).sum(-1)                               # [G, 40]
        var = (w[:, None, :] * (diff - mean[..., None]) ** 2).sum(-1)
        se = (var / ess[:, None].clamp(min=1.0)).sqrt()
        score = (mean - self.z * se).masked_fill(~legal, float("-inf"))
        best_score, best = score.max(1)
        choice = torch.where((best_score > self.margin) & ~dead, best, prior_action)
        self.stats["decisions"] += g
        self.stats["changed"] += (choice != prior_action).sum().item()
        self.stats["ess"] += ess.sum().item()
        return choice


def centered(x: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    lf = legal.float()
    mean = (x * lf).sum(1, keepdim=True) / lf.sum(1, keepdim=True)
    return (x - mean) * lf


def loss_fn(pred, legal, q):
    return (((centered(pred, legal) - centered(q, legal)) ** 2).sum() / legal.sum()).float()


@torch.no_grad()
def generate(env: VecEnv, base, per_hand: float, explore: float):
    """Self-play of the base network, exact per-card values at about `per_hand` decisions per hand.

    The base network plays its preferred card, or with probability `explore` a card drawn from
    its policy, so that positions off its usual line are covered too.
    Returns obs [M, D], extra [M, 120], legal [M, 40], q [M, 40] and the base card a0 [M].
    """
    n, dev, gen = env.N, env.device, env.gen
    env.reset()
    cand, _, _ = trump_candidates(env)
    t_logits = base.trump_logits(cand)
    t_sampled = torch.multinomial(t_logits.softmax(-1), 1, generator=gen).squeeze(1)
    env.choose_trump(torch.where(torch.rand(n, generator=gen, device=dev) < explore, t_sampled, t_logits.argmax(1)))
    pick = torch.rand(40, n, generator=gen, device=dev) < per_hand / 40.0
    out = [[], [], [], [], []]
    for t in range(40):
        obs, extra, legal = env.observe()
        logits = base(obs, legal)
        a0 = logits.argmax(1)
        rows = (pick[t] & (legal.sum(1) > 1)).nonzero().flatten()
        if rows.numel():
            q = lookahead_values(env, rows, legal[rows], base)
            for store, x in zip(out, (obs[rows], extra[rows], legal[rows], q, a0[rows])):
                store.append(x)
        sampled = torch.multinomial(logits.softmax(-1), 1, generator=gen).squeeze(1)
        env.step(torch.where(torch.rand(n, generator=gen, device=dev) < explore, sampled, a0))
    return tuple(torch.cat(x) for x in out)


@torch.no_grad()
def validate(net: OracleQ, val, chunk: int = 16384) -> dict:
    """Fit of the centred values, and what playing the predicted best card would gain on these deals."""
    obs, extra, legal, q, a0 = val
    pred = torch.cat([net(obs[i:i + chunk], extra[i:i + chunk]) for i in range(0, obs.shape[0], chunk)])
    qm = q.masked_fill(~legal, float("-inf"))
    best = qm.max(1).values
    pick = pred.masked_fill(~legal, float("-inf")).argmax(1)
    q_pick, q_base = q.gather(1, pick[:, None]).squeeze(1), q.gather(1, a0[:, None]).squeeze(1)
    gain = q_pick - q_base
    mse = loss_fn(pred, legal, q).item()
    return {
        "mse": mse,
        "fit": 1.0 - mse / loss_fn(torch.zeros_like(pred), legal, q).item(),
        "gain": gain.mean().item(),                          # predicted best card vs base card
        "gain_se": gain.std().item() / math.sqrt(gain.numel()),
        "gain_exact": (best - q_base).mean().item(),         # exact best card vs base card
        "hit_best": (q_pick == best).float().mean().item(),  # predicted card is one of the exact best
        "base_best": (q_base == best).float().mean().item(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="checkpoint of the network whose continuation defines the values")
    p.add_argument("--run", default="b3_oracle_q")
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--envs", type=int, default=8192)
    p.add_argument("--iters", type=int, default=120)
    p.add_argument("--per-hand", type=float, default=12.0, help="decisions with exact values per hand")
    p.add_argument("--explore", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-final", type=float, default=3e-5)
    p.add_argument("--val-hands", type=int, default=16384)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--play-deals", type=int, default=4000, help="duplicate deals against the base at the end")
    p.add_argument("--resume", action="store_true", help="continue from the run's last save")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = library default)")
    p.add_argument("--duty", type=float, default=1.0, help="fraction of the time spent computing")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    dev = pick_device(args.device)
    run_dir = RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    ckpt = run_dir / "oracle_q.pt"

    base, critic = load_checkpoint(args.base, dev, with_critic=True)
    net = OracleQ(critic.cfg["width"], critic.cfg["blocks"]).to(dev)
    net.trunk.load_state_dict(critic.trunk.state_dict())  # (a critic without calls) start from what the critic knows about full deals
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    start, seen = 0, 0
    if args.resume:
        payload = torch.load(ckpt, map_location=dev, weights_only=True)
        net.load_state_dict(payload["net"])
        opt.load_state_dict(payload["optim"])
        start, seen = payload["iter"], payload["decisions"]

    val = generate(VecEnv(args.val_hands, device=dev, seed=args.seed + 777), base, args.per_hand, args.explore)
    env = VecEnv(args.envs, device=dev, seed=args.seed + start)
    print(f"run={args.run} device={dev} base={args.base} validation decisions={val[0].shape[0]:,}", flush=True)

    def save(it):
        torch.save({"net": net.state_dict(), "cfg": net.cfg, "optim": opt.state_dict(), "base": args.base,
                    "iter": it, "decisions": seen}, ckpt)

    t0 = time.time()
    for it in range(start, args.iters):
        t_iter = time.time()
        lr = args.lr_final + 0.5 * (args.lr - args.lr_final) * (1 + math.cos(math.pi * it / max(1, args.iters - 1)))
        for group in opt.param_groups:
            group["lr"] = lr
        net.eval()
        obs, extra, legal, q, _ = generate(env, base, args.per_hand, args.explore)
        m = obs.shape[0]
        seen += m
        net.train()
        total, steps = 0.0, 0
        for _ in range(args.epochs):
            perm = torch.randperm(m, device=dev)
            for i in range(0, m, args.minibatch):
                idx = perm[i:i + args.minibatch]
                loss = loss_fn(net(obs[idx], extra[idx]), legal[idx], q[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                total, steps = total + loss.item(), steps + 1
        del obs, extra, legal, q
        row = {"iter": it + 1, "decisions": seen, "time": time.time() - t0, "lr": lr, "train_mse": total / steps}
        if (it + 1) % args.eval_every == 0 or it == start or it + 1 == args.iters:
            net.eval()
            row.update(validate(net, val))
            print(f"it {it + 1:4d} | {row['time'] / 60:6.1f} min | {seen / 1e6:5.2f}M decisions | "
                  f"fit {100 * row['fit']:5.1f}% | picks an exact best card {100 * row['hit_best']:4.1f}% "
                  f"(base {100 * row['base_best']:4.1f}%) | gain per decision {row['gain']:+.3f} ± "
                  f"{1.96 * row['gain_se']:.3f} (exact {row['gain_exact']:+.3f})", flush=True)
            save(it + 1)
        with open(run_dir / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        if args.duty < 1.0:
            time.sleep((time.time() - t_iter) * (1.0 - args.duty) / max(args.duty, 0.05))

    if args.play_deals > 0:
        net.eval()
        r = play_duplicate(OracleQAgent(base, net), NNAgent(base), args.play_deals, device=dev, seed=4242)
        print(f"play: predicted best card on the true deal vs base: {r['margin']:+.2f} ± {1.96 * r['se']:.2f} "
              f"over {args.play_deals} duplicate deals (exact values: +3.16 ± 0.12)", flush=True)


if __name__ == "__main__":
    main()
