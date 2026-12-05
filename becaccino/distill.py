"""One step of learning from the search (B4): the network is trained to play the search's card.

1. `generate`: the network plays hands against itself; at every decision with a choice the search
   (S1 settings) picks the card, and that card is played. Each position is stored with the network's
   card and the search's card. Several processes can generate in parallel (different seeds, different
   devices); each writes its own shards.
2. `train`: starting from the network, supervised training of the card head towards the search,
   on all stored positions. `--target hard`: the search's card (where the search agreed with the
   network this keeps its choice, where it disagreed it moves towards the search's). `--target soft`:
   the network's own distribution tilted by the search's per-card gains, pi(a) * exp(gain(a) / tau),
   so every searched position says how much better or worse each card is, not only which one won.

    python -m becaccino.distill generate --base runs/v2/ckpt_01200.pt --out runs/b4_data --seed 1 --hands 2048
    python -m becaccino.distill train --base runs/v2/ckpt_01200.pt --data runs/b4_data --run b4_distill
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .agents import NNAgent
from .arena import play_duplicate
from .device import pick_device
from .nets import load_checkpoint, save_checkpoint
from .search import SearchAgent
from .venv import VecEnv

RL = Path(__file__).resolve().parents[1]


@torch.no_grad()
def generate(args):
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    dev = pick_device(args.device)
    out = (RL / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    actor, critic = load_checkpoint(args.base, dev, with_critic=True)
    net = NNAgent(actor)
    search = SearchAgent(actor, critic, worlds=args.k, pool=args.pool, z=args.z, max_batch=args.max_batch)
    done, shard, t0 = 0, 0, time.time()
    while done < args.hands:
        n = min(args.batch, args.hands - done)
        env = VecEnv(n, device=dev, seed=args.seed * 1_000_003 + shard)
        env.reset()
        env.choose_trump(net.choose_trump(env))
        obs_l, legal_l, a_net_l, a_s_l, gain_l, se_l = [], [], [], [], [], []
        for _ in range(40):
            obs, _, legal = env.observe()
            a_net = net.act(env, obs, legal)
            a_s = search.act(env, obs, legal)
            free = legal.sum(1) > 1
            obs_l.append(obs[free].half().cpu())
            legal_l.append(legal[free].cpu())
            a_net_l.append(a_net[free].cpu())
            a_s_l.append(a_s[free].cpu())
            gain_l.append(search.last_gain[free].cpu())
            se_l.append(search.last_se[free].cpu())
            env.step(a_s)
        data = {"obs": torch.cat(obs_l), "legal": torch.cat(legal_l), "a_net": torch.cat(a_net_l), "a_search": torch.cat(a_s_l),
                "gain": torch.cat(gain_l), "se": torch.cat(se_l)}
        torch.save(data, out / f"shard_s{args.seed}_{shard:04d}.pt")
        done += n
        shard += 1
        m = data["obs"].shape[0]
        changed = (data["a_net"] != data["a_search"]).float().mean().item()
        print(f"seed {args.seed} | {done}/{args.hands} hands | {m} decisions in this shard, search changed {100 * changed:.1f}% | "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)


def load_shards(shards):
    parts = [torch.load(s, weights_only=False) for s in shards]
    keys = set.intersection(*(set(p) for p in parts))  # older shards have no per-card gains
    return {k: torch.cat([p[k] for p in parts]) for k in keys}


def train(args):
    torch.manual_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    dev = pick_device(args.device)
    run_dir = RL / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    data_dir = (RL / args.data) if not Path(args.data).is_absolute() else Path(args.data)
    shards = sorted(data_dir.glob("shard_*.pt"))
    if args.target == "soft":  # only shards that carry the search's per-card gains
        shards = [sh for sh in shards if "gain" in torch.load(sh, weights_only=False)]
    # whole shards are held out, so that no hand is split and all stages of the hand are represented
    every = max(2, round(1 / args.val))
    val = load_shards(shards[::every])
    tr_shards = [s for i, s in enumerate(shards) if i % every]
    tr = load_shards(tr_shards[:max(1, round(args.fraction * len(tr_shards)))])  # same held-out set for any fraction
    n_val, m = val["obs"].shape[0], val["obs"].shape[0] + tr["obs"].shape[0]
    changed = (tr["a_net"] != tr["a_search"]).float().mean().item()
    print(f"{m:,} positions from {len(shards)} shards (search changed {100 * changed:.1f}%), {n_val:,} held out", flush=True)

    actor, critic = load_checkpoint(args.base, dev, with_critic=True)
    base_actor = load_checkpoint(args.base, dev).eval()
    actor.train()

    def targets(obs, legal, gain, se, a_s):
        """hard: the search's card. soft: the network's distribution tilted by the search's
        per-card gains, pi(a) * exp(gain(a) / tau); rows without gains keep the network's."""
        if args.target == "hard":
            return F.one_hot(a_s, 40).float()
        with torch.no_grad():
            gain = torch.nan_to_num(gain, nan=0.0)
            if args.shrink:  # noisy gains count less: g * g^2 / (g^2 + se^2)
                gain = gain * gain ** 2 / (gain ** 2 + torch.nan_to_num(se, nan=0.0) ** 2).clamp(min=1e-6)
            logits = base_actor(obs, legal) + gain / args.tau
            return logits.masked_fill(~legal, float("-inf")).softmax(1)

    def batch(d, sl):
        obs = d["obs"][sl].to(dev).float()
        legal = d["legal"][sl].to(dev)
        gain = d["gain"][sl].to(dev) if "gain" in d else None
        se = d["se"][sl].to(dev) if "se" in d else None
        return obs, legal, targets(obs, legal, gain, se, d["a_search"][sl].to(dev))

    def xent(logits, tgt):
        logp = logits.log_softmax(1).masked_fill(tgt == 0, 0.0)
        return -(tgt * logp).sum(1)
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr, eps=1e-5)
    steps_per_epoch = math.ceil(tr["obs"].shape[0] / args.minibatch)
    total = args.epochs * steps_per_epoch

    @torch.no_grad()
    def evaluate_fit():
        actor.eval()
        agree_s = agree_net = agree_s_changed = n_changed = agree_t = 0
        loss = 0.0
        for i in range(0, n_val, 16384):
            sl = slice(i, i + 16384)
            obs, legal, tgt = batch(val, sl)
            a_s, a_n = val["a_search"][sl].to(dev), val["a_net"][sl].to(dev)
            logits = actor(obs, legal)
            loss += xent(logits, tgt).sum().item()
            pick = logits.argmax(1)
            agree_s += (pick == a_s).sum().item()
            agree_net += (pick == a_n).sum().item()
            agree_t += (pick == tgt.argmax(1)).sum().item()
            ch = a_s != a_n
            n_changed += ch.sum().item()
            agree_s_changed += ((pick == a_s) & ch).sum().item()
        actor.train()
        return {"val_loss": loss / n_val, "agree_target": agree_t / n_val, "agree_search": agree_s / n_val,
                "agree_base": agree_net / n_val, "follows_change": agree_s_changed / max(1, n_changed)}

    print("start: " + " | ".join(f"{k} {v:.4f}" for k, v in evaluate_fit().items()), flush=True)
    step = 0
    for epoch in range(args.epochs):
        perm = torch.randperm(tr["obs"].shape[0])
        for i in range(0, perm.numel(), args.minibatch):
            lr = args.lr * 0.5 * (1 + math.cos(math.pi * step / max(1, total - 1)))
            for group in opt.param_groups:
                group["lr"] = lr
            obs, legal, tgt = batch(tr, perm[i:i + args.minibatch])
            loss = xent(actor(obs, legal), tgt).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            step += 1
        fit = evaluate_fit()
        print(f"epoch {epoch + 1}: " + " | ".join(f"{k} {v:.4f}" for k, v in fit.items()), flush=True)
        save_checkpoint(run_dir / f"ckpt_e{epoch + 1}.pt", actor.eval(), critic, iter=epoch + 1, base=args.base)
        actor.train()

    actor.eval()
    base = NNAgent(base_actor)
    for name, deals in (("base", args.play_deals),):
        r = play_duplicate(NNAgent(actor), base, deals, device=dev, seed=4242)
        print(f"play: distilled vs {name}: {r['margin']:+.2f} ± {1.96 * r['se']:.2f} over {deals} duplicate deals", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--base", required=True)
    g.add_argument("--out", required=True, help="directory for the shards (relative to the project root or absolute)")
    g.add_argument("--hands", type=int, default=2048)
    g.add_argument("--batch", type=int, default=64, help="hands played together, one shard each")
    g.add_argument("--k", type=int, default=128)
    g.add_argument("--pool", type=int, default=2048)
    g.add_argument("--z", type=float, default=2.0)
    g.add_argument("--max-batch", type=int, default=32768)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    g.add_argument("--threads", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--base", required=True)
    t.add_argument("--data", required=True)
    t.add_argument("--run", default="b4_distill")
    t.add_argument("--target", choices=["hard", "soft"], default="hard",
                   help="hard: the search's card; soft: network distribution tilted by the per-card gains")
    t.add_argument("--tau", type=float, default=0.5, help="soft target: hand points per unit of logit")
    t.add_argument("--shrink", action="store_true", help="soft target: shrink each gain by its standard error")
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--minibatch", type=int, default=2048)
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--val", type=float, default=0.05, help="fraction of positions held out")
    t.add_argument("--fraction", type=float, default=1.0, help="train on this share of the training shards")
    t.add_argument("--play-deals", type=int, default=8000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    t.add_argument("--threads", type=int, default=0)
    args = p.parse_args()
    generate(args) if args.cmd == "generate" else train(args)


if __name__ == "__main__":
    main()
