"""E-T1: does a shallow transformer over the cards read the game better than the residual MLP?

Supervised only, no RL. E1 plays hands against itself; every position is stored with what the
player to move sees, the true holder of every hidden card, and E1's card distribution. Then a
residual MLP (the current architecture) and a transformer of about the same size are trained
from scratch, on the same positions, to
  - predict who holds each hidden card (the inference that the search's weighting supplies), and
  - imitate E1's card,
and compared on held-out hands. E1's own hidden-card head, trained together with its policy during
RL, is reported as a reference.

Transformer input: one token per card (its 26 features plus a learned embedding of the card) and
one token for the game-level features; card logits and hidden-card predictions come from the card
tokens.

    python -m becaccino.arch_test gen --base runs/v2/ckpt_01200.pt --out runs/et1_data.pt --hands 10000
    python -m becaccino.arch_test fit --data runs/et1_data.pt --model mlp --width 512 --blocks 3
    python -m becaccino.arch_test fit --data runs/et1_data.pt --model tf --d 192 --layers 5
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .device import pick_device
from .nets import NEG, Trunk, load_checkpoint
from .search import trump_candidates
from .venv import ACTOR_DIM, CARD_F, VecEnv

RL = Path(__file__).resolve().parents[1]
G_DIM = ACTOR_DIM - 40 * CARD_F


def resolve(path: str) -> Path:
    return Path(path) if Path(path).is_absolute() else RL / path


# ------------------------------------------------------------------ data
@torch.no_grad()
def gen(args):
    dev = pick_device(args.device)
    actor = load_checkpoint(args.base, dev).eval()
    parts = {"obs": [], "legal": [], "holder": [], "hidden": [], "pi": [], "hand": []}
    done, batch = 0, 0
    while done < args.hands:
        n = min(args.batch, args.hands - done)
        env = VecEnv(n, device=dev, seed=args.seed * 1_000_003 + batch)
        env.reset()
        cand, _, _ = trump_candidates(env)
        env.choose_trump(actor.trump_logits(cand).argmax(1))
        for _ in range(40):
            obs, extra, legal = env.observe()
            logits, _ = actor.policy_and_belief(obs, legal)
            holder = extra.view(n, 40, 3).argmax(-1)        # 0 next, 1 partner, 2 previous
            hidden = extra.view(n, 40, 3).sum(-1) > 0        # cards the player cannot see
            parts["obs"].append(obs.half().cpu())
            parts["legal"].append(legal.cpu())
            parts["holder"].append(holder.to(torch.int8).cpu())
            parts["hidden"].append(hidden.cpu())
            parts["pi"].append(logits.softmax(1).half().cpu())
            parts["hand"].append(torch.arange(done, done + n))
            env.step(logits.argmax(1))
        done += n
        batch += 1
        print(f"{done}/{args.hands} hands", flush=True)
    data = {k: torch.cat(v) for k, v in parts.items()}
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, out)
    print(f"saved {data['obs'].shape[0]:,} positions to {out}")


# ---------------------------------------------------------------- models
class MLPNet(nn.Module):
    """The current architecture: flat observation -> residual MLP -> card logits and hidden-card logits."""

    def __init__(self, width: int, blocks: int):
        super().__init__()
        self.trunk = Trunk(ACTOR_DIM, width, blocks)
        self.card_head = nn.Linear(width, 40)
        self.belief_head = nn.Linear(width, 120)

    def forward(self, obs, legal):
        h = self.trunk(obs)
        return self.card_head(h).float().masked_fill(~legal, NEG), self.belief_head(h).float().view(-1, 40, 3)


class CardTransformer(nn.Module):
    """One token per card plus one game token; pre-norm encoder; per-card heads."""

    def __init__(self, d: int, layers: int, heads: int, ff: int):
        super().__init__()
        self.card_in = nn.Linear(CARD_F, d)
        self.card_emb = nn.Parameter(torch.randn(40, d) * 0.02)
        self.game_in = nn.Linear(G_DIM, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff * d, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.card_head = nn.Linear(d, 1)
        self.belief_head = nn.Linear(d, 3)

    def forward(self, obs, legal):
        b = obs.shape[0]
        cards = self.card_in(obs[:, :40 * CARD_F].view(b, 40, CARD_F)) + self.card_emb
        x = torch.cat([self.game_in(obs[:, 40 * CARD_F:])[:, None], cards], dim=1)
        h = self.norm(self.enc(x))[:, 1:]
        return self.card_head(h).squeeze(-1).float().masked_fill(~legal, NEG), self.belief_head(h).float()


class E1Heads(nn.Module):
    """Reference: E1's own heads, not trained further."""

    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, obs, legal):
        return self.actor.policy_and_belief(obs, legal)


def losses(model, d, dev):
    obs, legal = d["obs"].to(dev).float(), d["legal"].to(dev)
    holder, hidden = d["holder"].to(dev).long(), d["hidden"].to(dev)
    pi = d["pi"].to(dev).float()
    logits, belief = model(obs, legal)
    nll = F.cross_entropy(belief.reshape(-1, 3), holder.reshape(-1), reduction="none").view(-1, 40)
    n_hidden = hidden.sum(1)
    belief_loss = (nll * hidden).sum(1) / n_hidden.clamp(min=1)
    free = legal.sum(1) > 1
    logp = logits.log_softmax(1).masked_fill(~legal, 0.0)
    pol_loss = -(pi * logp).sum(1)  # cross-entropy to E1's distribution
    return belief_loss, n_hidden, pol_loss, free, logits.argmax(1) == pi.argmax(1), belief, holder, hidden


@torch.no_grad()
def evaluate(model, val, dev, chunk=8192):
    model.eval()
    s = {"belief_nll": 0.0, "belief_acc": 0.0, "n_hidden": 0, "policy_xent": 0.0, "agree_e1": 0.0, "n_free": 0}
    m = val["obs"].shape[0]
    for i in range(0, m, chunk):
        d = {k: v[i:i + chunk] for k, v in val.items()}
        bl, nh, pl, free, agree, belief, holder, hidden = losses(model, d, dev)
        s["belief_nll"] += (bl * nh).sum().item()
        s["belief_acc"] += ((belief.argmax(-1) == holder) & hidden).sum().item()
        s["n_hidden"] += nh.sum().item()
        s["policy_xent"] += pl[free].sum().item()
        s["agree_e1"] += agree[free].sum().item()
        s["n_free"] += free.sum().item()
    model.train()
    return {"belief_nll": s["belief_nll"] / s["n_hidden"], "belief_acc": s["belief_acc"] / s["n_hidden"],
            "policy_xent": s["policy_xent"] / s["n_free"], "agree_e1": s["agree_e1"] / s["n_free"]}


def fit(args):
    torch.manual_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    dev = pick_device(args.device)
    data = torch.load(resolve(args.data), weights_only=False)
    hands = data["hand"].unique()
    is_val = torch.isin(data["hand"], hands[::round(1 / args.val)])  # whole hands held out
    val = {k: v[is_val] for k, v in data.items()}
    tr = {k: v[~is_val] for k, v in data.items()}
    del data
    if args.max_positions:
        tr = {k: v[:args.max_positions] for k, v in tr.items()}
    n_tr = tr["obs"].shape[0]

    if args.model == "e1":
        model = E1Heads(load_checkpoint(args.base, dev)).to(dev)
        print(json.dumps({"model": "e1", **evaluate(model, val, dev)}), flush=True)
        return
    model = (MLPNet(args.width, args.blocks) if args.model == "mlp"
             else CardTransformer(args.d, args.layers, args.heads, args.ff)).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    tag = f"mlp {args.width}x{args.blocks}" if args.model == "mlp" else f"tf d{args.d} L{args.layers} h{args.heads}"
    print(f"{tag}: {n_params / 1e6:.2f}M parameters, {n_tr:,} training positions, {val['obs'].shape[0]:,} held out", flush=True)

    # speed of one forward pass on a typical batch (as the search uses it)
    with torch.no_grad():
        x, l = val["obs"][:4096].to(dev).float(), val["legal"][:4096].to(dev)
        model.eval()
        model(x, l)
        t0 = time.time()
        for _ in range(5):
            model(x, l)[0].sum().item()
        ms = 1000 * (time.time() - t0) / 5
        model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(n_tr / args.minibatch)
    step, t0 = 0, time.time()
    history = []
    for epoch in range(args.epochs):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, args.minibatch):
            lr = args.lr * min(1.0, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * step / steps))
            for g in opt.param_groups:
                g["lr"] = lr
            d = {k: v[perm[i:i + args.minibatch]] for k, v in tr.items()}
            bl, nh, pl, free, *_ = losses(model, d, dev)
            loss = bl.mean() + args.policy_weight * (pl * free).sum() / free.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        r = evaluate(model, val, dev)
        history.append(r)
        print(f"epoch {epoch + 1}: " + " | ".join(f"{k} {v:.4f}" for k, v in r.items())
              + f" | {(time.time() - t0) / 60:.1f} min", flush=True)
    result = {"model": tag, "params": n_params, "forward_ms_4096": round(ms, 1), "train_positions": n_tr,
              "train_min": round((time.time() - t0) / 60, 1), **history[-1]}
    print(json.dumps(result), flush=True)
    if args.save:
        torch.save({"model": args.model, "args": vars(args), "state": model.state_dict(), "result": result}, resolve(args.save))
    if args.log:
        with open(resolve(args.log), "a") as f:
            f.write(json.dumps(result) + "\n")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--base", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--hands", type=int, default=10000)
    g.add_argument("--batch", type=int, default=1000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--device", default="auto")
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--model", choices=["mlp", "tf", "e1"], required=True)
    f.add_argument("--base", default="runs/v2/ckpt_01200.pt", help="for --model e1")
    f.add_argument("--width", type=int, default=512)
    f.add_argument("--blocks", type=int, default=3)
    f.add_argument("--d", type=int, default=192)
    f.add_argument("--layers", type=int, default=5)
    f.add_argument("--heads", type=int, default=4)
    f.add_argument("--ff", type=int, default=4)
    f.add_argument("--epochs", type=int, default=10)
    f.add_argument("--minibatch", type=int, default=1024)
    f.add_argument("--lr", type=float, default=3e-4)
    f.add_argument("--wd", type=float, default=0.01)
    f.add_argument("--policy-weight", type=float, default=1.0)
    f.add_argument("--val", type=float, default=0.1)
    f.add_argument("--max-positions", type=int, default=0, help="cap the training positions (data-size check)")
    f.add_argument("--save", default="", help="save the trained model here")
    f.add_argument("--log", default="", help="append the final result as one JSON line to this file")
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--device", default="auto")
    f.add_argument("--threads", type=int, default=0)
    args = p.parse_args()
    gen(args) if args.cmd == "gen" else fit(args)


if __name__ == "__main__":
    main()
