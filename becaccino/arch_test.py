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
    python -m becaccino.arch_test sweep --data runs/et1_data.pt --grid runs/grid.txt --log runs/sweep.jsonl

E-A1 (efficient variants of the MLP, same benchmark): gated blocks (`--block glu`), the same blocks
applied several times (`--repeat`), swapping the three side suits as data augmentation
(`--augment`), extra training-only targets (`--aux`: next card of each other player, who wins the
current trick, points still to come for my team; `--belief-weight 0` drops the hidden-card head
from the loss), and hand-made read features of the other players computed from the observation
(`--read`). `sweep` loads the data once and fits one model per line of the grid file (each line
holds `fit` options).
"""
from __future__ import annotations

import argparse
import json
import math
import shlex
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .device import pick_device
from .features import (G0, PERMS, READ_DIM, history, random_side_suits, read_features, swap_cards, swap_obs,
                       trick_strength)
from .nets import NEG, ResBlock, load_checkpoint
from .search import trump_candidates
from .venv import ACTOR_DIM, CARD_F, RANK_UNITS, VecEnv

RL = Path(__file__).resolve().parents[1]
G_DIM = ACTOR_DIM - 40 * CARD_F
MORE_DIM = 5 * 40 + 6 + 9 + 3 + 2 * 40 + 1 + 6 + 1 + 8 + 24 + 12 + 3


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


# ------------------------------------------------- derived inputs (read features: features.py)

def more_features(obs):
    """E-A2: certain deductions, the current trick, score and stakes, more signals (groups B-E).

    B per hidden card: can be held by one / two of the other players, and the certain holder when
      only one can (voids only, no guesses); per other player: cards it could hold minus cards in
      its hand (0 = its hand is known) and that flag; per player and side suit: can cut (void in
      the suit, not in trumps); per player: trumps it could hold.
    C per card in my hand: takes the trick now; my team surely takes the trick if I play it (no
      opponent still to play can beat the team's best card, given the voids); partner still to
      play in this trick.
    D each team's thirds modulo 3 (points are rounded down), points still out in total, and per
      suit in the unseen cards and in my hand.
    E per other player and suit: highest and lowest rank played; per other player: first suit
      discarded, tricks where it beat its partner's winning card.
    """
    b, dev = obs.shape[0], obs.device
    cf = obs[:, :G0].view(b, 40, CARD_F)
    g = obs[:, G0:]
    in_hand, unseen = cf[..., 0] > 0.5, cf[..., 2] > 0.5
    csuit = torch.arange(40, device=dev) // 10
    crank = torch.arange(40, device=dev) % 10
    cunits = torch.tensor(RANK_UNITS, device=dev)[crank].float()
    void = g[:, 22:34].view(b, 3, 4) > 0.5                       # players 1..3 (next, partner, previous)

    # B: certain deductions
    possible = unseen[:, None] & ~void[:, :, csuit]              # [b, 3, 40]
    n_poss = possible.sum(1)
    certain = possible & (n_poss == 1)[:, None]
    played_by = cf[..., 3:7].sum(1)                              # [b, 4] cards played per relative seat
    hand_size = 10 - played_by[:, 1:]
    slack = possible.sum(2).float() - hand_size
    can_cut = void[:, :, 1:] & ~void[:, :, :1]                   # [b, 3, 3]
    trumps_possible = possible[:, :, :10].sum(2).float()          # [b, 3]

    # C: the current trick
    pos = g[:, 4:8].argmax(1)                                    # my position in the trick
    has_best = cf[..., 24].sum(1) > 0.5
    best = cf[..., 24].argmax(1)
    bs, br = best // 10, best % 10
    beats_best = ((csuit[None] == bs[:, None]) & (crank[None] > br[:, None])) | ((csuit[None] == 0) & (bs[:, None] != 0))
    wins_now = in_hand & (beats_best | ~has_best[:, None])
    best_rel = g[:, 37:41].argmax(1)
    partner_best = has_best & (best_rel == 2)
    # the team's best card after I play card c: c if it takes the trick, else the partner's card
    team_card = torch.where(wins_now, torch.arange(40, device=dev)[None].expand(b, 40), best[:, None].expand(b, 40))
    team_ok = wins_now | partner_best[:, None]
    ts, tr = team_card // 10, team_card % 10
    higher = (csuit[None, None, :] == ts[:, :, None]) & (crank[None, None, :] > tr[:, :, None])   # [b, 40 c, 40 c']
    sure = in_hand & team_ok
    for k in (1, 3):                                             # opponents: next and previous
        after_me = (pos + k) <= 3
        poss_k = possible[:, k - 1]                              # [b, 40]
        beat_same = (higher & poss_k[:, None, :]).any(2)         # follows with a higher card of that suit
        beat_cut = (ts != 0) & (trumps_possible[:, k - 1] > 0)[:, None]
        sure = sure & ~(after_me[:, None] & (beat_same | beat_cut))
    partner_after = (pos <= 1).float()[:, None]

    # D: score and stakes
    my_u = (g[:, 34] * 35).round().long()
    opp_u = (g[:, 35] * 35).round().long()
    mod3 = torch.cat([F.one_hot(my_u % 3, 3), F.one_hot(opp_u % 3, 3)], 1).float()
    left = ((35 - my_u - opp_u).float() / 35)[:, None]
    unseen_units = (unseen.float() * cunits).view(b, 4, 10).sum(2) / 8
    hand_units = (in_hand.float() * cunits).view(b, 4, 10).sum(2) / 8

    # E: more signals from the play so far
    card, rel = history(obs)
    valid = card >= 0
    c = card.clamp(min=0)
    suit, rank = c // 10, c % 10
    seat = F.one_hot(rel, 4).bool() & valid[..., None]           # [b, 40 steps, 4]
    soh = F.one_hot(suit, 4).bool()
    m = seat[:, :, :, None] & soh[:, :, None, :]                 # [b, 40, 4, 4]
    r = rank[:, :, None, None].float()
    hi = torch.where(m, r, torch.full_like(r.expand_as(m), -1.0)).amax(1)[:, 1:]
    hi = torch.where(hi < 0, hi, hi / 9)                         # -1 = none played
    lo = torch.where(m, r, torch.full_like(r.expand_as(m), 10.0)).amin(1)[:, 1:]
    lo = torch.where(lo > 9, torch.full_like(lo, -1.0), lo / 9)
    st = trick_strength(card.view(b, 10, 4), valid.view(b, 10, 4))
    cm, ci = torch.cummax(st, dim=2)
    best_before = torch.cat([torch.full_like(cm[..., :1], -1), cm[..., :-1]], 2).view(b, 40)
    best_idx = torch.cat([torch.zeros_like(ci[..., :1]), ci[..., :-1]], 2)
    best_rel_b = rel.view(b, 10, 4).gather(2, best_idx).view(b, 40)
    later = valid & (torch.arange(40, device=dev) % 4 >= 1)
    lead = suit.view(b, 10, 4)[..., :1].expand(b, 10, 4).reshape(b, 40)
    discard = later & (suit != lead) & (suit != 0)
    step = torch.arange(40, device=dev)[None, :, None].expand(b, 40, 4)
    first = torch.where(discard[..., None] & seat, step, torch.full_like(step, 99)).amin(1)   # [b, 4]
    first_suit = suit.gather(1, first.clamp(max=39))
    first_disc = F.one_hot(first_suit, 4).float() * (first < 99)[..., None]
    overtook = later & (st.view(b, 40) > best_before) & ((best_rel_b - rel) % 4 == 2)
    overtook_n = (seat & overtook[..., None]).sum(1)[:, 1:].float() / 10

    return torch.cat([
        (unseen & (n_poss == 1)).float(), (unseen & (n_poss == 2)).float(), certain.reshape(b, 120).float(),
        slack / 10, (slack == 0).float(), can_cut.reshape(b, 9).float(), trumps_possible / 10,
        wins_now.float(), sure.float(), partner_after,
        mod3, left, unseen_units, hand_units,
        hi.reshape(b, 12), lo.reshape(b, 12), first_disc[:, 1:].reshape(b, 12), overtook_n,
    ], 1)


@torch.no_grad()
def future_targets(data, chunk=65536):
    """Training-only targets from the rest of each stored hand (E1 plays greedily, so every hand is
    complete in the data): next card of each other player, who wins the current trick, and the
    share of the hand's points my team still wins (current trick included)."""
    obs, hand = data["obs"], data["hand"]
    m = obs.shape[0]
    t = torch.empty(m, dtype=torch.long)
    for i in range(0, m, chunk):
        t[i:i + chunk] = (obs[i:i + chunk, :G0].view(-1, 40, CARD_F)[..., 3:7].float().sum((1, 2)) + 0.5).long()
    last = torch.full((int(hand.max()) + 1,), -1, dtype=torch.long)
    last[hand[t == 39]] = torch.nonzero(t == 39).squeeze(1)
    assert (last[hand.unique()] >= 0).all(), "incomplete hands in the data"
    nxt = torch.empty(m, 3, dtype=torch.long)
    win = torch.empty(m, dtype=torch.long)
    value = torch.empty(m)
    units_of = torch.tensor(RANK_UNITS)
    for i in range(0, m, chunk):
        fin = obs[last[hand[i:i + chunk]]].float()
        card, rel = history(fin)
        card[:, 39] = fin[:, :G0].view(-1, 40, CARD_F)[..., 0].argmax(-1)   # the last card is still in hand
        rel[:, 39] = 0
        tt = t[i:i + chunk]
        r = (rel - rel.gather(1, tt[:, None])) % 4                          # player relative to this actor
        s = torch.arange(40)[None]
        for k in range(1, 4):
            first = torch.where((s > tt[:, None]) & (r == k), s, torch.full_like(r, 99)).amin(1)
            nxt[i:i + chunk, k - 1] = torch.where(first < 40, card.gather(1, first.clamp(max=39)[:, None]).squeeze(1), -1)
        st = trick_strength(card.view(-1, 10, 4), torch.ones(card.shape[0], 10, 4, dtype=torch.bool))
        winner = r.view(-1, 10, 4).gather(2, st.argmax(2, keepdim=True)).squeeze(2)   # [b, 10]
        win[i:i + chunk] = winner.gather(1, (tt // 4)[:, None]).squeeze(1)
        pts = units_of[card.clamp(min=0) % 10].view(-1, 10, 4).sum(2)
        pts[:, 9] += 3
        mine = (winner % 2 == 0) & (torch.arange(10)[None] >= (tt // 4)[:, None])
        value[i:i + chunk] = (pts * mine).sum(1) / 35.0
    return {"next": nxt.to(torch.int8), "win": win.to(torch.int8), "value": value.half()}


def swap_suits(d):
    """Random permutation of the three side suits per position (the trump stays suit 0)."""
    src, inv, dst = random_side_suits(d["obs"].shape[0], d["obs"].device)
    out = dict(d)
    out["obs"] = swap_obs(d["obs"], src, inv)
    for k in ("legal", "holder", "hidden", "pi"):
        out[k] = swap_cards(d[k], src)
    if "next" in d:
        nx = d["next"].long()
        out["next"] = torch.where(nx >= 0, dst.gather(1, nx.clamp(min=0)), nx)
    return out


# ---------------------------------------------------------------- models
class GLUBlock(nn.Module):
    """Pre-norm gated block (SwiGLU); hidden size 2/3 of the width keeps the parameters of a ResBlock."""

    def __init__(self, width: int):
        super().__init__()
        h = round(2 * width / 3)
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, 2 * h)
        self.fc2 = nn.Linear(h, width)

    def forward(self, x):
        a, g = self.fc1(self.norm(x)).chunk(2, -1)
        return x + self.fc2(F.silu(g) * a)


class MLPNet(nn.Module):
    """The current architecture: flat observation -> residual MLP -> card logits and hidden-card logits.

    `repeat` applies the same blocks several times (more computation, no more parameters); `read`
    appends the read features to the input; `aux` adds training-only heads."""

    def __init__(self, width: int, blocks: int, block: str = "res", repeat: int = 1, read: bool = False, aux: bool = False,
                 more: bool = False):
        super().__init__()
        self.read, self.more, self.repeat = read, more, repeat
        self.inp = nn.Linear(ACTOR_DIM + (READ_DIM if read else 0) + (MORE_DIM if more else 0), width)
        self.blocks = nn.ModuleList([(ResBlock if block == "res" else GLUBlock)(width) for _ in range(blocks)])
        self.norm = nn.LayerNorm(width)
        self.card_head = nn.Linear(width, 40)
        self.belief_head = nn.Linear(width, 120)
        self.aux_head = nn.Linear(width, 120 + 4 + 1) if aux else None

    def forward(self, obs, legal, with_aux=False):
        x = torch.cat([obs] + ([read_features(obs)] if self.read else []) + ([more_features(obs)] if self.more else []), 1)
        h = F.gelu(self.inp(x))
        for _ in range(self.repeat):
            for blk in self.blocks:
                h = blk(h)
        h = F.gelu(self.norm(h))
        out = (self.card_head(h).float().masked_fill(~legal, NEG), self.belief_head(h).float().view(-1, 40, 3))
        if with_aux:
            return out + (self.aux_head(h).float(),)
        return out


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


def losses(model, d, dev, aux=False):
    obs, legal = d["obs"].to(dev).float(), d["legal"].to(dev)
    holder, hidden = d["holder"].to(dev).long(), d["hidden"].to(dev)
    pi = d["pi"].to(dev).float()
    out = model(obs, legal, with_aux=True) if aux else model(obs, legal)
    logits, belief = out[0], out[1]
    nll = F.cross_entropy(belief.reshape(-1, 3), holder.reshape(-1), reduction="none").view(-1, 40)
    n_hidden = hidden.sum(1)
    belief_loss = (nll * hidden).sum(1) / n_hidden.clamp(min=1)
    free = legal.sum(1) > 1
    logp = logits.log_softmax(1).masked_fill(~legal, 0.0)
    pol_loss = -(pi * logp).sum(1)  # cross-entropy to E1's distribution
    r = {"bl": belief_loss, "nh": n_hidden, "pl": pol_loss, "free": free,
         "agree": logits.argmax(1) == pi.argmax(1), "belief": belief, "holder": holder, "hidden": hidden}
    if aux:
        z = out[2]
        nx = d["next"].to(dev).long()
        has = nx >= 0
        nl = F.cross_entropy(z[:, :120].reshape(-1, 40), nx.clamp(min=0).reshape(-1), reduction="none").view(-1, 3)
        r["aux"] = ((nl * has).sum(1) / has.sum(1).clamp(min=1)
                    + F.cross_entropy(z[:, 120:124], d["win"].to(dev).long(), reduction="none")
                    + 10 * (z[:, 124] - d["value"].to(dev).float()) ** 2)
    return r


@torch.no_grad()
def evaluate(model, val, dev, chunk=8192):
    model.eval()
    aux = getattr(model, "aux_head", None) is not None and "value" in val
    s = {"belief_nll": 0.0, "belief_acc": 0.0, "n_hidden": 0, "policy_xent": 0.0, "agree_e1": 0.0, "n_free": 0,
         "value_rmse": 0.0, "trick_acc": 0.0}
    m = val["obs"].shape[0]
    for i in range(0, m, chunk):
        d = {k: v[i:i + chunk] for k, v in val.items()}
        r = losses(model, d, dev)
        free = r["free"]
        s["belief_nll"] += (r["bl"] * r["nh"]).sum().item()
        s["belief_acc"] += ((r["belief"].argmax(-1) == r["holder"]) & r["hidden"]).sum().item()
        s["n_hidden"] += r["nh"].sum().item()
        s["policy_xent"] += r["pl"][free].sum().item()
        s["agree_e1"] += r["agree"][free].sum().item()
        s["n_free"] += free.sum().item()
        if aux:
            z = model(d["obs"].to(dev).float(), d["legal"].to(dev), with_aux=True)[2]
            s["value_rmse"] += ((z[:, 124] - d["value"].to(dev).float()) ** 2).sum().item()
            s["trick_acc"] += (z[:, 120:124].argmax(1) == d["win"].to(dev).long()).sum().item()
    model.train()
    out = {"belief_nll": s["belief_nll"] / s["n_hidden"], "belief_acc": s["belief_acc"] / s["n_hidden"],
           "policy_xent": s["policy_xent"] / s["n_free"], "agree_e1": s["agree_e1"] / s["n_free"]}
    if aux:
        out["value_rmse"] = 35 / 3 * (s["value_rmse"] / m) ** 0.5     # in hand points
        out["trick_acc"] = s["trick_acc"] / m
    return out


def load_split(args):
    data = torch.load(resolve(args.data), weights_only=False)
    if getattr(args, "with_future", False):
        data.update(future_targets(data))
    hands = data["hand"].unique()
    is_val = torch.isin(data["hand"], hands[::round(1 / args.val)])  # whole hands held out
    val = {k: v[is_val] for k, v in data.items()}
    tr = {k: v[~is_val] for k, v in data.items()}
    del data
    return tr, val


def tag_of(args):
    if args.model == "tf":
        return f"tf d{args.d} L{args.layers} h{args.heads}"
    t = f"mlp {args.width}x{args.blocks}"
    t += f" {args.block}" if args.block != "res" else ""
    t += f" rep{args.repeat}" if args.repeat > 1 else ""
    t += " read" if args.read else ""
    t += " more" if args.more else ""
    t += " aug" if args.augment else ""
    t += f" aux{args.aux:g}" if args.aux else ""
    t += f" bw{args.belief_weight:g}" if args.belief_weight != 1.0 else ""
    t += f" ep{args.epochs}" if args.epochs != 4 else ""
    t += f" s{args.seed}" if args.seed else ""
    return t + (f" {args.note}" if args.note else "")


def fit(args, tr=None, val=None):
    torch.manual_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    dev = pick_device(args.device)
    if tr is None:
        args.with_future = args.aux > 0
        tr, val = load_split(args)
    if args.max_positions:
        tr = {k: v[:args.max_positions] for k, v in tr.items()}
    n_tr = tr["obs"].shape[0]

    if args.model == "e1":
        model = E1Heads(load_checkpoint(args.base, dev)).to(dev)
        print(json.dumps({"model": "e1", **evaluate(model, val, dev)}), flush=True)
        return
    model = (MLPNet(args.width, args.blocks, args.block, args.repeat, args.read, args.aux > 0, args.more) if args.model == "mlp"
             else CardTransformer(args.d, args.layers, args.heads, args.ff)).to(dev)
    n_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("aux_head"))
    tag = tag_of(args)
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
    history_ = []
    keys = [k for k in tr if k != "hand"]
    for epoch in range(args.epochs):
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, args.minibatch):
            lr = args.lr * min(1.0, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * step / steps))
            for g in opt.param_groups:
                g["lr"] = lr
            idx = perm[i:i + args.minibatch]
            d = {k: tr[k][idx].to(dev) for k in keys}
            if args.augment:
                d = swap_suits(d)
            r = losses(model, d, dev, aux=args.aux > 0)
            free = r["free"]
            loss = args.belief_weight * r["bl"].mean() + args.policy_weight * (r["pl"] * free).sum() / free.sum().clamp(min=1)
            if args.aux > 0:
                loss = loss + args.aux * r["aux"].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        r = evaluate(model, val, dev)
        history_.append(r)
        print(f"epoch {epoch + 1}: " + " | ".join(f"{k} {v:.4f}" for k, v in r.items())
              + f" | {(time.time() - t0) / 60:.1f} min", flush=True)
    result = {"model": tag, "params": n_params, "forward_ms_4096": round(ms, 1), "train_positions": n_tr,
              "train_min": round((time.time() - t0) / 60, 1), **history_[-1]}
    print(json.dumps(result), flush=True)
    if args.save:
        torch.save({"model": args.model, "args": vars(args), "state": model.state_dict(), "result": result}, resolve(args.save))
    if args.log:
        with open(resolve(args.log), "a") as f:
            f.write(json.dumps(result) + "\n")


def sweep(args, parser):
    """One data load, one model per grid line (each line: `fit` options, # for comments)."""
    lines = [ln.split("#")[0].strip() for ln in resolve(args.grid).read_text().splitlines()]
    runs = [parser.parse_args(["fit", "--data", args.data, "--model", "mlp", "--log", args.log,
                               "--device", args.device, "--threads", str(args.threads), "--epochs", "4"] + shlex.split(ln))
            for ln in lines if ln]
    args.with_future = any(r.aux > 0 for r in runs)
    tr, val = load_split(args)
    print(f"{len(runs)} runs, {tr['obs'].shape[0]:,} training positions", flush=True)
    for r in runs:
        fit(r, tr, val)
    print("SWEEP DONE", flush=True)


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
    f.add_argument("--block", choices=["res", "glu"], default="res")
    f.add_argument("--repeat", type=int, default=1, help="apply the blocks this many times (weight-tied depth)")
    f.add_argument("--read", action="store_true", help="append the read features of the other players")
    f.add_argument("--more", action="store_true", help="append the E-A2 features (certain deductions, trick, score, signals)")
    f.add_argument("--augment", action="store_true", help="random permutation of the three side suits")
    f.add_argument("--aux", type=float, default=0.0, help="weight of the extra training-only targets")
    f.add_argument("--belief-weight", type=float, default=1.0)
    f.add_argument("--note", default="")
    w = sub.add_parser("sweep")
    w.add_argument("--data", required=True)
    w.add_argument("--grid", required=True)
    w.add_argument("--log", required=True)
    w.add_argument("--val", type=float, default=0.1)
    w.add_argument("--device", default="auto")
    w.add_argument("--threads", type=int, default=0)
    args = p.parse_args()
    {"gen": gen, "fit": fit}[args.cmd](args) if args.cmd != "sweep" else sweep(args, p)


if __name__ == "__main__":
    main()
