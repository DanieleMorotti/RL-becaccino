"""Read features: what the play so far says about the other players, worked out from the actor's
observation (so the simulator, the search, the server and the browser all get them from the same input).

Per other player and suit: cards played, leads, high leads, discards, points thrown on a trick the
partner was winning, points given to the opponents, and the highest rank still possible after
following low on a trick the opponents were winning. Per hidden card and other player: excluded by
a void, above that ceiling. Chosen with the supervised benchmark (E-A1, E-A2 in EXPERIMENTS.md).
The browser copy is `readFeatures` in web/rlBot.ts and must stay identical.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .venv import ACTOR_DIM, CARD_F, RANK_UNITS

G0 = 40 * CARD_F                      # start of the game-level features
READ_DIM = 7 * 12 + 2 * 3 * 40


def history(obs):
    """Card played at each step so far (-1 if not yet) and its player relative to the actor."""
    b, dev = obs.shape[0], obs.device
    cf = obs[:, :G0].view(b, 40, CARD_F)
    played = cf[..., 3:7].sum(-1) > 0.5
    rel = cf[..., 3:7].argmax(-1)
    step = cf[..., 8:18].argmax(-1) * 4 + cf[..., 18:22].argmax(-1)
    slot = torch.where(played, step, torch.full_like(step, 40))
    card_at = torch.full((b, 41), -1, dtype=torch.long, device=dev)
    card_at.scatter_(1, slot, torch.arange(40, device=dev).expand(b, 40))
    rel_at = torch.zeros((b, 41), dtype=torch.long, device=dev)
    rel_at.scatter_(1, slot, rel)
    return card_at[:, :40], rel_at[:, :40]


def trick_strength(card, valid):
    """[..., 4] cards of a trick in play order -> strength of each card (trump = suit 0)."""
    c = card.clamp(min=0)
    suit, rank = c // 10, c % 10
    lead = suit[..., :1]
    st = torch.where(suit == 0, 20 + rank, torch.where(suit == lead, 10 + rank, torch.zeros_like(rank)))
    return st.masked_fill(~valid, -1)


def read_features(obs):
    """Per-player signals worked out from the play so far (only what the actor has seen).

    Per other player and suit: cards played, leads, high leads, discards, points thrown on a trick
    the partner was winning, points given to the opponents, and the highest rank they can still
    hold after following low on a trick the opponents were winning. Per hidden card and other
    player: excluded by a void, above that ceiling.
    """
    b, dev = obs.shape[0], obs.device
    card, rel = history(obs)
    valid = card >= 0
    c = card.clamp(min=0)
    suit, rank = c // 10, c % 10
    units = torch.tensor(RANK_UNITS, device=dev)[rank].float()
    st = trick_strength(card.view(b, 10, 4), valid.view(b, 10, 4))
    cm, ci = torch.cummax(st, dim=2)
    best_before = torch.cat([torch.full_like(cm[..., :1], -1), cm[..., :-1]], 2).view(b, 40)
    best_idx = torch.cat([torch.zeros_like(ci[..., :1]), ci[..., :-1]], 2)
    best_card = card.view(b, 10, 4).gather(2, best_idx).view(b, 40).clamp(min=0)
    best_rel = rel.view(b, 10, 4).gather(2, best_idx).view(b, 40)
    pos = torch.arange(40, device=dev) % 4
    lead = suit.view(b, 10, 4)[..., :1].expand(b, 10, 4).reshape(b, 40)
    later = valid & (pos >= 1)
    beat = st.view(b, 40) > best_before
    partner_win = later & ((best_rel - rel) % 2 == 0)
    opp_win = later & ((best_rel - rel) % 2 == 1)
    followed = suit == lead
    ceil_event = later & followed & ~beat & opp_win & (best_card // 10 == lead)
    led = valid & (pos == 0)
    seat = F.one_hot(rel, 4).float() * valid[..., None]
    soh = F.one_hot(suit, 4).float()

    def agg(x):
        return torch.einsum("bs,bsk,bsu->bku", x.float(), seat, soh)[:, 1:]

    counts = [agg(valid) / 10, agg(led) / 10, agg(led & (rank >= 7)) / 10,
              agg(valid & ~followed & (suit != 0)) / 10,
              agg(units * (partner_win & ~beat)) / 9, agg(units * (opp_win & ~beat)) / 9]
    mask = (seat[:, :, :, None] * soh[:, :, None, :]).bool() & ceil_event[:, :, None, None]
    ceil = torch.where(mask, (best_card % 10)[:, :, None, None].float(), torch.full_like(mask, 9, dtype=torch.float))
    ceil = ceil.amin(1)[:, 1:]                                       # [b, 3 players, 4 suits]
    unseen = obs[:, :G0].view(b, 40, CARD_F)[..., 2] > 0.5
    csuit = torch.arange(40, device=dev) // 10
    crank = (torch.arange(40, device=dev) % 10).float()
    void = obs[:, G0 + 22:G0 + 34].view(b, 3, 4) > 0.5
    excluded = void[:, :, csuit] & unseen[:, None]
    above = (crank > ceil[:, :, csuit]) & unseen[:, None]
    return torch.cat([torch.stack(counts, 1).reshape(b, 72), ceil.reshape(b, 12) / 9,
                      excluded.reshape(b, 120).float(), above.reshape(b, 120).float()], 1)


# ------------------------------------------------------------- side-suit swapping
# With the briscola always suit 0, any permutation of suits 1-3 gives an equivalent position.
PERMS = torch.tensor([[0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 1, 3], [0, 2, 3, 1], [0, 3, 1, 2], [0, 3, 2, 1]])
SUIT_SLICES = [(G0, 4, 1), (G0 + 22, 4, 3), (G0 + 41, 4, 1), (G0 + 45, 4, 1)]  # lead, voids x3, unseen, mine


def random_side_suits(b: int, dev):
    """A random side-suit permutation per row: (src [b, 40] old card at each new id,
    inv [b, 4] old suit at each new suit, dst [b, 40] new id of each old card)."""
    p = PERMS.to(dev)[torch.randint(6, (b,), device=dev)]             # old suit -> new suit
    c = torch.arange(40, device=dev)
    dst = p[:, c // 10] * 10 + c % 10
    return dst.argsort(1), p.argsort(1), dst


def swap_obs(obs, src, inv):
    """The actor observation of the same position with the side suits relabelled."""
    b = obs.shape[0]
    cards = obs[:, :G0].view(b, 40, CARD_F).gather(1, src[..., None].expand(b, 40, CARD_F)).reshape(b, G0)
    g = obs[:, G0:ACTOR_DIM].clone()
    for start, n, reps in SUIT_SLICES:
        blk = obs[:, start:start + n * reps].view(b, reps, n)
        g[:, start - G0:start - G0 + n * reps] = blk.gather(2, inv[:, None].expand(b, reps, n)).reshape(b, n * reps)
    if obs.shape[1] == ACTOR_DIM:
        return torch.cat([cards, g], 1)
    # calls block (venv.call_block): per card [40, 3], per seat x suit [4, 4, 3], current trick [3]
    c = obs[:, ACTOR_DIM:]
    per_card = swap_cards(c[:, :120].view(b, 40, 3), src).reshape(b, 120)
    seat = c[:, 120:168].view(b, 4, 4, 3)
    seat = seat.gather(2, inv[:, None, :, None].expand(b, 4, 4, 3)).reshape(b, 48)
    return torch.cat([cards, g, per_card, seat, c[:, 168:]], 1)


def swap_cards(x, src):
    """Any per-card tensor [b, 40, ...] relabelled the same way."""
    idx = src.view(src.shape + (1,) * (x.dim() - 2)).expand_as(x)
    return x.gather(1, idx)
