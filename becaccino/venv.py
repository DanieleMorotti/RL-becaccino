"""Vectorised Becaccino / Maraffone simulator (PyTorch tensors, runs on CPU or GPU).

All N hands advance in lockstep: one trump choice, then exactly 40 card plays, so
every env in the batch is always at the same step `t` (only the acting seat differs).

Conventions
-----------
* Card id = suit * 10 + rank, rank index ascending in trick strength:
      4 5 6 7 F H K A 2 3   ->  0..9
* Seats 0..3, play order is seat -> seat+1 (mod 4), teams are seat % 2 (partner = seat+2).
  (The TypeScript engine walks `playerOrder` backwards; see bridge.py for the mapping.)
* After the trump is chosen the deck is *rotated* so that the trump suit is always
  suit 0 ("canonical frame").  `trump_real` remembers the real suit so card ids can be
  mapped back:  real_id = (canon_id + 10 * trump_real) % 40.
* Units are thirds of a point: A=3, 2/3/K/H/F=1, last trick +3  (35 per hand).
  Hand points = units // 3 per team (always 11 in total).
* Calls: the player leading a trick may add one call about the suit led
  (0 none, 1 busso, 2 volo, 3 striscio).  Busso is a request (always allowed when leading).
  With `truthful` (default) volo needs the led card to be the last of its suit in hand and
  striscio needs at least one more card of that suit below the ace (K down to 4).
  The observation has a block about calls at the end (CALL_DIM); its first ACTOR_DIM
  features are unchanged, so networks trained without calls read obs[:, :ACTOR_DIM].
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

SUITS = ["CUPS", "COINS", "CLUBS", "SWORDS"]
RANKS = ["4", "5", "6", "7", "F", "H", "K", "1", "2", "3"]  # ascending strength
RANK_UNITS = [0, 0, 0, 0, 1, 1, 1, 3, 1, 1]
TOTAL_UNITS = 35

CARD_F = 26          # per-card dynamic features (actor)
GLOBAL_F = 51        # global features
ACTOR_DIM = 40 * CARD_F + GLOBAL_F   # observation without calls
CRITIC_EXTRA = 120   # hidden hands of the 3 other players (critic only)
PHASE_FLAG_IDX = ACTOR_DIM - 1

CALLS = ["", "Busso", "Volo", "Striscio"]
N_CALLS = len(CALLS)
LOW_RANKS = 7        # rank index below the ace (4 .. K): the cards striscio talks about
# call block: card led with each call [40 x 3], each relative seat has called each call on
# each suit [4 x 4 x 3], call of the current trick [3]
CALL_DIM = 40 * 3 + 4 * 4 * 3 + 3
OBS_DIM = ACTOR_DIM + CALL_DIM


def card_name(card_id: int) -> str:
    return f"{SUITS[card_id // 10]}-{RANKS[card_id % 10]}"


def card_id(name: str) -> int:
    suit, rank = name.split("-")
    return SUITS.index(suit) * 10 + RANKS.index(rank)


class VecEnv:
    def __init__(self, n: int, device: str | torch.device = "cpu", seed: int | None = None,
                 truthful: bool = True):
        self.N = n
        self.truthful = truthful
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device)
        if seed is not None:
            self.gen.manual_seed(seed)
        d = self.device
        self.ar = torch.arange(n, device=d)
        self.CARD_SUIT = torch.arange(40, device=d) // 10
        self.CARD_RANK = torch.arange(40, device=d) % 10
        self.CARD_UNITS = torch.tensor(RANK_UNITS, device=d).repeat(4)
        self.reset()

    # ------------------------------------------------------------------ setup
    def random_deal(self) -> torch.Tensor:
        perm = torch.rand(self.N, 40, generator=self.gen, device=self.device).argsort(dim=1)
        return perm % 4

    def reset(self, owner: torch.Tensor | None = None, chooser: torch.Tensor | None = None):
        n, d = self.N, self.device
        self.owner = self.random_deal() if owner is None else owner.to(d).clone()
        if chooser is None:
            chooser = torch.randint(0, 4, (n,), generator=self.gen, device=d)
        self.chooser = chooser.to(d).clone()
        self.trump_real = torch.full((n,), -1, device=d, dtype=torch.long)
        self.played_step = torch.full((n, 40), -1, device=d, dtype=torch.long)
        self.won = torch.zeros(n, 40, device=d, dtype=torch.bool)
        self.void = torch.zeros(n, 4, 4, device=d, dtype=torch.bool)
        self.units = torch.zeros(n, 2, device=d, dtype=torch.long)
        self.cur = self.chooser.clone()
        self.lead_suit = torch.full((n,), -1, device=d, dtype=torch.long)
        self.best_card = torch.full((n,), -1, device=d, dtype=torch.long)
        self.best_seat = torch.full((n,), -1, device=d, dtype=torch.long)
        self.table_units = torch.zeros(n, device=d, dtype=torch.long)
        self.call_card = torch.zeros(n, 40, device=d, dtype=torch.long)   # call made with each led card
        self.cur_call = torch.zeros(n, device=d, dtype=torch.long)        # call of the current trick
        self.t = 0
        return self

    STATE = ("owner", "chooser", "trump_real", "played_step", "won", "void", "units",
             "cur", "lead_suit", "best_card", "best_seat", "table_units", "call_card", "cur_call")

    def clone(self) -> "VecEnv":
        other = object.__new__(VecEnv)
        other.__dict__.update(self.__dict__)
        for k in self.STATE:
            setattr(other, k, getattr(self, k).clone())
        return other

    def select(self, rows: torch.Tensor) -> "VecEnv":
        """New env made of the given rows (rows may repeat)."""
        other = object.__new__(VecEnv)
        other.__dict__.update(self.__dict__)
        for k in self.STATE:
            setattr(other, k, getattr(self, k)[rows])
        other.N = rows.numel()
        other.ar = torch.arange(other.N, device=self.device)
        return other

    def rotated_owner(self, suit: torch.Tensor | int) -> torch.Tensor:
        """Deal expressed in the frame where `suit` is suit 0."""
        if isinstance(suit, int):
            suit = torch.full((self.N,), suit, device=self.device, dtype=torch.long)
        idx = (torch.arange(40, device=self.device)[None, :] + 10 * suit[:, None]) % 40
        return self.owner.gather(1, idx)

    def choose_trump(self, suit: torch.Tensor):
        assert self.t == 0
        self.owner = self.rotated_owner(suit)
        self.trump_real = suit.clone()

    # ------------------------------------------------------------ observation
    def hand_mask(self, seat: torch.Tensor | None = None) -> torch.Tensor:
        seat = self.cur if seat is None else seat
        return (self.owner == seat[:, None]) & (self.played_step < 0)

    def legal_mask(self) -> torch.Tensor:
        in_hand = self.hand_mask()
        follow = in_hand & (self.CARD_SUIT[None, :] == self.lead_suit[:, None])
        return torch.where(follow.any(1, keepdim=True), follow, in_hand)

    def call_mask(self, card: torch.Tensor) -> torch.Tensor:
        """[N, 4] calls allowed with `card` (none is always allowed; calls only on the lead)."""
        mask = torch.zeros(self.N, N_CALLS, device=self.device, dtype=torch.bool)
        mask[:, 0] = True
        if self.t % 4 != 0:
            return mask
        mask[:, 1:] = True
        if self.truthful:
            in_hand = self.hand_mask()
            in_hand[self.ar, card] = False
            same = self.CARD_SUIT[None, :] == (card // 10)[:, None]
            mask[:, 2] = ~(in_hand & same).any(1)
            mask[:, 3] = (in_hand & same & (self.CARD_RANK[None, :] < LOW_RANKS)).any(1)
        return mask

    def call_block(self, owner: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
        """The calls part of the observation [N, CALL_DIM], relative to the acting seat."""
        n = self.N
        oh = F.one_hot(self.call_card, N_CALLS)[..., 1:].float()                  # [N, 40, 3]
        rel = F.one_hot((owner - cur[:, None]) % 4, 4).float()                     # [N, 40, 4]
        seat = torch.einsum("nsr,nsc->nrc", rel.view(n * 4, 10, 4), oh.view(n * 4, 10, 3))
        seat = seat.view(n, 4, 4, 3).transpose(1, 2).clamp(max=1.0)               # [N, rel, suit, 3]
        now = F.one_hot(self.cur_call, N_CALLS)[:, 1:].float()
        return torch.cat([oh.reshape(n, 120), seat.reshape(n, 48), now], dim=-1)

    def observe(self, owner: torch.Tensor | None = None, trump_phase: bool = False):
        """Returns (actor_obs [N, OBS_DIM], critic_extra [N, 120], legal [N, 40]).

        Everything is relative to the acting seat: rel 0 = me, 1 = next to play,
        2 = partner, 3 = previous.  `owner` can be overridden to evaluate a
        hypothetical trump rotation before the trump is chosen.
        """
        owner = self.owner if owner is None else owner
        n, d = self.N, self.device
        cur = self.cur
        played = self.played_step >= 0
        rel = (owner - cur[:, None]) % 4
        mine = rel == 0
        in_hand = mine & ~played
        unseen = ~mine & ~played
        same_lead = self.CARD_SUIT[None, :] == self.lead_suit[:, None]
        follow = in_hand & same_lead
        legal = torch.where(follow.any(1, keepdim=True), follow, in_hand)

        step = self.played_step.clamp(min=0)
        playedf = played.unsqueeze(-1)
        on_table = played & (self.played_step >= 4 * (self.t // 4))
        u = unseen.view(n, 4, 10).float()
        cs = u.cumsum(-1)
        higher_unseen = ((cs[..., -1:] - cs) / 9.0).view(n, 40)
        has_best = self.best_card >= 0
        best_oh = F.one_hot(self.best_card.clamp(min=0), 40).bool() & has_best[:, None]

        cf = torch.cat(
            [
                in_hand.unsqueeze(-1),
                legal.unsqueeze(-1),
                unseen.unsqueeze(-1),
                F.one_hot(rel, 4).bool() & playedf,
                on_table.unsqueeze(-1),
                F.one_hot(step // 4, 10).bool() & playedf,
                F.one_hot(step % 4, 4).bool() & playedf,
                self.won.unsqueeze(-1),
                same_lead.unsqueeze(-1),
                best_oh.unsqueeze(-1),
            ],
            dim=-1,
        ).float()
        cf = torch.cat([cf, higher_unseen.unsqueeze(-1)], dim=-1)  # [N, 40, 26]

        has_lead = self.lead_suit >= 0
        lead_oh = F.one_hot(self.lead_suit.clamp(min=0), 4).float() * has_lead[:, None]
        pos_oh = torch.zeros(n, 4, device=d)
        pos_oh[:, self.t % 4] = 1.0
        trick_oh = torch.zeros(n, 10, device=d)
        trick_oh[:, min(self.t // 4, 9)] = 1.0
        chooser_oh = F.one_hot((self.chooser - cur) % 4, 4).float()
        seats = (cur[:, None] + torch.arange(1, 4, device=d)[None, :]) % 4  # [N, 3]
        voids = self.void.gather(1, seats[:, :, None].expand(n, 3, 4)).reshape(n, 12).float()
        team = cur % 2
        my_units = self.units.gather(1, team[:, None]).float() / TOTAL_UNITS
        opp_units = self.units.gather(1, (1 - team)[:, None]).float() / TOTAL_UNITS
        table_units = self.table_units[:, None].float() / 9.0
        best_rel = (self.best_seat - cur) % 4
        best_rel_oh = F.one_hot(best_rel, 4).float() * has_best[:, None]
        partner_winning = (has_best & (best_rel == 2))[:, None].float()
        unseen_per_suit = u.sum(-1) / 10.0
        mine_per_suit = in_hand.view(n, 4, 10).float().sum(-1) / 10.0
        phase = torch.full((n, 1), 1.0 if trump_phase else 0.0, device=d)
        g = torch.cat(
            [lead_oh, pos_oh, trick_oh, chooser_oh, voids, my_units, opp_units, table_units,
             best_rel_oh, unseen_per_suit, mine_per_suit, partner_winning, phase],
            dim=-1,
        )
        actor = torch.cat([cf.reshape(n, 40 * CARD_F), g, self.call_block(owner, cur)], dim=-1)

        relu = rel.masked_fill(played, 0)
        extra = F.one_hot(relu, 4)[..., 1:].reshape(n, CRITIC_EXTRA).float()
        return actor, extra, legal

    # ------------------------------------------------------------------- step
    def step(self, action: torch.Tensor, call: torch.Tensor | None = None) -> torch.Tensor:
        """Plays one card per env, with an optional call when leading (see `call_mask`).
        Returns the unit swing for team 0 (0 unless the trick ended)."""
        t = self.t
        pos, trick = t % 4, t // 4
        ar = self.ar
        self.played_step[ar, action] = t
        suit, rank = action // 10, action % 10
        self.table_units = self.table_units + self.CARD_UNITS[action]
        if pos == 0:
            if call is not None:
                self.call_card[ar, action] = call
                self.cur_call = call.clone()
            self.lead_suit = suit.clone()
            self.best_card = action.clone()
            self.best_seat = self.cur.clone()
        else:
            not_follow = suit != self.lead_suit
            self.void[ar, self.cur, self.lead_suit] |= not_follow
            bs, br = self.best_card // 10, self.best_card % 10
            beats = ((suit == bs) & (rank > br)) | ((suit == 0) & (bs != 0))
            self.best_card = torch.where(beats, action, self.best_card)
            self.best_seat = torch.where(beats, self.cur, self.best_seat)

        reward = torch.zeros(self.N, device=self.device, dtype=torch.long)
        if pos == 3:
            winner = self.best_seat
            gain = self.table_units + (3 if trick == 9 else 0)
            team = winner % 2
            self.units[ar, team] += gain
            reward = torch.where(team == 0, gain, -gain)
            self.won[ar, self.best_card] = True
            self.cur = winner.clone()
            self.lead_suit = torch.full_like(self.lead_suit, -1)
            self.best_card = torch.full_like(self.best_card, -1)
            self.best_seat = torch.full_like(self.best_seat, -1)
            self.table_units = torch.zeros_like(self.table_units)
            self.cur_call = torch.zeros_like(self.cur_call)
        else:
            self.cur = (self.cur + 1) % 4
        self.t = t + 1
        return reward

    @property
    def done(self) -> bool:
        return self.t >= 40

    def points(self) -> torch.Tensor:
        """[N, 2] hand points per team (floor of units / 3)."""
        return self.units // 3
