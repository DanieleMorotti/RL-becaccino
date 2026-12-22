"""The usual meaning of the word busso, taught during training as a habit (`--busso`)."""
from __future__ import annotations

import torch

from .venv import N_CALLS, VecEnv

GOOD = 8  # rank index of the 2; the 3 is 9
BUSSO_TRICKS = 6  # a player with fewer than five cards left is not expected to say busso


def busso_spot(env: VecEnv, card: torch.Tensor):
    """For the leader about to play `card`: ([N] it calls for a busso, [N] a busso would be true).

    Busso says "I keep the 2 or the 3 of this suit: win this trick with your highest card and lead
    the suit back, so I win the next one". It is true when the leader keeps one of them, and expected
    when it also leads a card below the ace in the first tricks."""
    kept = env.hand_mask().clone()
    kept[env.ar, card] = False
    good = (kept & (env.CARD_SUIT[None, :] == (card // 10)[:, None]) & (env.CARD_RANK[None, :] >= GOOD)).any(1)
    return good & (card % 10 < GOOD - 1) & (env.t // 4 < BUSSO_TRICKS), good


class BussoHabit:
    """Teaches busso's meaning as a habit, not as a rule, to the player who says it and to its partner.

    A lapse costs `points` hand points on that player's own decision only (its advantage). It is not
    part of the team's return: a partner who ignores a busso must not make saying it look bad. The
    game and its score are unchanged, so a bot still breaks the habit when its cards make that worth more.
    Lapses: saying busso without keeping the 2 or 3; not saying it where it is expected; not answering
    with the highest card of the suit when it would take the trick; not leading the suit back after winning.
    The two lapses of the word are counted against their average over the words for the card led, so they
    teach what to say with that card and never make the card itself look bad.
    In a share `practice` of the hands every expected busso is said for the leader, so that partners
    always have bussos to learn from."""

    def __init__(self, env: VecEnv, points: float, practice: float):
        self.env, self.pen = env, points / 11.0  # the return of a hand is (points0 - points1) / 11
        n, d = env.N, env.device
        self.forced = torch.arange(n, device=d) < round(practice * n)
        self.owed = torch.full((n,), -1, device=d, dtype=torch.long)  # suit the next leader should lead
        # expected / said, busso / true, asked / answered, owed / led back
        self.counts = torch.zeros(8, device=d)

    def _count(self, k, due, ok):
        self.counts[k] += due.sum()
        self.counts[k + 1] += (due & ok).sum()

    def call_mask(self, card, mask):
        """The calls allowed, with busso as the only one where it is said for the leader."""
        self.spot, self.true = busso_spot(self.env, card)
        self.said_for = self.forced & self.spot
        only = torch.arange(N_CALLS, device=mask.device) == 1
        return torch.where(self.said_for[:, None], only[None, :], mask)

    def lapse(self, t: int, card, call, p_busso):
        """[N] penalty of this decision; called before the card is played. `p_busso`: the leader's
        probability of saying busso with this card."""
        env, pos = self.env, t % 4
        miss = torch.zeros(env.N, device=env.device)
        hand = env.hand_mask()
        if pos == 0:
            busso, free = call == 1, ~self.said_for
            self._count(0, self.spot & ~self.forced, busso)
            self._count(2, busso & free, self.true)
            said = busso.float() - p_busso  # averages to 0 over the words
            miss += torch.where(self.spot, -said, torch.where(self.true, torch.zeros_like(said), said)) * free
            due = (hand & (env.CARD_SUIT[None, :] == self.owed[:, None])).any(1)  # owed = -1 matches no card
            back = card // 10 == self.owed
            self._count(6, due, back)
            miss += (due & ~back).float()
        elif pos == 2:
            self.busso, self.partner, self.suit = env.cur_call == 1, env.cur.clone(), env.lead_suit.clone()
            in_suit = hand & (env.CARD_SUIT[None, :] == env.lead_suit[:, None])
            high, best = torch.where(in_suit, env.CARD_RANK[None, :], -1).max(1).values, env.best_card
            due = self.busso & (best // 10 == env.lead_suit) & (high > best % 10)
            top = card % 10 == high  # in the led suit: a player who holds it must follow
            self._count(4, due, top)
            miss += (due & ~top).float()
        return self.pen * miss

    def after_step(self, t: int):
        if t % 4 == 3:
            won = self.busso & (self.env.cur == self.partner)
            self.owed = torch.where(won, self.suit, torch.full_like(self.suit, -1))

    def stats(self):
        c = self.counts.tolist()
        return {k: c[2 * i + 1] / max(c[2 * i], 1.0)
                for i, k in enumerate(("busso_said", "busso_true", "busso_answer", "busso_lead_back"))}
