"""Agents that act on a VecEnv batch.

Interface:
    choose_trump(env)            -> LongTensor [N]   real suit index, for env.cur (the chooser)
    act(env, obs, legal, mask)   -> LongTensor [N]   canonical card id for env.cur
    call(env, obs, card, mask)   -> LongTensor [N]   optional: call made with `card` when leading
                                                     (agents without it never call, see `agent_calls`)
`mask` marks the envs in which this agent is the one to move (others may hold garbage).
None of the agents below looks at hidden hands.
"""
from __future__ import annotations

import torch

from .venv import PHASE_FLAG_IDX, VecEnv


def trump_candidates(env: VecEnv):
    """Chooser observation under each of the 4 candidate trumps: (actor [N,4,D], extra [N,4,120])."""
    obs, extra = [], []
    for s in range(4):
        o, e, _ = env.observe(owner=env.rotated_owner(s))
        obs.append(o)
        extra.append(e)
    obs = torch.stack(obs, 1)
    actor_obs = obs.clone()
    actor_obs[..., PHASE_FLAG_IDX] = 1.0
    return actor_obs, obs, torch.stack(extra, 1)


def agent_calls(agent, env: VecEnv, obs, card, mask=None) -> torch.Tensor:
    """The call each env's player makes with `card` (0 = none; only on the lead)."""
    if env.t % 4 != 0 or not hasattr(agent, "call"):
        return torch.zeros_like(card)
    return agent.call(env, obs, card, mask)


class RandomAgent:
    name = "random"

    def choose_trump(self, env: VecEnv, mask=None):
        return torch.randint(0, 4, (env.N,), generator=env.gen, device=env.device)

    def act(self, env, obs, legal, mask=None):
        return torch.multinomial(legal.float(), 1, generator=env.gen).squeeze(1)


class HeuristicAgent:
    """Hand-written rule scorer: cash masters, feed points to a winning partner, win cheaply,
    discard low otherwise.  A cheap fixed yardstick to track progress during training."""

    name = "heuristic"
    RANK_W = [0.25, 0.3, 0.35, 0.6, 1.2, 1.4, 1.7, 3.4, 3.0, 3.6]  # same weights as the TS bot

    def choose_trump(self, env: VecEnv, mask=None):
        hand = (env.owner == env.cur[:, None]).view(env.N, 4, 10).float()
        w = torch.tensor(self.RANK_W, device=env.device)
        count = hand.sum(-1)
        three, two, ace = hand[..., 9], hand[..., 8], hand[..., 7]
        value = (hand * w).sum(-1) + 0.9 * count + 0.75 * (three * two + three * ace + two * ace)
        value = value + 0.3 * (count >= 3) + 0.3 * (count >= 4)
        return value.argmax(1)

    def act(self, env: VecEnv, obs, legal, mask=None):
        n, cur = env.N, env.cur
        in_hand = env.hand_mask()
        unseen = (env.played_step < 0) & (env.owner != cur[:, None])
        u = unseen.view(n, 4, 10).float()
        cs = u.cumsum(-1)
        master = ((cs[..., -1:] - cs).view(n, 40)) == 0
        units = env.CARD_UNITS.float()[None, :]
        rank = env.CARD_RANK.float()[None, :]
        suit = env.CARD_SUIT[None, :]
        is_trump = (suit == 0).float()
        suit_len = in_hand.view(n, 4, 10).sum(-1).float()
        suit_len_card = suit_len.repeat_interleave(10, dim=1)
        unseen_trumps = u[:, 0].sum(-1, keepdim=True)
        if env.t % 4 == 0:
            opp_void = env.void[env.ar, (cur + 1) % 4] | env.void[env.ar, (cur + 3) % 4]  # [N,4]
            risk = opp_void.repeat_interleave(10, dim=1) & (unseen_trumps > 0)
            score = 0.3 * suit_len_card - 0.6 * units - 0.05 * rank - 0.5 * is_trump
            score = score + ((master & (suit != 0) & ~risk).float() * (2.0 + units))
            score = score + (master & (suit == 0) & (suit_len[:, :1] >= 4)).float() * 1.5
        else:
            bs, br = (env.best_card // 10)[:, None], (env.best_card % 10)[:, None]
            wins = ((suit == bs) & (rank > br)) | ((suit == 0) & (bs != 0))
            partner_win = (((env.best_seat - cur) % 4) == 2)[:, None]
            last = env.t % 4 == 3
            tu = env.table_units.float()[:, None]
            off_trump = is_trump * (env.lead_suit != 0)[:, None]
            safe = master | last
            win_score = (1.0 + 0.5 * tu + 0.7 * units - 0.08 * rank
                         + torch.where(safe, 1.0 + 0.5 * units, -0.8 * units)
                         - off_trump * (0.6 - 0.2 * tu).clamp(min=0))
            partner_safe = master.gather(1, env.best_card[:, None]) | last
            give = torch.where(partner_safe, 1.2 * units, 0.3 * units) - 0.05 * rank - 0.7 * is_trump
            lose = -1.2 * units - 0.06 * rank - 0.8 * is_trump
            score = torch.where(partner_win, give - wins.float(), torch.where(wins, win_score, lose))
        return score.masked_fill(~legal, -1e9).argmax(1)


class PairAgent:
    """A team of two different players: `first` sits in seat 0 or 1, `second` in seat 2 or 3."""

    def __init__(self, first, second):
        self.first, self.second = first, second

    def reset(self):
        for agent in (self.first, self.second):
            if hasattr(agent, "reset"):
                agent.reset()

    def _split(self, env, mask):
        mine = torch.ones_like(env.cur, dtype=torch.bool) if mask is None else mask
        is_first = env.cur < 2
        return is_first, mine & is_first, mine & ~is_first

    def choose_trump(self, env: VecEnv, mask=None):
        is_first, m1, m2 = self._split(env, mask)
        return torch.where(is_first, self.first.choose_trump(env, m1), self.second.choose_trump(env, m2))

    def act(self, env, obs, legal, mask=None):
        is_first, m1, m2 = self._split(env, mask)
        return torch.where(is_first, self.first.act(env, obs, legal, m1), self.second.act(env, obs, legal, m2))

    def call(self, env, obs, card, mask=None):
        is_first, m1, m2 = self._split(env, mask)
        return torch.where(is_first, agent_calls(self.first, env, obs, card, m1),
                           agent_calls(self.second, env, obs, card, m2))


class NNAgent:
    """A network alone. `call_bias`: added to its "no call" logit when it leads (higher: fewer calls)."""

    def __init__(self, actor, greedy: bool = True, name: str = "nn", call_bias: float = 0.0):
        self.actor = actor
        self.greedy = greedy
        self.name = name
        self.call_bias = call_bias

    @torch.no_grad()
    def choose_trump(self, env: VecEnv, mask=None):
        cand, _, _ = trump_candidates(env)
        logits = self.actor.trump_logits(cand)
        if self.greedy:
            return logits.argmax(1)
        return torch.multinomial(logits.softmax(-1), 1, generator=env.gen).squeeze(1)

    @torch.no_grad()
    def act(self, env, obs, legal, mask=None):
        logits = self.actor(obs, legal)
        if self.greedy:
            return logits.argmax(1)
        return torch.multinomial(logits.softmax(-1), 1, generator=env.gen).squeeze(1)

    @torch.no_grad()
    def call(self, env, obs, card, mask=None):
        if not self.actor.calls:
            return torch.zeros_like(card)
        h, mask = self.actor.hidden(obs), env.call_mask(card)
        if self.greedy:
            return self.actor.choose_call(h, card, mask, self.call_bias)
        logits = self.actor.call_logits(h, card, mask)
        logits[:, 0] += self.call_bias
        return torch.multinomial(logits.softmax(-1), 1, generator=env.gen).squeeze(1)
