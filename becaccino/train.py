"""Self-play PPO with an oracle critic for Becaccino.

* One actor network plays all four seats (only ever sees its own information set).
* A separate critic sees all four hands ("perfect-information training, imperfect-
  information execution").  It absorbs the luck of the deal, so advantages are low
  variance and credit assignment is fast.  The critic is never needed to play.
* Reward = hand points difference (floor(units/3), exactly what the scoreboard adds),
  delivered trick by trick, normalised by 11.
* The trump choice is one more action of the same policy: the chooser's hand is encoded
  under each of the 4 candidate trumps and a scalar head scores each candidate.

    python -m becaccino.train --run v1 --iters 2000
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .agents import HeuristicAgent, NNAgent, trump_candidates
from .arena import play_duplicate
from .device import pick_device
from .features import random_side_suits, swap_cards, swap_obs
from .nets import Actor, Critic, load_checkpoint, save_checkpoint
from .venv import CRITIC_EXTRA, N_CALLS, OBS_DIM, VecEnv


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="v1")
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--envs", type=int, default=8192)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=16384)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-final", type=float, default=3e-5)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--lam", type=float, default=0.8)
    p.add_argument("--ent", type=float, default=0.02)
    p.add_argument("--ent-final", type=float, default=0.003)
    p.add_argument("--aux", type=float, default=0.3, help="weight of the hidden-hand prediction loss")
    p.add_argument("--read", action="store_true", help="the actor also gets the read features (features.py)")
    p.add_argument("--calls", action="store_true",
                   help="the leader may add a call (busso, volo, striscio); the actor learns when to call")
    p.add_argument("--busso", type=float, default=0.0,
                   help="with --calls: cost in hand points, on the player's own decision, of not using busso as "
                        "people do (BussoHabit); a habit, not a rule (0 = off)")
    p.add_argument("--busso-practice", type=float, default=0.25,
                   help="with --busso: share of the hands where every expected busso is said for the leader")
    p.add_argument("--bluff", action="store_true",
                   help="with --calls: volo and striscio are allowed even when false (default: truthful)")
    p.add_argument("--swap-critic", action="store_true",
                   help="relabel the three side suits at random in the critic's minibatches (its targets do not change)")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--critic-width", type=int, default=0, help="0 = same as --width")
    p.add_argument("--critic-blocks", type=int, default=0, help="0 = same as --blocks")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-deals", type=int, default=4000)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--resume", default=None)
    p.add_argument("--init", default=None,
                   help="start from the weights of this checkpoint, with a fresh schedule and optimizer")
    p.add_argument("--cf", type=float, default=0.0,
                   help="look-ahead targets: expected number of decisions per hand at which every legal "
                        "card is played out to the end of the hand (0 = off)")
    p.add_argument("--cf-coef", type=float, default=1.0, help="weight of the look-ahead loss")
    p.add_argument("--eval-vs", default=None, help="checkpoint to play against at every evaluation")
    p.add_argument("--opponent", default=None,
                   help="checkpoint that holds one team in every hand, fixed and greedy; only the other "
                        "team learns (a best response to it, to measure how exploitable it is)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = library default)")
    p.add_argument("--duty", type=float, default=1.0,
                   help="fraction of the time spent computing; below 1 the trainer pauses after every "
                        "iteration so the machine stays usable for other work")
    return p.parse_args()


@torch.no_grad()
def lookahead_values(env: VecEnv, rows: torch.Tensor, legal: torch.Tensor, actor: Actor) -> torch.Tensor:
    """Result of every legal card for the envs in `rows`, on the deal as it really is.

    Each legal card is played and the hand is finished with the network's preferred card in
    every seat.  Returns [R, 40]: hand points won minus lost by the player to move, 0 for
    illegal cards.  The real deal is one draw from what the player could be facing, so over
    many hands these values average to the same quantity the decision-time search estimates
    from sampled deals, at a small fraction of the cost.
    """
    r_idx, cards = legal.nonzero(as_tuple=True)
    sim = env.select(rows[r_idx])
    sign = 1.0 - 2.0 * (sim.cur % 2).float()
    sim.step(cards)
    while not sim.done:
        o, _, lg = sim.observe()
        act = lg.float().argmax(1)
        free = (lg.sum(1) > 1).nonzero().flatten()
        if free.numel():
            act[free] = actor(o[free], lg[free]).argmax(1)
        sim.step(act)
    pts = sim.points().float()
    q = torch.zeros(rows.numel(), 40, device=env.device)
    q[r_idx, cards] = sign * (pts[:, 0] - pts[:, 1])
    return q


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


@torch.no_grad()
def collect(env: VecEnv, actor: Actor, critic: Critic, lam: float, cf: float = 0.0, busso: float = 0.0,
            practice: float = 0.0):
    n, dev = env.N, env.device
    env.reset()
    habit = BussoHabit(env, busso, practice) if busso > 0 else None
    lapse_b = torch.zeros(40, n, device=dev)  # cost of the busso lapses, on the decision itself

    # ---- trump choice
    cand_actor, cand_obs, cand_extra = trump_candidates(env)
    t_logits = actor.trump_logits(cand_actor)
    t_probs = t_logits.softmax(-1)
    t_action = torch.multinomial(t_probs, 1, generator=env.gen).squeeze(1)
    t_logp = t_logits.log_softmax(-1).gather(1, t_action[:, None]).squeeze(1)
    cand_v = critic(cand_obs.view(n * 4, -1), cand_extra.view(n * 4, -1)).view(n, 4)
    chooser_sign = 1.0 - 2.0 * (env.cur % 2).float()
    baseline0 = chooser_sign * (t_probs * cand_v).sum(-1)  # team-0 frame, action independent
    env.choose_trump(t_action)

    # ---- card play
    obs_b = torch.empty(40, n, OBS_DIM, device=dev)
    extra_b = torch.empty(40, n, CRITIC_EXTRA, device=dev)
    legal_b = torch.empty(40, n, 40, device=dev, dtype=torch.bool)
    act_b = torch.empty(40, n, device=dev, dtype=torch.long)
    call_b = torch.zeros(40, n, device=dev, dtype=torch.long)
    cmask_b = torch.zeros(40, n, N_CALLS, device=dev, dtype=torch.bool)
    cmask_b[..., 0] = True
    logp_b = torch.empty(40, n, device=dev)
    v0_b = torch.empty(41, n, device=dev)  # critic value in the team-0 frame
    sign_b = torch.empty(40, n, device=dev)
    rew_b = torch.empty(40, n, device=dev)
    v0_b[40] = 0.0
    cf_idx, cf_q, cf_p0 = [], [], []
    cf_pick = torch.rand(40, n, generator=env.gen, device=dev) < cf / 40.0 if cf > 0 else None
    for t in range(40):
        obs, extra, legal = env.observe()
        h = actor.hidden(obs)
        logits = actor.card_logits(h, legal)
        logp_all = logits.log_softmax(-1)
        action = torch.multinomial(logp_all.exp(), 1, generator=env.gen).squeeze(1)
        call_logp = torch.zeros(n, device=dev)
        if actor.calls and t % 4 == 0:
            cmask_b[t] = env.call_mask(action)
            if habit is not None:
                cmask_b[t] = habit.call_mask(action, cmask_b[t])
            c_logp_all = actor.call_logits(h, action, cmask_b[t]).log_softmax(-1)
            call_b[t] = torch.multinomial(c_logp_all.exp(), 1, generator=env.gen).squeeze(1)
            call_logp = c_logp_all.gather(1, call_b[t][:, None]).squeeze(1)
        if cf_pick is not None:
            rows = (cf_pick[t] & (legal.sum(1) > 1)).nonzero().flatten()
            if rows.numel():
                cf_idx.append(t * n + rows)
                cf_q.append(lookahead_values(env, rows, legal[rows], actor))
                cf_p0.append(logp_all[rows].exp())
        sign = 1.0 - 2.0 * (env.cur % 2).float()
        obs_b[t], extra_b[t], legal_b[t], act_b[t] = obs, extra, legal, action
        logp_b[t] = logp_all.gather(1, action[:, None]).squeeze(1) + call_logp
        v0_b[t] = sign * critic(obs, extra)
        sign_b[t] = sign
        if habit is not None:
            p_busso = c_logp_all[:, 1].exp() if t % 4 == 0 else None
            lapse_b[t] = habit.lapse(t, action, call_b[t], p_busso)
        rew_b[t] = env.step(action, call_b[t]).float() / 33.0
        if habit is not None:
            habit.after_step(t)
    pts = env.points().float()
    units = env.units.float()
    # make the total return exactly (points0 - points1) / 11
    rew_b[39] += (pts[:, 0] - pts[:, 1]) / 11.0 - (units[:, 0] - units[:, 1]) / 33.0

    # ---- GAE(lambda), gamma = 1, in the team-0 frame (zero-sum between the two teams)
    adv0 = torch.empty(40, n, device=dev)
    last = torch.zeros(n, device=dev)
    for t in reversed(range(40)):
        delta = rew_b[t] + v0_b[t + 1] - v0_b[t]
        last = delta + lam * last
        adv0[t] = last
    ret = sign_b * (adv0 + v0_b[:40])   # value target in the actor's frame
    adv = sign_b * adv0 - lapse_b
    t_adv = chooser_sign * ((v0_b[0] - baseline0) + lam * adv0[0])

    flat = lambda x: x.reshape(40 * n, *x.shape[2:])  # noqa: E731
    batch = {
        "obs": flat(obs_b), "extra": flat(extra_b), "legal": flat(legal_b), "action": flat(act_b),
        "call": flat(call_b), "cmask": flat(cmask_b),
        "logp": flat(logp_b), "adv": flat(adv), "ret": flat(ret), "value": flat(sign_b * v0_b[:40]),
        "t_obs": cand_actor, "t_action": t_action, "t_logp": t_logp, "t_adv": t_adv,
    }
    if cf_idx:
        batch["cf_idx"], batch["cf_q"], batch["cf_p0"] = torch.cat(cf_idx), torch.cat(cf_q), torch.cat(cf_p0)
    stats = {"points0": pts[:, 0].mean().item(), "chooser_points": (pts[:, 0] * (chooser_sign > 0) + pts[:, 1] * (chooser_sign < 0)).mean().item()}
    if actor.calls:  # share of leads with each call
        leads = call_b[0::4]
        for c, name in enumerate(("busso", "volo", "striscio"), start=1):
            stats[f"call_{name}"] = (leads == c).float().mean().item()
    if habit is not None:
        stats.update(habit.stats())
    return batch, stats


@torch.no_grad()
def collect_vs(env: VecEnv, actor: Actor, critic: Critic, lam: float, opponent: NNAgent):
    """Hands where one team is the learner and the other the fixed `opponent` (alternating by row).

    Only the learner's decisions enter the batch. Advantages run over the learner's own
    decisions, in its frame, with the points of the moves in between added to the next step."""
    n, dev = env.N, env.device
    env.reset()
    lteam = torch.arange(n, device=dev) % 2
    lsign = 1.0 - 2.0 * lteam.float()                  # team-0 points -> learner's points

    # ---- trump choice: the learner learns it only where it is the chooser
    cand_actor, cand_obs, cand_extra = trump_candidates(env)
    t_logits = actor.trump_logits(cand_actor)
    t_probs = t_logits.softmax(-1)
    t_sampled = torch.multinomial(t_probs, 1, generator=env.gen).squeeze(1)
    l_choose = (env.cur % 2) == lteam
    t_action = torch.where(l_choose, t_sampled, opponent.choose_trump(env))
    t_logp = t_logits.log_softmax(-1).gather(1, t_action[:, None]).squeeze(1)
    cand_v = critic(cand_obs.view(n * 4, -1), cand_extra.view(n * 4, -1)).view(n, 4)
    baseline = (t_probs * cand_v).sum(-1)              # chooser's frame
    env.choose_trump(t_action)

    obs_b = torch.empty(40, n, OBS_DIM, device=dev)
    extra_b = torch.empty(40, n, CRITIC_EXTRA, device=dev)
    legal_b = torch.empty(40, n, 40, device=dev, dtype=torch.bool)
    act_b = torch.empty(40, n, device=dev, dtype=torch.long)
    logp_b = torch.empty(40, n, device=dev)
    v_b = torch.zeros(40, n, device=dev)               # critic value in the learner's frame, learner steps only
    mine_b = torch.empty(40, n, device=dev, dtype=torch.bool)
    rew_b = torch.empty(40, n, device=dev)             # learner's reward
    for t in range(40):
        obs, extra, legal = env.observe()
        mine = (env.cur % 2) == lteam
        logits = actor(obs, legal)
        logp_all = logits.log_softmax(-1)
        sampled = torch.multinomial(logp_all.exp(), 1, generator=env.gen).squeeze(1)
        action = torch.where(mine, sampled, opponent.act(env, obs, legal))
        obs_b[t], extra_b[t], legal_b[t], act_b[t], mine_b[t] = obs, extra, legal, action, mine
        logp_b[t] = logp_all.gather(1, action[:, None]).squeeze(1)
        v_b[t] = torch.where(mine, critic(obs, extra), torch.zeros_like(v_b[t]))
        rew_b[t] = lsign * env.step(action).float() / 33.0
    pts = env.points().float()
    units = env.units.float()
    rew_b[39] += lsign * ((pts[:, 0] - pts[:, 1]) / 11.0 - (units[:, 0] - units[:, 1]) / 33.0)

    # ---- GAE(lambda), gamma = 1, over the learner's decisions only
    adv = torch.zeros(40, n, device=dev)
    last = torch.zeros(n, device=dev)
    next_v = torch.zeros(n, device=dev)
    acc = torch.zeros(n, device=dev)
    for t in reversed(range(40)):
        acc = acc + rew_b[t]
        m = mine_b[t]
        delta = acc + next_v - v_b[t]
        new_last = delta + lam * last
        adv[t] = torch.where(m, new_last, adv[t])
        last = torch.where(m, new_last, last)
        next_v = torch.where(m, v_b[t], next_v)
        acc = torch.where(m, torch.zeros_like(acc), acc)
    # the first card is the chooser's: for the learner as chooser it is its own first decision
    t_adv = (v_b[0] - baseline) + lam * adv[0]

    keep = mine_b.reshape(-1)
    flat = lambda x: x.reshape(40 * n, *x.shape[2:])[keep]  # noqa: E731
    ret = adv + v_b
    batch = {
        "obs": flat(obs_b), "extra": flat(extra_b), "legal": flat(legal_b), "action": flat(act_b),
        "call": flat(torch.zeros_like(act_b)), "cmask": flat(torch.zeros(40, n, N_CALLS, device=dev, dtype=torch.bool)) | (torch.arange(N_CALLS, device=dev) == 0),
        "logp": flat(logp_b), "adv": flat(adv), "ret": flat(ret), "value": flat(v_b),
        "t_obs": cand_actor[l_choose], "t_action": t_action[l_choose], "t_logp": t_logp[l_choose],
        "t_adv": t_adv[l_choose],
    }
    l_pts = torch.where(lteam == 0, pts[:, 0] - pts[:, 1], pts[:, 1] - pts[:, 0])
    stats = {"learner_margin": l_pts.mean().item()}
    return batch, stats


def ppo_update(batch, actor, critic, opt_a, opt_c, args, ent_coef):
    n_samples = batch["obs"].shape[0]
    dev = batch["obs"].device
    multi = (batch["legal"].sum(1) > 1) | (batch["cmask"].sum(1) > 1)
    multi_idx = multi.nonzero().squeeze(1)
    adv = batch["adv"]
    adv = (adv - adv[multi].mean()) / (adv[multi].std() + 1e-8)
    t_adv = batch["t_adv"]
    t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)
    logs = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "kl": 0.0, "clipfrac": 0.0, "belief_nll": 0.0}
    n_cf = batch["cf_idx"].numel() if "cf_idx" in batch else 0
    if n_cf:
        logs["cf_gain"] = 0.0
    steps = 0
    for _ in range(args.epochs):
        # forced moves (a single legal card) carry no policy gradient: the actor skips them
        perm_a = multi_idx[torch.randperm(multi_idx.numel(), device=dev)]
        perm_c = torch.randperm(n_samples, device=dev)
        n_trump = batch["t_obs"].shape[0]
        t_perm = torch.randperm(n_trump, device=dev)
        n_mb = math.ceil(n_samples / args.minibatch)
        t_chunk = math.ceil(n_trump / n_mb)
        a_chunk = math.ceil(perm_a.numel() / n_mb)
        cf_perm = torch.randperm(n_cf, device=dev)
        cf_chunk = math.ceil(n_cf / n_mb)
        for i in range(n_mb):
            idx = perm_a[i * a_chunk:(i + 1) * a_chunk]
            n_pg = idx.numel()
            cf_sel = cf_perm[i * cf_chunk:(i + 1) * cf_chunk]
            if cf_sel.numel():  # the look-ahead positions go through the network in the same pass
                idx = torch.cat([idx, batch["cf_idx"][cf_sel]])
            logits, belief, h = actor.policy_and_belief(batch["obs"][idx], batch["legal"][idx], with_hidden=True)
            cf_loss = logits.sum() * 0.0
            if cf_sel.numel():
                # every legal card has a measured result, so the expected result of the policy
                # is differentiated directly: no sampled action, no critic
                cf_p = logits[n_pg:].softmax(-1)
                cf_q = batch["cf_q"][cf_sel]
                cf_now = (cf_p * cf_q).sum(-1)
                cf_loss = -cf_now.mean()
                # points per decision gained on these deals since the hands were played
                logs["cf_gain"] += (cf_now.detach() - (batch["cf_p0"][cf_sel] * cf_q).sum(-1)).mean().item()
                idx, logits, belief, h = idx[:n_pg], logits[:n_pg], belief[:n_pg], h[:n_pg]
            logp_all = logits.log_softmax(-1)
            # auxiliary task: predict which other player holds each card that is still hidden
            holder = batch["extra"][idx].view(-1, 40, 3)
            hidden = holder.sum(-1)
            aux = -(belief.log_softmax(-1) * holder).sum(-1).sum(-1) / hidden.sum(-1).clamp(min=1)
            aux_loss = aux.mean()
            logp = logp_all.gather(1, batch["action"][idx][:, None]).squeeze(1)
            entropy = -(logp_all.exp() * logp_all.clamp(min=-30)).sum(-1).mean()
            if actor.calls:  # the call is part of the same action: joint probability card x call
                c_logp_all = actor.call_logits(h, batch["action"][idx], batch["cmask"][idx]).log_softmax(-1)
                logp = logp + c_logp_all.gather(1, batch["call"][idx][:, None]).squeeze(1)
                entropy = entropy - (c_logp_all.exp() * c_logp_all.clamp(min=-30)).sum(-1).mean()
            ratio = (logp - batch["logp"][idx]).exp()
            a = adv[idx]
            pi_loss = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()

            # trump head (one decision per hand)
            tidx = t_perm[i * t_chunk:(i + 1) * t_chunk]
            t_logp_all = actor.trump_logits(batch["t_obs"][tidx]).log_softmax(-1)
            t_logp = t_logp_all.gather(1, batch["t_action"][tidx][:, None]).squeeze(1)
            t_ratio = (t_logp - batch["t_logp"][tidx]).exp()
            ta = t_adv[tidx]
            t_loss = -torch.min(t_ratio * ta, t_ratio.clamp(1 - args.clip, 1 + args.clip) * ta).mean()
            t_entropy = -(t_logp_all.exp() * t_logp_all).sum(-1).mean()

            loss = (pi_loss - ent_coef * entropy + 0.1 * (t_loss - ent_coef * t_entropy)
                    + args.aux * aux_loss + args.cf_coef * cf_loss)
            opt_a.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt_a.step()

            cidx = perm_c[i * args.minibatch:(i + 1) * args.minibatch]
            c_obs, c_extra = batch["obs"][cidx], batch["extra"][cidx]
            if args.swap_critic:  # an equivalent position: same value, more varied inputs
                src, inv, _ = random_side_suits(c_obs.shape[0], dev)
                c_obs = swap_obs(c_obs, src, inv)
                c_extra = swap_cards(c_extra.view(-1, 40, 3), src).reshape(c_extra.shape)
            value = critic(c_obs, c_extra)
            v_loss = F.mse_loss(value, batch["ret"][cidx])
            opt_c.zero_grad(set_to_none=True)
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt_c.step()

            with torch.no_grad():
                logs["pi_loss"] += pi_loss.item()
                logs["v_loss"] += v_loss.item()
                logs["entropy"] += entropy.item()
                logs["belief_nll"] += aux_loss.item()
                logs["kl"] += (batch["logp"][idx] - logp).mean().item()
                logs["clipfrac"] += ((ratio - 1).abs() > args.clip).float().mean().item()
            steps += 1
    logs = {k: v / steps for k, v in logs.items()}
    ret, val = batch["ret"], batch["value"]
    logs["explained_var"] = (1 - (ret - val).var() / ret.var()).item()
    return logs


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    dev = pick_device(args.device)
    run_dir = Path(__file__).resolve().parents[1] / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    payload = torch.load(args.resume or args.init, map_location=dev, weights_only=False) if (args.resume or args.init) else None
    # a resumed run keeps the shape and inputs of its checkpoint
    if args.resume:
        actor, critic = Actor(**payload["actor_cfg"]), Critic(**payload["critic_cfg"])
    else:
        actor = Actor(args.width, args.blocks, read=args.read, calls=args.calls)
        critic = Critic(args.critic_width or args.width, args.critic_blocks or args.blocks, calls=args.calls)
    actor, critic = actor.to(dev), critic.to(dev)
    start_iter = 0
    if payload is not None:
        actor.load_state_dict(payload["actor"], strict=False)
        critic.load_state_dict(payload["critic"])
    if args.resume:
        start_iter = payload["meta"].get("iter", 0)
    opt_a = torch.optim.Adam(actor.parameters(), lr=args.lr, eps=1e-5)
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr, eps=1e-5)
    if args.resume and "optim" in payload:
        opt_a.load_state_dict(payload["optim"]["actor"])
        opt_c.load_state_dict(payload["optim"]["critic"])
    elif args.resume:
        print("warning: checkpoint has no optimizer state, the optimizers start fresh", flush=True)
    env = VecEnv(args.envs, device=dev, seed=args.seed, truthful=not args.bluff)
    heuristic = HeuristicAgent()
    rival = NNAgent(load_checkpoint(args.eval_vs, dev), greedy=True) if args.eval_vs else None
    opponent = NNAgent(load_checkpoint(args.opponent, dev), greedy=True) if args.opponent else None
    log_path = run_dir / "log.jsonl"
    t0 = time.time()
    print(f"run={args.run} device={dev} envs={args.envs} actor_params="
          f"{sum(p.numel() for p in actor.parameters()):,}", flush=True)

    for it in range(start_iter, args.iters):
        t_iter = time.time()
        frac = it / max(1, args.iters - 1)
        lr = args.lr_final + 0.5 * (args.lr - args.lr_final) * (1 + math.cos(math.pi * frac))
        ent_coef = args.ent + (args.ent_final - args.ent) * frac
        for opt in (opt_a, opt_c):
            for group in opt.param_groups:
                group["lr"] = lr

        actor.eval(); critic.eval()
        if opponent is not None:
            batch, stats = collect_vs(env, actor, critic, args.lam, opponent)
        else:
            batch, stats = collect(env, actor, critic, args.lam, args.cf, args.busso if args.calls else 0.0,
                                   args.busso_practice)
        actor.train(); critic.train()
        logs = ppo_update(batch, actor, critic, opt_a, opt_c, args, ent_coef)
        del batch

        row = {"iter": it + 1, "hands": (it + 1 - start_iter) * args.envs, "time": time.time() - t0,
               "lr": lr, "ent_coef": ent_coef, **logs, **stats}
        if (it + 1) % args.eval_every == 0 or it == start_iter:
            actor.eval()
            res = play_duplicate(NNAgent(actor, greedy=True), heuristic, args.eval_deals, device=dev, seed=12345)
            row["vs_heuristic"] = res["margin"]
            row["vs_heuristic_se"] = res["se"]
            line = (f"it {it + 1:5d} | {row['time'] / 60:6.1f} min | {(it + 1) * args.envs / 1e6:6.2f}M hands | "
                    f"ent {logs['entropy']:.3f} | belief {logs['belief_nll']:.3f} | EV {logs['explained_var']:.3f} | kl {logs['kl']:.4f} | "
                    f"vs heuristic {res['margin']:+.2f} ± {1.96 * res['se']:.2f}")
            if rival is not None:
                res = play_duplicate(NNAgent(actor, greedy=True), rival, args.eval_deals, device=dev, seed=12345)
                row["vs_rival"] = res["margin"]
                row["vs_rival_se"] = res["se"]
                line += f" | vs {Path(args.eval_vs).parent.name}/{Path(args.eval_vs).stem} {res['margin']:+.2f} ± {1.96 * res['se']:.2f}"
            if "busso_answer" in stats:
                line += f" | busso said {stats['busso_said']:.0%}, true {stats['busso_true']:.0%}, answered {stats['busso_answer']:.0%}, led back {stats['busso_lead_back']:.0%}"
            print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        if (it + 1) % args.save_every == 0 or it + 1 == args.iters:
            optim = {"actor": opt_a.state_dict(), "critic": opt_c.state_dict()}
            save_checkpoint(run_dir / f"ckpt_{it + 1:05d}.pt", actor, critic, optim, iter=it + 1)
            save_checkpoint(run_dir / "latest.pt", actor, critic, optim, iter=it + 1)
        # The batch size changes every iteration, so the allocator's cache fragments and grows
        # over a long run; hand the cached blocks back (results do not change).
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        elif dev.type == "mps":
            torch.mps.empty_cache()
        if args.duty < 1.0:
            time.sleep((time.time() - t_iter) * (1.0 - args.duty) / max(args.duty, 0.05))


if __name__ == "__main__":
    main()
