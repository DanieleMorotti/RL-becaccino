"""Self-play hands for training: plays a batch of hands and returns every decision with its advantage.

`collect` is pure self-play, `collect_vs` plays against a fixed opponent, `lookahead_values` works out the
result of every legal card on the real deal."""
from __future__ import annotations

import torch

from .agents import NNAgent, trump_candidates
from .busso import BussoHabit
from .nets import Actor, Critic
from .venv import CRITIC_EXTRA, N_CALLS, OBS_DIM, VecEnv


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
    chooser_pts = torch.where(chooser_sign > 0, pts[:, 0], pts[:, 1])
    stats = {"points0": pts[:, 0].mean().item(), "chooser_points": chooser_pts.mean().item()}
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
    cmask = torch.zeros(40, n, N_CALLS, device=dev, dtype=torch.bool)  # no calls against an opponent
    cmask[..., 0] = True
    batch = {
        "obs": flat(obs_b), "extra": flat(extra_b), "legal": flat(legal_b), "action": flat(act_b),
        "call": flat(torch.zeros_like(act_b)), "cmask": flat(cmask),
        "logp": flat(logp_b), "adv": flat(adv), "ret": flat(ret), "value": flat(v_b),
        "t_obs": cand_actor[l_choose], "t_action": t_action[l_choose], "t_logp": t_logp[l_choose],
        "t_adv": t_adv[l_choose],
    }
    l_pts = torch.where(lteam == 0, pts[:, 0] - pts[:, 1], pts[:, 1] - pts[:, 0])
    stats = {"learner_margin": l_pts.mean().item()}
    return batch, stats
