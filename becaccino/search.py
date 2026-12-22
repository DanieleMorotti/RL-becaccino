"""Decision-time search on top of the trained policy network.

For the player to move we
  1. sample K complete deals ("worlds") consistent with everything public: the cards
     already played, the player's own hand, every known void and the calls made (with
     truthful calls, a volo leaves its caller void in the suit and a striscio needs a low
     card of the suit left in the caller's hand).  The proposal uses the
     network's own hidden-hand prediction head, so samples land where the posterior is;
  2. re-weight each world by how likely the *observed* play of the other three players is
     under the policy network (exact Bayes: "would they really have played like this with
     those cards?"), including the trump choice and the calls;
  3. for every legal card, play it in every world and finish the hand with the policy
     network playing all four seats, calls included (each seat still only using its own
     information);
  4. compare every card with the network's own choice on the same worlds (paired), and
     deviate only when the belief-weighted gain is statistically clear.

This is a one-step policy improvement over the raw network.  Unlike classic determinised
search (PIMC / double-dummy) the continuation is the real imperfect-information policy,
so nobody is assumed to see hidden cards later.
"""
from __future__ import annotations

import torch

from .agents import trump_candidates
from .venv import VecEnv


def sample_worlds(env: VecEnv, idx: torch.Tensor, k: int, marginals: torch.Tensor | None = None,
                  gamma: float = 1.0):
    """K hidden-hand assignments per selected env, from the point of view of env.cur.

    Sequential importance sampling: unknown cards are dealt most-constrained first, each to
    a seat not known to be void, with probability proportional to
    free_slots**gamma * marginal (marginal = belief-head probability, or 1 if not given).
    Returns owner [G*K, 40], logq [G*K] (proposal log-prob, to correct towards the uniform
    prior) and ok [G*K] (False where the proposal ran into a dead end).
    """
    dev, gen = env.device, env.gen
    g = idx.numel()
    b = g * k
    owner_true = env.owner[idx]
    played = env.played_step[idx] >= 0
    cur = env.cur[idx]
    unknown = ~played & (owner_true != cur[:, None])
    seats = torch.arange(4, device=dev)
    played_by = (owner_true[:, :, None] == seats) & played[:, :, None]
    cap = 10 - played_by.sum(1)                                         # [G, 4]
    cap = cap.masked_fill(seats[None, :] == cur[:, None], 0)
    void = env.void[idx].clone()                                        # [G, seat, suit]
    if env.truthful:  # a truthful volo leaves its caller void in the suit led
        gi, ci = (env.call_card[idx] == 2).nonzero(as_tuple=True)
        void[gi, owner_true[gi, ci], ci // 10] = True
    void_card = void[:, :, env.CARD_SUIT].transpose(1, 2)               # [G, 40, 4]
    allowed = unknown[:, :, None] & ~void_card & (seats[None, None, :] != cur[:, None, None])
    pref = allowed.float()
    if marginals is not None:  # [G, 40, 3] over relative seats 1..3 -> absolute seats
        rel = (seats[None, :] - cur[:, None]) % 4                        # [G, 4]
        m = torch.cat([torch.zeros(g, 40, 1, device=dev), marginals], dim=-1)
        m = m.gather(2, rel[:, None, :].expand(g, 40, 4))
        pref = pref * (m + 1e-3)

    rep = lambda x: x.repeat_interleave(k, dim=0)  # noqa: E731
    unknown, allowed, pref = rep(unknown), rep(allowed), rep(pref)
    cap = rep(cap).float()
    owner = rep(owner_true).clone()
    prio = allowed.sum(-1).float() + torch.rand(b, 40, generator=gen, device=dev)
    order = prio.masked_fill(~unknown, 100.0).argsort(dim=1)
    arb = torch.arange(b, device=dev)
    logq = torch.zeros(b, device=dev)
    ok = torch.ones(b, device=dev, dtype=torch.bool)
    for j in range(int(unknown.sum(1).max().item())):
        c = order[:, j]
        is_unk = unknown[arb, c]
        p = cap.pow(gamma) * pref[arb, c] * (cap > 0)
        tot = p.sum(1)
        good = is_unk & (tot > 0)
        ok &= ~(is_unk & (tot <= 0))
        p = torch.where(good[:, None], p, torch.ones_like(p))
        seat = torch.multinomial(p, 1, generator=gen).squeeze(1)
        logq = logq + torch.where(good, (p[arb, seat] / p.sum(1)).log(), torch.zeros_like(logq))
        owner[arb, c] = torch.where(good, seat, owner[arb, c])
        cap[arb, seat] -= good.float()
    # every valid world has the same prior probability, so  weight ∝ likelihood / q.
    return owner, logq, ok


class SearchAgent:
    def __init__(self, actor, critic=None, worlds: int = 128, beta: float = 1.0, margin: float = 0.0,
                 z: float = 2.0, proposal: str = "belief", gamma: float = 1.0, pool: int | None = None,
                 max_batch: int = 32768, trust: bool = False, name: str = "search",
                 critic_trump: bool = False, call_bias: float = 0.0):
        self.actor, self.critic = actor, critic
        # call_bias: added to the "none" logit of the network's calls (higher = fewer calls)
        self.call_bias = call_bias
        self.calls = actor.calls
        # critic_trump: choose the trump with the critic over random deals instead of the network's
        # trump head (measured slightly worse with E4: -0.015 +- 0.008 over 32,000 deals)
        self.critic_trump = critic_trump
        # trust: take the deals as drawn from the hidden-hand head, without correcting the proposal back
        # to a uniform prior (with beta 0 this is the head's own inference and nothing else)
        self.trust = trust
        self.k, self.beta, self.margin, self.z = worlds, beta, margin, z
        self.pool = pool or worlds  # worlds that get weighted; `worlds` of them are resampled and played out
        self.proposal, self.gamma = proposal, gamma
        self.max_batch = max_batch
        self.name = name
        self.debug = False  # check that every replay lands on the real public state
        self.cheat = False  # diagnostic: every sampled deal is the true one
        self.stats = {"decisions": 0, "changed": 0, "ess": 0.0, "dead": 0.0}

    # ----------------------------------------------------------------- trump
    @torch.no_grad()
    def choose_trump(self, env: VecEnv, mask=None):
        """Network choice; with `critic_trump`, the trump with the best average critic value
        over random deals of the 30 unseen cards (nothing has been observed yet)."""
        cand, _, _ = trump_candidates(env)
        out = self.actor.trump_logits(cand).argmax(1)
        if self.critic is None or not self.critic_trump:
            return out
        idx_all = (torch.arange(env.N, device=env.device) if mask is None else mask.nonzero().flatten())
        for idx in idx_all.split(max(1, self.max_batch // (4 * self.k))):
            g, k = idx.numel(), self.k
            if g == 0:
                continue
            me = env.cur[idx].repeat_interleave(k)
            mine = (env.owner[idx] == env.cur[idx][:, None]).repeat_interleave(k, dim=0)
            scores = torch.rand(g * k, 40, generator=env.gen, device=env.device).masked_fill(mine, 2.0)
            rank = scores.argsort(1).argsort(1)                       # 0..29 for the hidden cards
            owner = torch.where(mine, me[:, None], (me[:, None] + 1 + rank // 10) % 4)
            sim = VecEnv(g * k, device=env.device)
            sim.reset(owner=owner, chooser=me)
            _, obs, extra = trump_candidates(sim)
            v = self.critic(obs.view(g * k * 4, -1), extra.view(g * k * 4, -1)).view(g, k, 4).mean(1)
            out[idx] = v.argmax(1)
        return out

    # ----------------------------------------------------------------- calls
    def _net_call(self, env: VecEnv, card, obs=None, h=None):
        """The network's call with `card` (greedy, with `call_bias`); None when not leading."""
        if env.t % 4 != 0:
            return None
        if not self.calls:
            return torch.zeros_like(card)
        h = self.actor.hidden(obs) if h is None else h
        return self.actor.choose_call(h, card, env.call_mask(card), self.call_bias)

    @torch.no_grad()
    def call(self, env: VecEnv, obs, card, mask=None):
        out = self._net_call(env, card, obs)
        return torch.zeros_like(card) if out is None else out

    # ------------------------------------------------------------- card play
    @torch.no_grad()
    def act(self, env: VecEnv, obs, legal, mask=None):
        logits, belief = self.actor.policy_and_belief(obs, legal)
        action = logits.argmax(1)
        # per-card estimates of the last call, for learning from the search: average gain over the
        # network's card (hand points) and its standard error; NaN where not searched or not legal
        self.last_gain = torch.full((env.N, 40), float("nan"), device=env.device)
        self.last_se = torch.full((env.N, 40), float("nan"), device=env.device)
        need = legal.sum(1) > 1
        if mask is not None:
            need &= mask
        for idx in need.nonzero().flatten().split(max(1, self.max_batch // max(self.pool, 8 * self.k))):
            if idx.numel():
                marg = belief[idx].softmax(-1) if self.proposal == "belief" else None
                action[idx] = self._search(env, idx, legal[idx], action[idx], marg)
        return action

    def belief(self, env: VecEnv, idx, marginals=None):
        """Weighted worlds for the envs in idx.
        Returns (sim at the current state [G*K rows], w [G,K], dead [G], ess [G])."""
        dev, k, g = env.device, self.pool, idx.numel()
        owner, logq, ok = sample_worlds(env, idx, k, marginals, self.gamma)
        if self.cheat:  # diagnostic only: every "sample" is the true deal
            owner = env.owner[idx].repeat_interleave(k, dim=0)
            logq, ok = torch.zeros_like(logq), torch.ones_like(ok)
        me = env.cur[idx].repeat_interleave(k)

        steps = env.played_step[idx]
        hist = torch.zeros(g, 41, device=dev, dtype=torch.long)
        hist.scatter_(1, torch.where(steps >= 0, steps, torch.full_like(steps, 40)),
                      torch.arange(40, device=dev).expand(g, 40))

        sim = VecEnv(g * k, device=dev, truthful=env.truthful)
        sim.gen = env.gen
        sim.reset(owner=owner, chooser=env.chooser[idx].repeat_interleave(k))
        sim.trump_real = env.trump_real[idx].repeat_interleave(k)
        calls = env.call_card[idx]                                          # [G, 40]

        # likelihood of what the others did, given each sampled world
        cand, _, _ = trump_candidates(sim)
        loglik = self.actor.trump_logits(cand).log_softmax(-1)[:, 0]
        loglik = torch.where(sim.chooser != me, loglik, torch.zeros_like(loglik))
        for tau in range(env.t):
            a_g = hist[:, tau]
            a = a_g.repeat_interleave(k)
            o, _, lg = sim.observe()
            rows = ((sim.cur != me) & (lg.sum(1) > 1)).nonzero().flatten()  # forced moves carry no information
            if rows.numel():
                lp = self.actor(o[rows], lg[rows]).log_softmax(-1).gather(1, a[rows][:, None]).squeeze(1)
                loglik[rows] += lp
            c = None
            if tau % 4 == 0:
                c = calls.gather(1, a_g[:, None]).squeeze(1).repeat_interleave(k)
                cm = sim.call_mask(a)
                # a world where the call made would have been against the rules (truthful volo or
                # striscio with the sampled hand) is impossible
                ok &= cm.gather(1, c[:, None]).squeeze(1)
                rows = ((sim.cur != me) & ok).nonzero().flatten()
                if self.calls and rows.numel():  # the call is evidence too, like the card
                    lp = self.actor.call_logits(self.actor.hidden(o[rows]), a[rows], cm[rows])
                    loglik[rows] += lp.log_softmax(-1).gather(1, c[rows][:, None]).squeeze(1)
            sim.step(a, c)

        if self.debug:  # the replay must land on exactly the real public state
            rep = lambda x: x[idx].repeat_interleave(k, dim=0)  # noqa: E731
            assert sim.t == env.t and (sim.cur == rep(env.cur)).all() and (sim.units == rep(env.units)).all()
            assert (sim.lead_suit == rep(env.lead_suit)).all() and (sim.best_card == rep(env.best_card)).all()
            assert (sim.void == rep(env.void)).all() and (sim.played_step == rep(env.played_step)).all()
            assert (sim.call_card == rep(env.call_card)).all() and (sim.cur_call == rep(env.cur_call)).all()
            assert torch.isfinite(loglik[ok]).all()

        logw = (self.beta * loglik - (0.0 if self.trust else logq)).masked_fill(~ok, float("-inf")).view(g, k)
        dead = ~ok.view(g, k).any(1)
        logw = torch.where(dead[:, None], torch.zeros_like(logw), logw)
        self.stats["dead"] += (~ok).float().view(g, k).mean(1).sum().item()
        w = logw.softmax(1)
        ess = 1.0 / (w ** 2).sum(1)
        if self.pool > self.k:  # systematic resampling: keep K worlds, now equally weighted
            u = (torch.rand(g, 1, generator=env.gen, device=dev) + torch.arange(self.k, device=dev)[None, :]) / self.k
            pick = torch.searchsorted(w.cumsum(1), u).clamp(max=k - 1)
            sim = sim.select((pick + torch.arange(g, device=dev)[:, None] * k).flatten())
            w = torch.full((g, self.k), 1.0 / self.k, device=dev)
        return sim, w, dead, ess.clamp(max=float(self.k))

    def _search(self, env: VecEnv, idx, legal, prior_action, marginals=None):
        dev, k, g = env.device, self.k, idx.numel()
        sim, w, dead, ess = self.belief(env, idx, marginals)
        me = env.cur[idx].repeat_interleave(k)

        # value (hand points margin for my team) of each legal card in every world
        my_sign = 1.0 - 2.0 * (me % 2).float()
        n_legal = legal.sum(1)
        cards = legal.float().argsort(dim=1, descending=True, stable=True)
        n_cand = int(n_legal.max().item())
        values = torch.zeros(g, n_cand, k, device=dev)
        o_root = sim.observe()[0] if (self.calls and sim.t % 4 == 0) else None
        for j in range(n_cand):
            sim2 = sim.clone()
            c0 = cards[:, j].repeat_interleave(k)
            sim2.step(c0, self._net_call(sim, c0, o_root))
            while not sim2.done:
                o2, _, l2 = sim2.observe()
                act = l2.float().argmax(1)
                rows = (l2.sum(1) > 1).nonzero().flatten()
                if self.calls and sim2.t % 4 == 0:  # leading: the network also makes its call
                    h = self.actor.hidden(o2)
                    if rows.numel():
                        act[rows] = self.actor.card_logits(h[rows], l2[rows]).argmax(1)
                    sim2.step(act, self._net_call(sim2, act, h=h))
                    continue
                if rows.numel():
                    act[rows] = self.actor(o2[rows], l2[rows]).argmax(1)
                sim2.step(act)
            pts = sim2.points().float()
            values[:, j] = (my_sign * (pts[:, 0] - pts[:, 1])).view(g, k)

        # paired comparison against the network's own move
        j0 = (cards[:, :n_cand] == prior_action[:, None]).float().argmax(1)
        diff = values - values.gather(1, j0[:, None, None].expand(g, 1, k))
        mean = (w[:, None, :] * diff).sum(-1)                                   # [G, J]
        var = (w[:, None, :] * (diff - mean[..., None]) ** 2).sum(-1)
        se = (var / ess[:, None].clamp(min=1.0)).sqrt()
        score = (mean - self.z * se).masked_fill(
            torch.arange(n_cand, device=dev)[None, :] >= n_legal[:, None], float("-inf"))
        ok = (torch.arange(n_cand, device=dev)[None, :] < n_legal[:, None]) & ~dead[:, None]
        rows = idx[:, None].expand(g, n_cand)[ok]
        cols = cards[:, :n_cand][ok]
        self.last_gain[rows, cols] = mean[ok]
        self.last_se[rows, cols] = se[ok]
        best_j = score.argmax(1)
        best_score = score.gather(1, best_j[:, None]).squeeze(1)
        best = cards.gather(1, best_j[:, None]).squeeze(1)
        choice = torch.where((best_score > self.margin) & ~dead, best, prior_action)

        self.stats["decisions"] += g
        self.stats["changed"] += (choice != prior_action).sum().item()
        self.stats["ess"] += ess.sum().item()
        return choice

    def summary(self) -> str:
        d = max(1, self.stats["decisions"])
        return (f"search: {d} decisions, changed the network's move in {100 * self.stats['changed'] / d:.1f}%, "
                f"mean ESS {self.stats['ess'] / d:.1f}/{self.k}, dead-end samples {100 * self.stats['dead'] / d:.1f}%")
