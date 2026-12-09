"""Head-to-head evaluation on duplicate deals.

Every deal is played twice with the same cards and the same trump chooser: once with
agent X on team 0 and once with X on team 1.  Averaging the two results removes most
of the luck of the deal, so a few thousand deals already give tight confidence intervals.
"""
from __future__ import annotations

import math

import torch

from .agents import agent_calls
from .venv import VecEnv


@torch.no_grad()
def play_duplicate(agent_x, agent_y, n_deals: int, device="cpu", seed: int | None = None):
    """Returns dict with X's mean hand points (out of 11), the point margin and its std error."""
    env = VecEnv(2 * n_deals, device=device, seed=seed)
    owner = env.owner[:n_deals].repeat(2, 1)
    chooser = env.chooser[:n_deals].repeat(2)
    env.reset(owner=owner, chooser=chooser)
    x_team = torch.cat([torch.zeros(n_deals), torch.ones(n_deals)]).long().to(env.device)

    for agent in (agent_x, agent_y):
        if hasattr(agent, "reset"):
            agent.reset()
    x_turn = (env.cur % 2) == x_team
    env.choose_trump(torch.where(x_turn, agent_x.choose_trump(env, x_turn), agent_y.choose_trump(env, ~x_turn)))
    for _ in range(40):
        obs, _, legal = env.observe()
        x_turn = (env.cur % 2) == x_team
        ax = agent_x.act(env, obs, legal, x_turn)
        ay = agent_y.act(env, obs, legal, ~x_turn)
        card = torch.where(x_turn, ax, ay)
        call = torch.where(x_turn, agent_calls(agent_x, env, obs, card, x_turn),
                           agent_calls(agent_y, env, obs, card, ~x_turn))
        env.step(card, call)

    pts = env.points().float()
    x_pts = pts.gather(1, x_team[:, None]).squeeze(1)
    pair = (x_pts[:n_deals] + x_pts[n_deals:]) / 2  # X's points averaged over both seatings
    margin = 2 * pair - 11
    se = margin.std().item() / math.sqrt(n_deals)
    return {
        "x_points": pair.mean().item(),
        "margin": margin.mean().item(),
        "se": se,
        "deals": n_deals,
        "hand_points": x_pts.cpu(),  # X's points in every single hand played (2 per deal)
    }


def match_win_rate(hand_points: torch.Tensor, target: int = 31, matches: int = 20000, seed: int = 0) -> float:
    """Probability that X wins a match to `target`, bootstrapping hands from the observed results
    (a hand gives X p points and the opponents 11 - p; draws count one half)."""
    gen = torch.Generator().manual_seed(seed)
    hp = hand_points.long()
    x = torch.zeros(matches, dtype=torch.long)
    y = torch.zeros(matches, dtype=torch.long)
    live = torch.ones(matches, dtype=torch.bool)
    while live.any():
        p = hp[torch.randint(0, hp.numel(), (matches,), generator=gen)]
        x += p * live
        y += (11 - p) * live
        live &= (x < target) & (y < target)
    return ((x > y).float().mean() + 0.5 * (x == y).float().mean()).item()


def fmt(result) -> str:
    return (f"{result['x_points']:.2f} pts/hand (margin {result['margin']:+.2f} "
            f"± {1.96 * result['se']:.2f}, {result['deals']} duplicate deals)")
