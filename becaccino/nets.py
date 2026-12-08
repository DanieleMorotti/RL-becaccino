"""Actor (acts on its own information set only) and oracle critic (sees all four hands)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .features import READ_DIM, read_features
from .venv import ACTOR_DIM, CRITIC_EXTRA

NEG = -1e9


class ResBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.act = nn.GELU()

    def forward(self, x):
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class Trunk(nn.Module):
    def __init__(self, in_dim: int, width: int, blocks: int):
        super().__init__()
        self.inp = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList([ResBlock(width) for _ in range(blocks)])
        self.norm = nn.LayerNorm(width)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.act(self.inp(x))
        for block in self.blocks:
            x = block(x)
        return self.act(self.norm(x))


class Actor(nn.Module):
    """`read`: the read features (features.py) are worked out from the observation and appended to it,
    inside the network, so every caller passes the plain observation."""

    def __init__(self, width: int = 512, blocks: int = 3, read: bool = False):
        super().__init__()
        self.cfg = {"width": width, "blocks": blocks}
        if read:
            self.cfg["read"] = True  # older checkpoints have no key: plain observation
        self.read = read
        self.trunk = Trunk(ACTOR_DIM + (READ_DIM if read else 0), width, blocks)
        self.card_head = nn.Linear(width, 40)
        self.trump_head = nn.Linear(width, 1)
        self.belief_head = nn.Linear(width, CRITIC_EXTRA)  # auxiliary: who holds each unseen card
        nn.init.normal_(self.card_head.weight, std=0.01)
        nn.init.normal_(self.trump_head.weight, std=0.01)

    def inputs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.cat([obs, read_features(obs)], dim=-1) if self.read else obs

    def forward(self, obs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """Masked card logits [B, 40]."""
        return self.card_head(self.trunk(self.inputs(obs))).float().masked_fill(~legal, NEG)

    def policy_and_belief(self, obs: torch.Tensor, legal: torch.Tensor):
        """Masked card logits [B, 40] and belief logits [B, 40, 3] over (next, partner, previous)."""
        h = self.trunk(self.inputs(obs))
        logits = self.card_head(h).float().masked_fill(~legal, NEG)
        return logits, self.belief_head(h).float().view(-1, 40, 3)

    def trump_logits(self, cand_obs: torch.Tensor) -> torch.Tensor:
        """cand_obs [B, 4, D]: the chooser's observation under each candidate trump -> [B, 4]."""
        b = cand_obs.shape[0]
        return self.trump_head(self.trunk(self.inputs(cand_obs.reshape(b * 4, -1)))).view(b, 4)


class Critic(nn.Module):
    """V(full state) for the acting player's team, in normalised points (return / 11)."""

    def __init__(self, width: int = 512, blocks: int = 3):
        super().__init__()
        self.cfg = {"width": width, "blocks": blocks}
        self.trunk = Trunk(ACTOR_DIM + CRITIC_EXTRA, width, blocks)
        self.head = nn.Linear(width, 1)

    def forward(self, obs: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(torch.cat([obs, extra], dim=-1))).squeeze(-1)


def save_checkpoint(path, actor: Actor, critic: Critic | None = None, optim: dict | None = None, **meta):
    """`optim` holds the optimizers' state dicts, so that a resumed run continues exactly."""
    payload = {"actor": actor.state_dict(), "actor_cfg": actor.cfg, "meta": meta}
    if optim is not None:
        payload["optim"] = optim
    if critic is not None:
        payload["critic"] = critic.state_dict()
        payload["critic_cfg"] = critic.cfg
    torch.save(payload, path)


def load_checkpoint(path, device="cpu", with_critic: bool = False):
    payload = torch.load(path, map_location=device, weights_only=False)
    actor = Actor(**payload["actor_cfg"]).to(device)
    actor.load_state_dict(payload["actor"], strict=False)
    actor.eval()
    if not with_critic:
        return actor
    critic = Critic(**payload["critic_cfg"]).to(device)
    critic.load_state_dict(payload["critic"])
    critic.eval()
    return actor, critic
