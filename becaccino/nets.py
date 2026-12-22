"""Actor (acts on its own information set only) and oracle critic (sees all four hands)."""
from __future__ import annotations

import json

import torch
import torch.nn as nn

from .features import READ_DIM, read_features
from .paths import fetch
from .venv import ACTOR_DIM, CALL_DIM, CRITIC_EXTRA, N_CALLS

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
    inside the network, so every caller passes the plain observation.
    `calls`: the network sees the calls block of the observation and has a call head (the call is
    chosen after the card, conditioned on it). Without it the network never calls and ignores calls."""

    def __init__(self, width: int = 512, blocks: int = 3, read: bool = False, calls: bool = False):
        super().__init__()
        self.cfg = {"width": width, "blocks": blocks}
        if read:
            self.cfg["read"] = True  # older checkpoints have no key: plain observation
        if calls:
            self.cfg["calls"] = True
        self.read, self.calls = read, calls
        self.obs_dim = ACTOR_DIM + (CALL_DIM if calls else 0)
        self.trunk = Trunk(self.obs_dim + (READ_DIM if read else 0), width, blocks)
        self.card_head = nn.Linear(width, 40)
        self.trump_head = nn.Linear(width, 1)
        self.belief_head = nn.Linear(width, CRITIC_EXTRA)  # auxiliary: who holds each unseen card
        nn.init.normal_(self.card_head.weight, std=0.01)
        nn.init.normal_(self.trump_head.weight, std=0.01)
        if calls:
            self.call_head = nn.Linear(width, 40 * (N_CALLS - 1))  # per card: busso, volo, striscio vs none
            nn.init.normal_(self.call_head.weight, std=0.01)

    def inputs(self, obs: torch.Tensor) -> torch.Tensor:
        o = obs[:, :self.obs_dim]
        return torch.cat([o, read_features(o)], dim=-1) if self.read else o

    def hidden(self, obs: torch.Tensor) -> torch.Tensor:
        return self.trunk(self.inputs(obs))

    def card_logits(self, h: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        return self.card_head(h).float().masked_fill(~legal, NEG)

    def forward(self, obs: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """Masked card logits [B, 40]."""
        return self.card_logits(self.hidden(obs), legal)

    def policy_and_belief(self, obs: torch.Tensor, legal: torch.Tensor, with_hidden: bool = False):
        """Masked card logits [B, 40] and belief logits [B, 40, 3] over (next, partner, previous)."""
        h = self.hidden(obs)
        logits = self.card_logits(h, legal)
        out = (logits, self.belief_head(h).float().view(-1, 40, 3))
        return out + (h,) if with_hidden else out

    def call_logits(self, h: torch.Tensor, card: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Masked call logits [B, 4] (none, busso, volo, striscio) for the chosen `card`."""
        b = h.shape[0]
        logits = torch.zeros(b, N_CALLS, device=h.device)
        if self.calls:
            per_card = self.call_head(h).float().view(b, 40, N_CALLS - 1)
            logits[:, 1:] = per_card[torch.arange(b, device=h.device), card]
        else:
            mask = mask & (torch.arange(N_CALLS, device=h.device) == 0)
        return logits.masked_fill(~mask, NEG)

    def choose_call(self, h: torch.Tensor, card: torch.Tensor, mask: torch.Tensor, bias: float = 0.0) -> torch.Tensor:
        """The most likely allowed call for the chosen `card`; `bias` is added to "none" (higher: fewer calls)."""
        logits = self.call_logits(h, card, mask)
        logits[:, 0] += bias
        return logits.argmax(1)

    def trump_logits(self, cand_obs: torch.Tensor) -> torch.Tensor:
        """cand_obs [B, 4, D]: the chooser's observation under each candidate trump -> [B, 4]."""
        b = cand_obs.shape[0]
        return self.trump_head(self.trunk(self.inputs(cand_obs.reshape(b * 4, -1)))).view(b, 4)


class Critic(nn.Module):
    """V(full state) for the acting player's team, in normalised points (return / 11)."""

    def __init__(self, width: int = 512, blocks: int = 3, calls: bool = False):
        super().__init__()
        self.cfg = {"width": width, "blocks": blocks}
        if calls:
            self.cfg["calls"] = True
        self.obs_dim = ACTOR_DIM + (CALL_DIM if calls else 0)
        self.trunk = Trunk(self.obs_dim + CRITIC_EXTRA, width, blocks)
        self.head = nn.Linear(width, 1)

    def forward(self, obs: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(torch.cat([obs[:, :self.obs_dim], extra], dim=-1))).squeeze(-1)


def save_checkpoint(path, actor: Actor, critic: Critic | None = None, optim: dict | None = None, **meta):
    """`optim` holds the optimizers' state dicts, so that a resumed run continues exactly."""
    payload = {"actor": actor.state_dict(), "actor_cfg": actor.cfg, "meta": meta}
    if optim is not None:
        payload["optim"] = optim
    if critic is not None:
        payload["critic"] = critic.state_dict()
        payload["critic_cfg"] = critic.cfg
    torch.save(payload, path)


def export_checkpoint(payload: dict, path):
    """Writes the networks of a checkpoint (not the optimizers) as .safetensors, the published format."""
    from safetensors.torch import save_file

    tensors = {f"{net}.{name}": value.contiguous() for net in ("actor", "critic") for name, value in payload[net].items()}
    save_file(tensors, path, metadata={k: json.dumps(payload[k]) for k in ("actor_cfg", "critic_cfg", "meta")})


def read_checkpoint(path, device="cpu") -> dict:
    """The contents of a training checkpoint (.pt) or of published weights (.safetensors, downloaded if missing)."""
    path = fetch(path)
    if path.suffix != ".safetensors":
        return torch.load(path, map_location=device, weights_only=True)
    from safetensors import safe_open

    with safe_open(path, framework="pt", device=str(device)) as f:
        payload = {k: json.loads(v) for k, v in f.metadata().items() if k in ("actor_cfg", "critic_cfg", "meta")}
        payload.update(actor={}, critic={})
        for key in f.keys():
            net, name = key.split(".", 1)
            payload[net][name] = f.get_tensor(key)
    return payload


def load_checkpoint(path, device="cpu", with_critic: bool = False):
    """The actor, or (actor, critic), of a checkpoint, ready to play."""
    payload = read_checkpoint(path, device)
    actor = Actor(**payload["actor_cfg"]).to(device)
    actor.load_state_dict(payload["actor"])
    actor.eval()
    if not with_critic:
        return actor
    critic = Critic(**payload["critic_cfg"]).to(device)
    critic.load_state_dict(payload["critic"])
    critic.eval()
    return actor, critic
