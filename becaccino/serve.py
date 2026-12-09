"""Local HTTP server that plays network + search for the web UI (`web/`).

    python -m becaccino.serve --ckpt runs/v4_long/ckpt_03200.pt            # network + search
    python -m becaccino.serve --ckpt runs/v4_long/ckpt_03200.pt --plain    # network only

POST /act with what the player to move knows, nothing more:
    {"trump": suit or null, "chooser": seat, "hand": [cards], "plays": [[seat, card], ...],
     "plain": bool, "k": deals played out, "pool": deals weighted, "z": confidence threshold}
Cards are suit * 10 + rank strength, with suits in the app's order (cups, coins, clubs, swords)
and ranks from 4 up to 3.  Seats are relative to the player to move: 0 = the player, 1 = next
to play, 2 = partner, 3 = previous.  `trump` null means the player must choose the briscola.
The answer is {"suit": s} or {"card": c, "net_card": c, "ms": time}.
Search settings are per move (each bot can have its own); missing ones take DEFAULTS, the tested S1
setting. `plain` true: the network alone, no search.

The hidden cards are filled in arbitrarily to build the simulator state; nothing reads them,
the search samples its own deals from what the player has seen.
"""
from __future__ import annotations

import signal
import sys

if __name__ == "__main__":
    # Ctrl+C in the terminal also reaches this process (started by `npm run ui`): exit quietly,
    # also while torch is still loading
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

from .agents import NNAgent
from .nets import load_checkpoint
from .search import SearchAgent
from .venv import VecEnv


def build_env(req: dict) -> VecEnv:
    hand, plays, chooser = req["hand"], req["plays"], int(req["chooser"])
    owner = [-1] * 40
    for c in hand:
        owner[c] = 0
    count = [0, 0, 0, 0]
    for seat, c in plays:
        owner[c] = seat
        count[seat] += 1
    count[0] += len(hand)
    if count[0] != 10 or max(count) > 10 or len(set(hand) | {c for _, c in plays}) != len(hand) + len(plays):
        raise ValueError("inconsistent request: the player must hold 10 cards minus those it played, all distinct")
    seat = 1
    for c in range(40):  # unseen cards: any split with the right number per player
        if owner[c] < 0:
            while count[seat] >= 10:
                seat += 1
            owner[c] = seat
            count[seat] += 1
    env = VecEnv(1)
    env.reset(owner=torch.tensor([owner]), chooser=torch.tensor([chooser]))
    return env


DEFAULTS = {"k": 128, "pool": 2048, "z": 2.0}   # S1: about 0.4 s per decision on 2 CPU threads
LIMITS = {"k": (8, 1024), "pool": (8, 16384), "z": (0.0, 10.0)}


class Player:
    def __init__(self, ckpt: str, plain: bool, seed: int):
        actor, critic = load_checkpoint(ckpt, "cpu", with_critic=True)
        self.actor, self.critic, self.plain = actor, critic, plain
        self.net = NNAgent(actor)
        self.searchers: dict[tuple, SearchAgent] = {}
        self.seed = seed
        self.name = "network" if plain else "network + search"

    def agent_for(self, req: dict):
        if self.plain or req.get("plain"):
            return self.net
        cfg = {}
        for key, (lo, hi) in LIMITS.items():
            value = float(req.get(key, DEFAULTS[key]))
            if not lo <= value <= hi:
                raise ValueError(f"{key} = {value:g} outside [{lo}, {hi}]")
            cfg[key] = value
        k, pool, z = int(cfg["k"]), max(int(cfg["pool"]), int(cfg["k"])), cfg["z"]
        if (k, pool, z) not in self.searchers:
            self.searchers[(k, pool, z)] = SearchAgent(self.actor, self.critic, worlds=k, pool=pool, z=z)
        return self.searchers[(k, pool, z)]

    @torch.no_grad()
    def __call__(self, req: dict) -> dict:
        agent = self.agent_for(req)
        env = build_env(req)
        env.gen.manual_seed(self.seed)
        self.seed += 1
        if req.get("trump") is None:
            return {"suit": int(agent.choose_trump(env)[0])}
        trump = int(req["trump"])
        env.choose_trump(torch.tensor([trump]))
        for _, c in req["plays"]:
            env.step(torch.tensor([((c // 10 - trump) % 4) * 10 + c % 10]))
        if int(env.cur[0]) != 0:
            raise ValueError("the plays sent do not lead to the player's turn")
        obs, _, legal = env.observe()
        to_app = lambda c: ((c // 10 + trump) % 4) * 10 + c % 10  # noqa: E731
        t0 = time.time()
        card = int(agent.act(env, obs, legal)[0])
        ms = 1000 * (time.time() - t0)
        return {"card": to_app(card), "net_card": to_app(int(self.net.act(env, obs, legal)[0])), "ms": round(ms)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--plain", action="store_true", help="network only, no search")
    p.add_argument("--threads", type=int, default=2, help="CPU threads for PyTorch")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    player = Player(args.ckpt, args.plain, args.seed)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"ok": True, "agent": player.name, "defaults": DEFAULTS})

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                self._send(200, player(req))
            except Exception as error:  # report to the UI instead of dropping the connection
                self._send(400, {"error": str(error)})

        def log_message(self, *args):
            pass

    print(f"serving {player.name} from {args.ckpt} on http://127.0.0.1:{args.port}", flush=True)
    with HTTPServer(("127.0.0.1", args.port), Handler) as httpd:
        httpd.serve_forever()


if __name__ == "__main__":
    main()
