"""Local HTTP server that plays network + search: the web UI's "Ricerca" level.

    python -m becaccino.serve          # then npm run ui (or reload the page)

The web UI works without it; the level appears only while this server is running.

POST /act with what the player to move knows, nothing more:
    {"trump": suit or null, "chooser": seat, "hand": [cards], "plays": [[seat, card, call], ...],
     "call_bias": bias}
Cards are suit * 10 + rank strength, with suits in the app's order (cups, coins, clubs, swords)
and ranks from 4 up to 3.  Seats are relative to the player to move: 0 = the player, 1 = next
to play, 2 = partner, 3 = previous.  `call` is the word said with a led card (0 none, 1 busso,
2 volo, 3 striscio).  `trump` null means the player must choose the briscola.
The answer is {"suit": s} or {"card": c, "call": w, "net_card": c, "ms": time}: `net_card` is what the
network alone would play, `call` the word said when leading. `call_bias` is added to the network's
"no call" logit for this player's own call (0: as trained; higher: fewer calls).

The hidden cards are filled in arbitrarily to build the simulator state; nothing reads them,
the search samples its own deals from what the player has seen.
"""
from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

from .agents import NNAgent, agent_calls
from .nets import load_checkpoint
from .paths import DEFAULT_NET
from .search import SearchAgent
from .venv import N_CALLS, VecEnv


def build_env(req: dict) -> VecEnv:
    """The start of the hand, with the cards the player cannot see split arbitrarily among the others."""
    hand, plays, chooser = req["hand"], req["plays"], int(req["chooser"])
    owner = [-1] * 40
    for c in hand:
        owner[c] = 0
    count = [0, 0, 0, 0]
    for seat, c, *_ in plays:
        owner[c] = seat
        count[seat] += 1
    count[0] += len(hand)
    if count[0] != 10 or max(count) > 10 or len(set(hand) | {p[1] for p in plays}) != len(hand) + len(plays):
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


class Player:
    """Answers the requests, one at a time."""

    def __init__(self, ckpt: str, worlds: int, pool: int, seed: int):
        actor = load_checkpoint(ckpt)
        self.net = NNAgent(actor)
        self.agent = SearchAgent(actor, worlds=worlds, pool=pool)
        self.seed = seed

    @torch.no_grad()
    def __call__(self, req: dict) -> dict:
        env = build_env(req)
        env.gen.manual_seed(self.seed)
        self.seed += 1
        if req.get("trump") is None:
            return {"suit": int(self.agent.choose_trump(env)[0])}
        trump = int(req["trump"])
        env.choose_trump(torch.tensor([trump]))
        for k, (_, c, *call) in enumerate(req["plays"]):
            call = int(call[0]) if call and k % 4 == 0 else 0
            if not 0 <= call < N_CALLS:
                raise ValueError(f"unknown call {call}")
            env.step(torch.tensor([((c // 10 - trump) % 4) * 10 + c % 10]), torch.tensor([call]))
        if int(env.cur[0]) != 0:
            raise ValueError("the plays sent do not lead to the player's turn")
        obs, _, legal = env.observe()
        to_app = lambda c: ((c // 10 + trump) % 4) * 10 + c % 10  # noqa: E731
        t0 = time.time()
        card = self.agent.act(env, obs, legal)
        ms = 1000 * (time.time() - t0)
        self.net.call_bias = float(req.get("call_bias", 0.0))
        call = agent_calls(self.net, env, obs, card)  # the word goes with the chosen card, from the network
        return {"card": to_app(int(card[0])), "call": int(call[0]),
                "net_card": to_app(int(self.net.act(env, obs, legal)[0])), "ms": round(ms)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=DEFAULT_NET)
    p.add_argument("--port", type=int, default=8917)
    p.add_argument("--worlds", type=int, default=128, help="deals played out for every legal card")
    p.add_argument("--pool", type=int, default=2048, help="deals sampled and weighted to pick them from")
    p.add_argument("--threads", type=int, default=2, help="CPU threads for PyTorch")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    player = Player(args.ckpt, args.worlds, args.pool, args.seed)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"ok": True})

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                self._send(200, player(req))
            except Exception as error:  # report to the UI instead of dropping the connection
                self._send(400, {"error": str(error)})

        def log_message(self, *args):
            pass

    print(f"network + search from {args.ckpt} on http://127.0.0.1:{args.port} (Ctrl+C to stop)", flush=True)
    with HTTPServer(("127.0.0.1", args.port), Handler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
