"""Lets the Python arena play against the existing TypeScript bot (src/lib/bot).

A pool of Node workers runs bridge/bot_server.ts; each decision of the TS bot is a
JSON request built from the VecEnv state.  Seat mapping: the TS engine advances
playerOrder backwards, the simulator forwards, so  ts_index = (-seat) % 4  (teams are
preserved: even indices are one team in both).
"""
from __future__ import annotations

import json
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from .venv import CALLS, SUITS, VecEnv, card_id, card_name

RL = Path(__file__).resolve().parents[1]


class _Worker:
    def __init__(self):
        self.proc = subprocess.Popen(
            # node + tsx's own entry point: the same on Windows, macOS and Linux
            ["node", str(RL / "node_modules" / "tsx" / "dist" / "cli.mjs"), str(RL / "bridge" / "bot_server.ts")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1, cwd=str(RL),
        )
        self.lock = threading.Lock()

    def ask(self, request: dict) -> dict:
        with self.lock:
            self.proc.stdin.write(json.dumps(request) + "\n")
            self.proc.stdin.flush()
            reply = json.loads(self.proc.stdout.readline())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def close(self):
        self.proc.stdin.close()
        self.proc.terminate()


class TSBotAgent:
    """A bot running in the web app's own TypeScript code: the PUCT + heuristics bot (default,
    including its call words between partners) or the exported network (`bot="rl"`).

    The TS bots read every call made at the table. The exported network's own calls go into the
    simulator (`call`), with `call_bias` added to its "no call" logit; the PUCT bot's calls are only
    remembered for its own requests, so the Python players never see them."""

    name = "ts-bot"

    def __init__(self, workers: int = 8, settings: dict | None = None, bot: str = "mcts", call_bias: float = 0.0):
        self.bot = bot
        self.workers = [_Worker() for _ in range(workers)]
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.settings = settings or {}
        self.call_bias = call_bias
        self.calls: dict[tuple[int, int], str] = {}  # (env index, trick) -> call word said by the PUCT bot
        self.last_call: dict[int, int] = {}  # env index -> call of the exported network's last lead

    def close(self):
        for w in self.workers:
            w.close()
        self.pool.shutdown()

    def reset(self):
        self.calls.clear()
        self.last_call.clear()

    # --------------------------------------------------------------- requests
    def _request(self, state: dict, e: int) -> dict:
        owner, step, trump = state["owner"][e], state["step"][e], state["trump"][e]
        real = (lambda c: card_name((c + 10 * trump) % 40)) if trump >= 0 else card_name
        ts = lambda seat: (-int(seat)) % 4  # noqa: E731
        hands = [[] for _ in range(4)]
        played = []
        for c in range(40):
            if step[c] < 0:
                hands[ts(owner[c])].append(real(c))
            else:
                played.append((int(step[c]), c))
        played.sort()
        entries = [{"seat": ts(owner[c]), "card": real(c)} for _, c in played]
        for k in range(0, len(entries), 4):
            call = state["call"][e][played[k][1]]
            word = CALLS[call] if call else self.calls.get((e, k // 4))
            if word:
                entries[k]["callWord"] = word
        n_done = (len(entries) // 4) * 4
        history = []
        for k in range(0, n_done, 4):
            winner = next(ts(owner[c]) for s, c in played[k:k + 4] if state["won"][e][c])
            history.append({"entries": entries[k:k + 4], "winner": winner})
        return {
            "id": e, "seat": ts(state["cur"][e]), "hands": hands,
            "trump": SUITS[trump] if trump >= 0 else None, "chooser": ts(state["chooser"][e]),
            "table": entries[n_done:], "history": history,
            "unitsA": int(state["units"][e][0]), "unitsB": int(state["units"][e][1]),
            "settings": self.settings, "bot": self.bot, "callBias": self.call_bias,
        }

    def _ask_all(self, env: VecEnv, mask: torch.Tensor | None):
        state = {
            "owner": env.owner.cpu().tolist(), "step": env.played_step.cpu().tolist(),
            "trump": env.trump_real.cpu().tolist(), "cur": env.cur.cpu().tolist(),
            "chooser": env.chooser.cpu().tolist(), "units": env.units.cpu().tolist(),
            "won": env.won.cpu().tolist(), "call": env.call_card.cpu().tolist(),
        }
        idxs = range(env.N) if mask is None else mask.nonzero().flatten().cpu().tolist()
        requests = [self._request(state, e) for e in idxs]
        replies = list(self.pool.map(lambda ir: self.workers[ir[0] % len(self.workers)].ask(ir[1]),
                                     enumerate(requests)))
        return list(idxs), replies, state

    # ------------------------------------------------------------------ agent
    def choose_trump(self, env: VecEnv, mask: torch.Tensor | None = None):
        out = torch.zeros(env.N, dtype=torch.long)
        idxs, replies, _ = self._ask_all(env, mask)
        for e, reply in zip(idxs, replies):
            out[e] = SUITS.index(reply["action"])
        return out.to(env.device)

    def act(self, env: VecEnv, obs, legal, mask=None):
        out = legal.float().argmax(1).cpu()  # placeholder (a legal card) where we do not act
        idxs, replies, state = self._ask_all(env, mask)
        for e, reply in zip(idxs, replies):
            out[e] = (card_id(reply["action"]) - 10 * state["trump"][e]) % 40
            if reply.get("callWord") and env.t % 4 == 0:
                if self.bot == "rl":
                    self.last_call[e] = CALLS.index(reply["callWord"])
                else:
                    self.calls[(e, env.t // 4)] = reply["callWord"]
        return out.to(env.device)

    def call(self, env: VecEnv, obs, card, mask=None):
        """The exported network's call with the card it just chose (asked in `act`); 0 otherwise."""
        out = torch.tensor([self.last_call.pop(e, 0) for e in range(env.N)], dtype=torch.long)
        return out.to(env.device)
