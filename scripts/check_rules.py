"""Replays hands produced by the real TypeScript engine inside VecEnv and checks that
turn order, legal moves, trick winners and scores are identical.

    npx tsx bridge/gen_games.ts 2000 > games.jsonl
    python scripts/check_rules.py games.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from becaccino.venv import SUITS, VecEnv, card_id, card_name  # noqa: E402


def ts_to_seat(i: int) -> int:
    return (-i) % 4


def main(path: str, device: str):
    raw = Path(path).read_bytes()  # Windows PowerShell 5 redirects with ">" as UTF-16
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
    games = [json.loads(line) for line in text.splitlines() if line.strip()]
    n = len(games)
    owner = torch.zeros(n, 40, dtype=torch.long)
    chooser = torch.zeros(n, dtype=torch.long)
    trump = torch.zeros(n, dtype=torch.long)
    for g, game in enumerate(games):
        for i, hand in enumerate(game["hands"]):
            assert len(hand) == 10
            for c in hand:
                owner[g, card_id(c)] = ts_to_seat(i)
        chooser[g] = ts_to_seat(game["chooser"])
        trump[g] = SUITS.index(game["trump"])

    env = VecEnv(n, device=device)
    env.reset(owner=owner, chooser=chooser)
    env.choose_trump(trump.to(env.device))
    tr = trump
    for t in range(40):
        _, _, legal = env.observe()
        legal = legal.cpu()
        cur = env.cur.cpu()
        action = torch.zeros(n, dtype=torch.long)
        for g, game in enumerate(games):
            play = game["plays"][t]
            assert ts_to_seat(play["seat"]) == cur[g].item(), f"turn mismatch game {g} step {t}"
            mine = sorted(card_name((c + 10 * tr[g].item()) % 40) for c in legal[g].nonzero().flatten().tolist())
            assert mine == play["legal"], f"legal mismatch game {g} step {t}: {mine} vs {play['legal']}"
            action[g] = (card_id(play["card"]) - 10 * tr[g].item()) % 40
        env.step(action.to(env.device))
        if t % 4 == 3:
            cur = env.cur.cpu()
            for g, game in enumerate(games):
                assert ts_to_seat(game["winners"][t // 4]) == cur[g].item(), f"winner mismatch game {g} trick {t // 4}"
    units = env.units.cpu()
    points = env.points().cpu()
    for g, game in enumerate(games):
        assert units[g, 0].item() == game["unitsA"] and units[g, 1].item() == game["unitsB"], f"units mismatch {g}"
        assert points[g, 0].item() == game["scoreA"] and points[g, 1].item() == game["scoreB"], f"score mismatch {g}"
    assert (units.sum(1) == 35).all() and (points.sum(1) == 11).all()
    print(f"OK: {n} hands replayed on {device}; turn order, legal moves, winners and scores all match.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("games", help="hands written by bridge/gen_games.ts")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    main(args.games, args.device)
