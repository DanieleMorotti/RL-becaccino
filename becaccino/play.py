"""Play Becaccino in the terminal against the trained agent.

    python -m becaccino.play                                              # raw network (instant)
    python -m becaccino.play --search                                     # network + search (stronger)
    python -m becaccino.play --hint                                       # also show what the bot would play in your seat
    python -m becaccino.play --words few                                  # the bots say fewer words
    python -m becaccino.play --ckpt runs/v4_long/ckpt_03200.pt            # another network

You sit South; your partner (North) and both opponents (East, West) are the bot.
Play goes South -> East -> North -> West.

With a network trained with call words (the default, K2), whoever leads a trick may add a word:
busso (I keep the 2 or 3 of that suit: play your highest card and lead the suit back), volo (the
last card of that suit) or striscio (another card of that suit below the ace is left). The bots say
them truthfully and read everyone's, yours too, as true. `--words` sets how often the bots speak:
many (as trained), normal (as in the web UI), few.
"""
from __future__ import annotations

import argparse

import torch

from .agents import NNAgent
from .device import pick_device
from .nets import load_checkpoint
from .venv import CALLS, VecEnv

SEATS = ["You", "East", "North (partner)", "West"]
SUIT_IT = ["Coppe", "Denari", "Bastoni", "Spade"]
RANK_IT = ["4", "5", "6", "7", "Fante", "Cavallo", "Re", "Asso", "2", "3"]
COINS_4 = 10
WORD_BIAS = {"many": 0.0, "normal": 2.0, "few": 4.0}  # added to "no word": the web UI uses normal


def name(real_id: int) -> str:
    return f"{RANK_IT[real_id % 10]} di {SUIT_IT[real_id // 10]}"


def show_hand(real_ids: list[int], numbered: list[int] | None = None) -> str:
    lines = []
    for s in range(4):
        cards = sorted((c for c in real_ids if c // 10 == s), reverse=True)
        if not cards:
            continue
        parts = []
        for c in cards:
            tag = f"[{numbered.index(c) + 1}] " if numbered and c in numbered else ""
            parts.append(tag + RANK_IT[c % 10])
        lines.append(f"  {SUIT_IT[s]:8s} " + "  ".join(parts))
    return "\n".join(lines)


def ask(prompt: str, n: int) -> int:
    while True:
        raw = input(prompt).strip()
        if raw.isdigit() and 1 <= int(raw) <= n:
            return int(raw) - 1
        print(f"  type a number between 1 and {n}")


def bot_word(actor, env: VecEnv, obs, card, bias: float) -> torch.Tensor:
    """The network's word for leading with `card` (0 = none), with `bias` added to "no word"."""
    if not actor.calls or env.t % 4 != 0:
        return torch.zeros_like(card)
    logits = actor.call_logits(actor.hidden(obs), card, env.call_mask(card))
    logits[:, 0] += bias
    return logits.argmax(1)


def play_hand(env: VecEnv, agent, chooser: int | None, hint: bool, bias: float) -> tuple[int, int, int]:
    """Plays one hand, returns (my team's points, their points, chooser used)."""
    env.reset()
    if chooser is None:  # first hand: whoever holds the 4 of Denari
        chooser = int(env.owner[0, COINS_4])
    env.reset(owner=env.owner, chooser=torch.tensor([chooser], device=env.device))
    if hasattr(agent, "reset"):
        agent.reset()
    everyone = torch.ones(1, dtype=torch.bool, device=env.device)

    mine = [c for c in range(40) if int(env.owner[0, c]) == 0]
    print("\n" + "=" * 60)
    print(f"New hand. {SEATS[chooser]} choose{'s' if chooser else ''} the briscola and lead{'s' if chooser else ''}.")
    print("Your cards:\n" + show_hand(mine))
    bot_suit = agent.choose_trump(env, everyone)
    if chooser == 0:
        if hint:
            print(f"  (bot would choose {SUIT_IT[int(bot_suit[0])]})")
        for i, s in enumerate(SUIT_IT):
            print(f"  [{i + 1}] {s}")
        suit = torch.tensor([ask("Briscola? ", 4)], device=env.device)
    else:
        suit = bot_suit
    env.choose_trump(suit)
    trump = int(suit[0])
    print(f"Briscola: {SUIT_IT[trump]}")

    def real(canon: int) -> int:
        return (canon + 10 * trump) % 40

    table: list[tuple[int, int]] = []
    for t in range(40):
        obs, _, legal = env.observe()
        seat = int(env.cur[0])
        if t % 4 == 0:
            print(f"\n-- Trick {t // 4 + 1} (briscola {SUIT_IT[trump]}) --")
        bot_action = agent.act(env, obs, legal, everyone)
        bot_call = bot_word(agent.actor, env, obs, bot_action, bias)
        if seat == 0:
            hand = [real(c) for c in env.hand_mask()[0].nonzero().flatten().tolist()]
            options = [real(c) for c in legal[0].nonzero().flatten().tolist()]
            print("Your cards:\n" + show_hand(hand, options))
            if hint:
                said = f", saying {CALLS[int(bot_call[0])]}" if int(bot_call[0]) else ""
                print(f"  (bot would play {name(real(int(bot_action[0])))}{said})")
            if len(options) == 1:
                choice = options[0]
                print(f"  only one legal card: {name(choice)}")
            else:
                choice = options[ask("Play which card? ", len(options))]
            action = torch.tensor([(choice - 10 * trump) % 40], device=env.device)
            call = torch.zeros_like(action)
            if agent.actor.calls and t % 4 == 0:
                print("  " + "  ".join(f"[{i + 1}] {w or 'no word'}" for i, w in enumerate(CALLS)))
                call = torch.tensor([ask("Word? ", len(CALLS))], device=env.device)
        else:
            action, call = bot_action, bot_call
        card = real(int(action[0]))
        table.append((seat, card))
        said = f"  -- {CALLS[int(call[0])].upper()}" if int(call[0]) else ""
        print(f"  {SEATS[seat]:16s} {name(card)}{said}")
        before = env.units[0].clone()
        env.step(action, call)
        if t % 4 == 3:
            gain = int((env.units[0] - before).sum())
            winner = int(env.cur[0])
            whole, thirds = divmod(gain, 3)
            worth = " ".join(x for x in (str(whole) if whole or not thirds else "", f"{thirds}/3" if thirds else "") if x)
            print(f"  -> {SEATS[winner]} take{'s' if winner else ''} the trick (worth {worth})")
            table.clear()
    pts = env.points()[0].tolist()
    print(f"\nHand over: you and North {pts[0]}, East and West {pts[1]}")
    return pts[0], pts[1], chooser


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/k2b_busso/ckpt_01200.pt")
    p.add_argument("--search", action="store_true", help="add decision-time search (slower, stronger)")
    p.add_argument("--worlds", type=int, default=128)
    p.add_argument("--pool", type=int, default=2048)
    p.add_argument("--hint", action="store_true", help="show the bot's move for your seat")
    p.add_argument("--words", choices=list(WORD_BIAS), default="normal",
                   help="how often the bots say a word when leading (networks trained with calls)")
    p.add_argument("--target", type=int, default=31)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()
    dev = pick_device(args.device)
    if args.search:
        from .search import SearchAgent
        actor, critic = load_checkpoint(args.ckpt, dev, with_critic=True)
        agent = SearchAgent(actor, critic, worlds=args.worlds, pool=args.pool)
    else:
        agent = NNAgent(load_checkpoint(args.ckpt, dev))
    env = VecEnv(1, device=dev, seed=args.seed)
    if not agent.actor.calls:
        print("This network was trained without call words: nobody says them.")
    us = them = 0
    chooser = None
    with torch.no_grad():
        while us < args.target and them < args.target:
            a, b, chooser = play_hand(env, agent, chooser, args.hint, WORD_BIAS[args.words])
            us, them = us + a, them + b
            chooser = (chooser + 1) % 4
            print(f"Match score: you and North {us} - {them} East and West")
    print("\nYou win the match!" if us > them else "\nThe bots win the match." if them > us else "\nDraw.")


if __name__ == "__main__":
    main()
