# RL-becaccino

A reinforcement-learning agent for **Becaccino / Maraffone**, the Italian four-player trick-taking
card game, trained from scratch by self-play. It comes with:

- a decision-time **search** that can correct the network's card in the middle of a hand;
- a **web UI** to play against the bots, all in the browser: the network runs from a 2.3 MB
  file, and each bot can be set to the network or to the original app's MCTS bot;
- a **terminal game** and an **evaluation harness** that plays any two agents against each other
  on duplicate deals.

Every experiment, including the ones that failed, is logged with its command and result in
[`EXPERIMENTS.md`](EXPERIMENTS.md).

## Highlights

- **No human games used.** One network plays all four seats and learns only from the hand points
  it wins (PPO), plus a small nudge towards the usual meaning of *busso*. It has seen 69 M hands.
- **Call words.** The bots say *busso*, *volo* and *striscio* when they lead and read everyone's
  words, yours too. *Busso* means what players mean by it: "I keep the 2 or 3 of this suit, win
  this trick with your highest card and lead the suit back".
- **Strength.** It beats a rule-based player by **+2.1 points per hand** (out of 11). L1, the network
  it was trained from, beats the original app's MCTS bot by +1.8 points per hand and wins about 82%
  of matches to 31; the default network is 0.07 behind L1 head to head.
- **Card reading.** An extra network output guesses who holds every unseen card. The search uses
  these guesses to sample likely deals.

## Results

All numbers come from **duplicate deals**. Every deal is played twice with the same cards, once
with each side holding them, so most of the card luck cancels. *Margin* is the hand points won
minus the hand points lost, per hand (a hand is worth 11 points). The ± is a 95% interval, that
is 1.96 standard errors of the mean over the deals.

| Match-up | Margin per hand | Deals |
|---|---|---|
| **L1** vs the app's MCTS bot, 500 simulations | **+1.77 ± 0.21** (82% of matches) | 300 |
| L1 vs the app's MCTS bot (E1 on the same deals: +1.28 ± 0.21, 72%) | +1.55 ± 0.28 (77% of matches) | 200 |
| L1 + search vs the app's MCTS bot (same 200 deals) | +1.22 ± 0.25 (72% of matches) | 200 |
| K2 vs L1 (what the shared meaning of *busso* costs) | −0.069 ± 0.015 | 32,000 |
| K2 vs rule-based heuristic (L1: +2.11) | +2.14 | 8,000 |
| L1 vs C1 (same recipe, half the training hands) | +0.126 ± 0.015 | 32,000 |
| L1 vs the same recipe with a network 3.3× larger | −0.030 ± 0.015 | 32,000 |
| L1 + search vs C1 + search | +0.03 ± 0.065 | 2,000 |
| Network + search vs network alone (E1) | +0.74 ± 0.19 | 200 |
| Search with 3× the deals vs default search (both on L1) | +0.03 ± 0.11 | 400 |

What these numbers show:

- **More hands helped; a bigger network barely did.** Training on twice the hands gave +0.13 per
  hand. Making the network three times larger gave only +0.03.
- **The search makes up for a weaker network.** It gains a lot over the network it runs on, but
  two searches on networks of different strength are nearly level. Giving the search three times
  as many deals gave no measurable gain.
- **Against other players the search does not help.** The search assumes everyone plays like the
  network. Against the app's MCTS bot it scored 0.33 less than the network alone on the same
  deals. That is within the noise of 200 deals, but the first network showed the same thing.
  Against anyone but itself, the network alone is at least as strong.
- **Training gains carry over to an outside opponent.** L1 beats the MCTS bot by half a point
  more per hand than E1 did on the same deals.
- **No clear weakness found in earlier networks.** Two agents trained only to exploit E1 and E4
  found nothing (J1, J2 in the log). E1 also lost at most about 0.07 points per hand when
  partnered with a player other than itself (M1).

The networks named in the log, in order:

| Name | What it is |
|---|---|
| E1 | the first recipe: 1,200 iterations, 9.8 M hands |
| E4 | E1 with about three times the hands |
| C1 | E4 trained with call words |
| L1 | C1 with twice the hands (59 M) |
| **K2** | L1 with 10 M more hands that teach the usual meaning of *busso*; the default everywhere |

## Setup

You need Python 3.10 or newer and Node 20 or newer.

```bash
python -m venv .venv
# activate it:  macOS / Linux  source .venv/bin/activate
#               Windows        .venv\Scripts\activate
pip install -r requirements.txt   # for an NVIDIA GPU, install torch first as shown on pytorch.org
npm install                       # web UI, and the bridge to the app's TypeScript engine and bot
```

The commands below assume the environment is active.

**Weights.** Trained weights are not in the repository. Train a network (see [Training](#training))
or place a checkpoint at `runs/k2b_busso/ckpt_01200.pt`, the default path of every tool. Then export
its browser file:

```bash
python scripts/export_web.py runs/k2b_busso/ckpt_01200.pt            # writes web/becaccino-rl.bin (int8, ~2.3 MB)
python scripts/check_web_export.py runs/k2b_busso/ckpt_01200.pt 300  # browser code vs Python, card by card
```

## Play

### Web UI

```bash
npm run ui
# open http://localhost:3001
```

Everything runs in the browser, so `npm run build-ui` gives a static site (in `web/dist/`) that
can be served from anywhere. Each bot has a level, set from **Info → Livello bot**:
- **Normale** (default): the network, which answers instantly.
- **Facile**: the original app's MCTS bot, which L1 beats by about 1.8 points per hand.

The network's bots say a word on about 1 lead in 4, and read everyone's words, yours too. After your
*busso*, a partner whose 2 or 3 would win the trick plays it about 9 times in 10.

### Terminal

```bash
python -m becaccino.play                  # you are South; partner and opponents are the bot
python -m becaccino.play --search         # bots use the search (slower)
python -m becaccino.play --hint           # show the bot's choice for your seat
python -m becaccino.play --words few      # bots speak less: many | normal | few
python -m becaccino.play --ckpt runs/<run>/ckpt_XXXXX.pt
```

## Training

```bash
# L1: from scratch
python -m becaccino.train --run l1_long --iters 7200 --calls --save-every 200

# K2, the default network: L1, then the meaning of busso
python -m becaccino.train --run k2b_busso --init runs/l1_long/ckpt_07200.pt --iters 1200 --calls \
    --busso 0.5 --busso-practice 0.25 --lr 1e-4 --lr-final 3e-5 --ent 0.01 --ent-final 0.003 --save-every 100

# continue a stopped run exactly where it left off
python -m becaccino.train --run l1_long --iters 7200 --calls --save-every 200 --resume runs/l1_long/latest.pt
```

- **Output:** checkpoints, `latest.pt` and a `log.jsonl` go to `runs/<run>/`.
- **Device:** `--device` defaults to `auto`, which uses a GPU when PyTorch finds one and the CPU
  otherwise.
- **Progress check:** `--eval-vs <ckpt> --eval-every N` plays a fixed set of deals against another
  network during training.
- **Network size:** `--width` and `--blocks` set it.

## Evaluation

```bash
python -m becaccino.evaluate --x runs/k2b_busso/ckpt_01200.pt --y heuristic --deals 8000
python -m becaccino.evaluate --x runs/k2b_busso/ckpt_01200.pt --y ts:500 --deals 300 --chunk 60
python -m becaccino.evaluate --x runs/k2b_busso/ckpt_01200.pt:search:k=128,pool=2048 --y runs/k2b_busso/ckpt_01200.pt --deals 200 --chunk 50
```

Agent specs:

| Spec | Agent |
|---|---|
| `random` | random legal cards |
| `heuristic` | a rule-based player |
| `ts[:simulations]` | the original app's MCTS bot, run in its own TypeScript code through Node |
| `ckpt.pt` | a network, playing its most likely move |
| `ckpt.pt:sample` | a network, sampling its moves |
| `ckpt.pt:search[:k=..,pool=..,z=..]` | a network with the search |
| `A+B` | a team of two different players |

The search costs about 30,000 network evaluations per move, so a match where both sides search
plays a few hundred deals per hour.

To check the Python simulator against the TypeScript engine:

```bash
npx tsx bridge/gen_games.ts 3000 > games.jsonl
python scripts/check_rules.py games.jsonl
```

## How it works

**Simulator** (`becaccino/venv.py`). Thousands of hands advance in lockstep as PyTorch tensors.
Its rules were checked card for card against the app's engine on 3,000 random hands: turn order,
legal moves, trick winners, thirds of a point, the last-trick bonus and rounding.

**What the agent sees** (`becaccino/features.py`). Only public information and its own hand:
- for each of the 40 cards: whether it is in hand, legal or unseen, who played it, and in which
  trick and position;
- the lead suit, known voids, the words said, the score, and who chose the briscola.

Seats are relative to the player, and the deck is rotated so the briscola is always the same
suit. The network never has to learn the same thing four times.

**Training** (`becaccino/train.py`). PPO in pure self-play: one residual MLP (2.4 M parameters)
plays all four seats.
- The **critic sees all four hands** during training. It is not used in play, and it makes the
  learning signal much less noisy.
- The reward is the hand-point difference between the teams, paid trick by trick.
- An auxiliary head predicts **who holds each unseen card**.
- The briscola choice and the call words are learned by the same network.
- *Busso* is taught as a **habit, not a rule**: a player who says it without the 2 or 3, or a partner who
  ignores it, pays a small cost on that decision. The bots still break the habit when their cards
  make that worth more.

**Search** (`becaccino/search.py`). At each card:
1. Sample 2,048 deals of the unseen cards that fit the known voids (a volo counts as one), guided
   by the network's card guesses.
2. Weight each deal by how likely the network was to play the cards and say the words seen so
   far, and keep 128.
3. For each legal card, play the hand to the end in all 128 deals, with the network in every seat.
4. Change the network's card only if another card is better by two standard errors.

Step 4 matters. Without the test, the search played *worse*: averaging over sampled deals
overrates cards that only work when you know where everything is.

## Limits

- **Truthful words only.** The bots have never seen a bluff. A false *volo* or *striscio* from a
  human misleads them, and the search then falls back to the network's card.
- **Hand points, not match points.** The agent maximises the point difference of the current hand.
  It plays the same at 28–30 as at 0–0.
- **No maraffa bonus**, because the original engine has none.
- **Measured only against bots.** It has never played humans, and its strength against people is
  unmeasured. The search reads the others' cards as if they played like the network, which may
  mislead it against players with different habits.

## Repository layout

| Path | Contents |
|---|---|
| `becaccino/` | simulator, networks, training, search, evaluation, terminal game |
| `web/` | the local web UI and the browser version of the network |
| `app/` | a copy of the parts of the original app this project uses: engine, MCTS bot, game screens, styles, card images |
| `bridge/` | Node scripts that run the app's engine and bot for the Python side |
| `scripts/` | browser export and its check, rule check |
| `EXPERIMENTS.md` | every experiment with its command and result |

## Credits and license

The game engine, the MCTS bot, the screens and the card images in `app/` come from the
BecaccinoPWA app. This project uses a copy of them, which can be changed here freely.

Licensed under **CC BY-NC 4.0** (Attribution-NonCommercial). See [`LICENSE`](LICENSE).
