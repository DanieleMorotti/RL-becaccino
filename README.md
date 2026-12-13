# RL-becaccino

A self-play reinforcement-learning agent for Becaccino / Maraffone, plus an optional
decision-time search on top of it. Training and evaluation are Python (PyTorch); `web/` is a local
version of the game UI that plays against the trained network.

`app/` is a copy of the parts of the BecaccinoPWA app that this project uses: the game engine, the
app's bot (MCTS), the local game screens, the stylesheet and the card images. It is a copy, not a
link, so it can be changed here freely; it was taken from the app as it was when this project
started.

## Results

All numbers are on **duplicate deals**: every deal is played twice with the same cards, once with
each side holding them, so card luck mostly cancels. "Margin" is hand points won minus hand points
lost (a hand is worth 11), with a 95% interval.

| Match-up | Margin per hand | Matches to 31 won | Deals |
|---|---|---|---|
| Network vs the app's TS bot (500 iterations) | +1.28 ± 0.21 | 72% | 300 |
| Network + search vs the app's TS bot | +1.30 ± 0.26 | 74% | 200 |
| Network + search without opponent modelling (`beta=0`) vs the app's TS bot | +1.62 ± 0.27 | 79% | 200 |
| Network + search vs network | +0.74 ± 0.19 | 64% | 200 |
| Network vs rule-based heuristic | +2.00 ± 0.04 | 85% | 8000 |
| Network vs itself at iteration 500 | +0.22 ± 0.03 | 55% | 8000 |
| Network vs itself at iteration 1000 | +0.05 ± 0.03 | 51% | 8000 |

"Network" is E1 (`runs/v2/ckpt_01200.pt`) playing its most likely move, with no search. Match win
rates are bootstrapped from the hands played.

**E4** (`runs/v4_long/ckpt_03200.pt`) is the same recipe and size as E1, trained on about three
times as many hands. Head to head it beats E1 by **+0.15 ± 0.015** points per hand (32,000
duplicate deals) and the heuristic by +2.07 (E1 +2.01 on the same deals); it is just as fast.

**C1** (`runs/c1_calls/ckpt_03200.pt`) is E4's recipe, trained from scratch with the call words
(busso, volo, striscio, truthful). Against E4 it is +0.014 ± 0.008 with the network alone and
+0.04 ± 0.065 with search on both sides (2,000 deals); its own words are worth +0.039 ± 0.006
against the same network kept silent.

The default network of the UI and the terminal is now **L1** (`runs/l1_long/ckpt_07200.pt`): C1's
recipe from scratch with twice the hands (59 M, about 12 hours). It beats C1 by
**+0.126 ± 0.015** with the network alone (32,000 duplicate deals), and C1 continued for 1,200
more iterations by +0.087 ± 0.015. With search on both sides the gap almost vanishes
(+0.03 ± 0.065 over 2,000 deals): the search makes up for most of the weaker network. The table
above has not been re-measured with E4, C1 or L1.

Two things to read from this:
- The network alone beats the app's bot clearly, and it answers instantly (one forward pass of
  a 2.2 M-parameter MLP).
- Search beats the network head to head, but **that gain does not carry over against the TS bot**.
  The search assumes everyone at the table plays like the network; that is exactly true against
  itself and wrong against a different player. Turning off the part that infers hidden cards from
  how the others played (`beta=0`) looks better against the TS bot, but at 200 deals the
  difference from the default (+0.32) is within noise. See "Limits".

The network was trained for 1200 iterations (9.8 M self-play hands). `EXPERIMENTS.md` has the
full log of what was tried and measured.

## Play in the web UI

`web/` is a local-only version of the game against the bots. It uses the app's screens, engine and
card images copied in `app/`, and replaces the MCTS bot with the trained agent (no Firebase). By default the bots are the network plus the
decision-time search, served by a local Python process that the UI's dev server starts and stops
by itself (about 0.4 s per move on 2 CPU threads); if it cannot start, the UI falls back to the
network alone, running in the browser.

```bash
# Node 20 or newer; the Python environment must exist (see Setup)
npm run ui
# open http://localhost:3001
#   ?bot=rl         network alone in the browser
#   ?bot=mcts       the app's original bot
# RL_CKPT picks another checkpoint, RL_PYTHON another Python interpreter (default: the .venv)
#   macOS / Linux:        RL_CKPT=runs/<run>/latest.pt npm run ui
#   Windows PowerShell:   $env:RL_CKPT="runs/<run>/latest.pt"; npm run ui
```

The "Bot" button (bottom left) sets how each bot plays: network alone or network + search, and the
search settings (`k` deals played out, `pool` deals weighted, `z` confidence needed to override the
network). "Normale" is the tested setting; the others are not measured yet.

With a network trained with call words (`--calls`), the bots say busso, volo or striscio when they
lead, always truthfully, and read everyone's words, yours too; the word shows on the led card.
"Parole" in the same panel sets how often each bot speaks, with a bias on "no call" (no
retraining). With L1: "Tante" is the network as trained (71% of leads), "Normali" (default, 42%)
and "Poche" (22%, only its most confident words) play as strongly within the measure (−0.005 and
−0.007 ± 0.011 points per hand). The terminal game (`becaccino.play`) has the same words and levels (`--words many | normal | few`).
The bots take your volo and striscio as true: a false one misleads them, and the search falls back
to the network's card when no deal fits what was said.

The server receives only what the bot to move can see (its hand, the briscola, who chose it, the
cards and words played this hand). The weights for the browser (`web/becaccino-rl.bin`, about 2.3 MB) are not
versioned: export them from a trained checkpoint, and verify them against the Python network:

```bash
python scripts/export_web.py runs/l1_long/ckpt_07200.pt
python scripts/check_web_export.py runs/l1_long/ckpt_07200.pt 300   # browser code vs Python, card by card (and call by call)
```

The export stores the weights as int8 with one scale per row, half the size of float16 with no
measurable change in play (EXPERIMENTS Q1); about 1% of the cards and calls differ from the
full-precision network, all of them choices the rounding tips one way or the other.
`--fp16` writes the older float16 file (`export_web.py <ckpt> <out> --fp16`), which the browser
also reads.

## Setup

Python 3.10 or newer and Node 20 or newer. The environment must be called `.venv`, in the project
root, for `npm run ui` to find it (or point `RL_PYTHON` to another interpreter).

```bash
python -m venv .venv
# activate it: macOS / Linux  source .venv/bin/activate
#              Windows        .venv\Scripts\activate
pip install -r requirements.txt   # for an NVIDIA GPU, install torch first as shown on pytorch.org
npm install   # web UI, and the bridge to the app's TypeScript bot and engine
```

The commands below assume the environment is active.

Trained weights are not versioned. To play, put the network at `runs/l1_long/ckpt_07200.pt` (the
UI's default; `RL_CKPT` picks another checkpoint) and its browser export in `web/becaccino-rl.bin`
(or rebuild it with `scripts/export_web.py`).

## Use

```bash
# play in the terminal: you are South, partner and opponents are the bot
python -m becaccino.play                                     # raw network (C1, with call words)
python -m becaccino.play --search                            # with search, slower
python -m becaccino.play --hint                              # shows the bot's move (and word) for your seat
python -m becaccino.play --words few                         # bots say fewer words (many | normal | few)
python -m becaccino.play --ckpt runs/v4_long/ckpt_03200.pt   # another network (E4: no words)

# train (resumable)
python -m becaccino.train --run v3 --iters 1200
python -m becaccino.train --run v3 --resume runs/v3/latest.pt --iters 1200   # continue exactly
python -m becaccino.train --run calls --iters 1200 --calls   # with call words (busso, volo, striscio)

# evaluate any two agents head to head
python -m becaccino.evaluate --x runs/v4_long/ckpt_03200.pt --y heuristic --deals 8000
python -m becaccino.evaluate --x runs/v4_long/ckpt_03200.pt --y ts:500 --deals 300 --chunk 60
python -m becaccino.evaluate --x runs/v4_long/ckpt_03200.pt:search:k=128,pool=2048 --y runs/v4_long/ckpt_03200.pt --deals 200 --chunk 50
python -m becaccino.evaluate --x runs/v4_long/ckpt_03200.pt+heuristic --y heuristic --deals 8000   # mixed team

# per-card values with all hands visible, for a cheaper search (experiment B3)
python -m becaccino.oracle_q --base runs/v4_long/ckpt_03200.pt --run b3_oracle_q --iters 120

# learning from the search's choices (experiment B4)
python -m becaccino.distill generate --base runs/v4_long/ckpt_03200.pt --out runs/b4_data --hands 512 --seed 1
python -m becaccino.distill train --base runs/v4_long/ckpt_03200.pt --data runs/b4_data --target soft --tau 1

# MLP vs transformer on the same supervised data (experiment E-T1)
python -m becaccino.arch_test gen --base runs/v4_long/ckpt_03200.pt --out runs/et1/data.pt --hands 10000
python -m becaccino.arch_test fit --data runs/et1/data.pt --model tf --d 192 --layers 5

# check the Python simulator against the TypeScript engine
npx tsx bridge/gen_games.ts 3000 > games.jsonl
python scripts/check_rules.py games.jsonl
```

Agent specs for `evaluate`: `random`, `heuristic`, `ts[:iterations]` (the app's bot in `app/`, run
through Node), `ckpt.pt`, `ckpt.pt:sample`, `ckpt.pt:search[:k=..,pool=..,z=..]`, and `A+B` for a team of two
different players (A in seat 0 or 1, B in its partner's seat).

## How it works

**Simulator** (`becaccino/venv.py`). Thousands of hands advance in lockstep as PyTorch tensors
on CPU or GPU (`--device auto|cuda|mps|cpu`, default auto). Rules were checked card for card against
the app's engine (`app/src/lib/becaccinoEngine.ts`) on 3000 random hands: turn order, legal moves, trick winners, thirds
of a point, last-trick bonus, rounding.

**What the agent sees.** Only public information plus its own hand: for each of the 40 cards,
whether it is in hand, legal, unseen, who played it, in which trick and position, whether it won;
plus lead suit, known voids, running score, who chose the briscola. Seats are relative to the
player and the deck is rotated so the briscola is always suit 0, so the network never has to learn
the same thing four times.

**Training** (`becaccino/train.py`). PPO in pure self-play: one network plays all four seats.
- The **critic sees all four hands** during training (it is not used when playing), which makes
  the learning signal far less noisy than a critic limited to one player's view.
- Reward is the hand-point difference between the teams, paid out trick by trick.
- An auxiliary head predicts **who holds each unseen card**. It costs nothing and is what makes
  the search below work.
- The briscola choice is learned too: the network scores the hand under each of the four suits.

**Search** (`becaccino/search.py`). At each decision:
1. sample 2048 possible deals of the unseen cards, consistent with known voids, guided by the
   network's own card-location guesses;
2. weight each by how likely the network would have played the cards actually seen so far, and
   resample 128;
3. for each legal card, play the hand to the end in all 128 deals with the network playing every seat;
4. switch away from the network's own choice only when another card is better by two standard errors.

Step 4 matters: without the significance test the search made the agent *worse*, because averaging
over sampled deals overrates cards that only work when you know where everything is.

## Limits and assumptions

- **Calls only truthful.** The calls network (`--calls`) says busso, volo and striscio and reads
  them, but only as truthful signals: volo is the last card of its suit, striscio leaves another
  card of that suit below the ace. It has never seen a bluff. The engine does not enforce the
  words, so a human can say a false one.
- **Hand points, not match points.** The agent maximises the expected point difference of the
  current hand. It does not play differently at 28-30 than at 0-0.
- **No maraffa bonus**, because the engine has none.
- **Trained only against itself.** It has never met a human. Next to a partner other than itself
  (another network, the rule-based player) it loses at most about 0.07 points per hand to
  coordination, so it does not lean on private conventions much; partners who use call words are
  not covered.
- **Search is tuned to the network's own style.** It reads the other players' cards as if they
  chose them the way the network would, and plays hands out the same way. Against a player with
  different habits (the TS bot, a human) those inferences can mislead; so far search has only
  been shown to help against the network itself.
- Strength against people is unmeasured. The only outside reference is the app's bot.
