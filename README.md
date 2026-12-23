<p align="center"><img src="app/public/icons/logo.png" alt="RL-becaccino logo: a winking robot holding four Italian cards" width="180"></p>

<h1 align="center">RL-becaccino</h1>

A reinforcement-learning agent for **Becaccino / Maraffone**, the Italian four-player trick-taking
card game, trained from scratch by self-play. It comes with:

- a decision-time **search** that can correct the network's card in the middle of a hand;
- a **web UI** to play against the bots, all in the browser
  ([try it online](https://danielemorotti.github.io/RL-becaccino/)): the network runs from a 2.3 MB
  file, and each bot can be set to the network, to the original app's MCTS bot or, with a small
  local server, to the network plus the search;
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
- **Strength.** It beats the original app's MCTS bot by **+1.6 points per hand** (out of 11), winning
  about 79% of matches to 31. It beats a rule-based player by +2.1 points per hand.
- **Card reading.** An extra network output guesses who holds every unseen card. The search uses
  these guesses to sample likely deals.

## Results

All numbers come from **duplicate deals**. Every deal is played twice with the same cards, once
with each side holding them, so most of the card luck cancels. *Margin* is the hand points won
minus the hand points lost, per hand (a hand is worth 11 points). The ± is a 95% interval, that
is 1.96 standard errors of the mean over the deals.

| Match-up | Margin per hand | Deals |
|---|---|---|
| **K2** (default network) vs the app's MCTS bot, 500 simulations | **+1.57 ± 0.20** (79% of matches) | 300 |
| L1 vs the app's MCTS bot (same 300 deals) | +1.77 ± 0.21 (82% of matches) | 300 |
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

**Weights.** They are on Hugging Face at [danmor/rl-becaccino](https://huggingface.co/danmor/rl-becaccino):

| File | What it is | Size |
|---|---|---|
| `becaccino_k2.safetensors` | K2, the default network: the policy, and the critic used in training | 19 MB |
| `becaccino_k2_int8.safetensors` | the policy in int8, for the browser | 2.3 MB |

Int8 costs nothing measurable: against the full-precision network it scores +0.000 ± 0.005 points per hand over
32,000 duplicate deals (Q1 in [`EXPERIMENTS.md`](EXPERIMENTS.md)).

There is nothing to do by hand. The Python commands download the first file into `weights/` when they need
it and it is not there; the web UI downloads the second and keeps it in the browser. Each first download also
requests the small `config.json`, which is how Hugging Face counts downloads.

## Play

### Web UI

```bash
npm run ui
# open http://localhost:3001
```

Everything runs in the browser. The bots have a level, chosen on the start page or, for each bot, from
**Info → Livello bot**:
- **Normale** (default): the network, which answers instantly.
- **Facile**: the original app's MCTS bot, which the network beats by about 1.6 points per hand.
- **Ricerca** (optional, local only): the network plus the search, about half a second per move. It
  appears when the search server is running; start it in a second terminal, then reload the page:

  ```bash
  python -m becaccino.serve
  ```

  It is slower and not always stronger: the search helps against bots like itself, not against other
  players (see [Results](#results)).

The network's bots say a word on about 1 lead in 4, and read everyone's words, yours too. After your
*busso*, a partner whose 2 or 3 would win the trick plays it about 9 times in 10.

**Online version.** `docs/` is the same app as a static page, without the Ricerca level. It is published with
GitHub Pages (Settings → Pages → deploy from the `docs/` folder of `main`). After a change to the app:

```bash
npm run typecheck
npm run build-ui      # rebuilds docs/, to be committed
```

### Terminal

```bash
python -m becaccino.play                  # you are South; partner and opponents are the bot
python -m becaccino.play --search         # bots use the search (slower)
python -m becaccino.play --hint           # show the bot's choice for your seat
python -m becaccino.play --words few      # bots speak less: many | normal | few
python -m becaccino.play --ckpt runs/<run>/latest.pt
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
- **Start from the published network:** `--init weights/becaccino_k2.safetensors --calls`.

To play against your own network in the web UI, export it. `web/weights.safetensors`, when present, takes the
place of the published network in `npm run ui`:

```bash
python scripts/export_web.py runs/<run>/latest.pt         # writes web/weights.safetensors
python scripts/check_web_export.py runs/<run>/latest.pt   # browser code vs Python, card by card
```

To publish a network, `python scripts/export_weights.py CKPT --name NAME` writes its two files to `weights/`.
Always use a new name, and set it in `becaccino/paths.py` and `web/LocalAgentApp.tsx`: computers and browsers
keep the file they already have.

## Evaluation

```bash
python -m becaccino.evaluate --x weights/becaccino_k2.safetensors --y heuristic --deals 8000
python -m becaccino.evaluate --x weights/becaccino_k2.safetensors --y ts:500 --deals 300 --chunk 60
python -m becaccino.evaluate --x weights/becaccino_k2.safetensors:search --y weights/becaccino_k2.safetensors --deals 200 --chunk 50
```

Agent specs:

| Spec | Agent |
|---|---|
| `random` | random legal cards |
| `heuristic` | a rule-based player |
| `ts[:simulations]` | the original app's MCTS bot, run in its own TypeScript code through Node |
| `NET` | a network (`.safetensors` or `.pt` file), playing its most likely move |
| `NET:sample` | a network, sampling its moves |
| `NET:search[:k=..,pool=..,z=..]` | a network with the search |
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

**Training** (`becaccino/train.py`, `rollout.py`, `busso.py`). PPO in pure self-play: one residual MLP (2.4 M parameters)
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
| `becaccino/` | simulator (`venv.py`), networks, training, search, evaluation, terminal game, search server |
| `becaccino/experiments/` | tools of finished experiments, not needed to train or play |
| `web/` | the web UI, local and online, and the browser version of the network |
| `app/` | a copy of the parts of the original app this project uses: engine, MCTS bot, game screens, styles, card images |
| `docs/` | the online version, built from `web/` and `app/` |
| `bridge/` | Node scripts that run the app's engine and bot for the Python side |
| `scripts/` | exports for the browser and for Hugging Face, checks of the browser network and of the rules |
| `EXPERIMENTS.md` | every experiment with its command and result |

## References

The training and the search are our own implementation of published ideas; no code was copied from these works.

- **PPO**, the training algorithm: Schulman et al., [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347), 2017.
- **GAE**, how each decision gets its share of the result: Schulman et al., [*High-Dimensional Continuous Control Using Generalized Advantage Estimation*](https://arxiv.org/abs/1506.02438), 2015.
- **A critic that sees all hands** during training only: Li et al., [*Suphx: Mastering Mahjong with Deep Reinforcement Learning*](https://arxiv.org/abs/2003.13590), 2020, and Yang et al., [*PerfectDou: Dominating DouDizhu with Perfect Information Distillation*](https://arxiv.org/abs/2203.16406), 2022.
- **Weighting the possible deals by how the others played**, in the search: Rebstock et al., [*Policy Based Inference in Trick-Taking Card Games*](https://arxiv.org/abs/1905.10911) (Skat), 2019.
- **Searching on top of a fixed policy** and changing its move only when another is clearly better: Lerer et al., [*Improving Policies via Search in Cooperative Partially Observable Games*](https://arxiv.org/abs/1912.02318) (Hanabi), 2019.
- **Learning from the search** (experiment B4, no gain here): Anthony et al., [*Thinking Fast and Slow with Deep Learning and Tree Search*](https://arxiv.org/abs/1705.08439), 2017, and Silver et al., [*Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm*](https://arxiv.org/abs/1712.01815), 2017.
- **The meaning of the words**: the [Beccaccino page of pagat.com](https://www.pagat.com/tressette/beccaccino.html).

## Credits and license

- **Libraries:** [PyTorch](https://pytorch.org) and [NumPy](https://numpy.org) (BSD), [safetensors](https://github.com/huggingface/safetensors) (Apache 2.0), [React](https://react.dev), [Vite](https://vite.dev), [Tailwind CSS](https://tailwindcss.com) and [Sonner](https://sonner.emilkowal.ski) (MIT), [Lucide](https://lucide.dev) icons (ISC). Each keeps its own license.
- **Game app:** the engine, the MCTS bot, the game screens and the card images in `app/` are adapted from [BecaccinoPWA](https://github.com/DanieleMorotti/BecaccinoPWA), an earlier project by the same author.

Code and weights are licensed under **CC BY-NC 4.0** (Attribution-NonCommercial). See [`LICENSE`](LICENSE).
