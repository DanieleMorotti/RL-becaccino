# Becaccino RL: experiment log

Each entry gives what was run, the exact command or script, and the result, so it can be repeated. Add new entries at the bottom. All paths are relative to the project root; commands use the Python of the virtual environment described in `README.md`.

## Evaluation protocol (shared by all entries)

- **Duplicate deals:** every deal is played twice with the same cards and the same briscola chooser, once with each side holding them (`becaccino/arena.py`). Card luck mostly cancels, so a few hundred deals already separate two agents.
- **Main metric:** margin per hand = hand points won minus hand points lost by agent X (a hand is worth 11 points), reported as mean ± 1.96 standard errors over deals. A margin of +1.0 means 6.0 against 5.0 points per hand.
- **Match win rate:** matches to 31 points, bootstrapped from the hands played (`arena.match_win_rate`). It is a reading aid, not an independent measurement.
- **Reference opponents:**
  - `heuristic`: a rule-based player (`becaccino/agents.py`), fast enough for thousands of deals. Against random play it scores +3.94 ± 0.08.
  - `ts:500`: the app's MCTS bot (`app/src/lib/bot`, 500 simulations per move, with its own call words between partners), run in its real TypeScript code through `bridge/bot_server.ts`. Slow, so a few hundred deals per comparison. Against `heuristic` it is roughly level (heuristic −0.35 ± 0.86 on only 20 deals).
  - earlier checkpoints of the same run, to measure progress within a run.
- **Command:** `python -m becaccino.evaluate --x SPEC --y SPEC --deals N [--chunk C] [--seed S]`. Agent specs are listed in `README.md`.
- **What is published:** the last network, K2 (`README.md`). The other checkpoints, and the one-off scripts named under `runs/`, are not in the repository; the commands below retrain them.
- **Caveat:** there is no human benchmark. All strength claims are relative to the opponents above.

## Game and simulator

| Item | Choice | Where |
|---|---|---|
| Rules | 40 cards, 4 players in 2 teams, chooser names the briscola and leads, follow suit if able, last trick +1 point, 11 points per hand, no maraffa bonus | same as `app/src/lib/becaccinoEngine.ts` |
| Simulator | all hands of a batch advance in lockstep as PyTorch tensors; the deck is rotated so the briscola is always suit 0 | `becaccino/venv.py` |
| Rule check | 3000 random hands played by the TypeScript engine and replayed in the simulator: turn order, legal cards, trick winners, thirds of a point and hand points identical | `bridge/gen_games.ts`, `scripts/check_rules.py` |
| Call words | busso, volo and striscio, said when leading and heard by everyone; volo and striscio only when true. Modelled from C1 on: earlier networks neither say nor hear them | `becaccino/venv.py` |
| Not modelled | match score: the agent maximises the point difference of the current hand only | — |

## Experiments

### E1 — PPO self-play with an all-hands critic (`runs/v2`) — the first reference network

- **Observation** (1091 values, own hand and public history only): 26 features for each of the 40 cards (in hand, legal, unseen, who played it, trick and position, won the trick, on the table, currently winning, share of higher unseen cards of the suit) plus 51 global ones (lead suit, position, trick number, chooser, known voids, running points, cards left per suit). Seats are relative to the player.
- **Model** (`becaccino/nets.py`): residual MLP, 512 wide, 3 blocks, 2.2M parameters. Heads: card (40), briscola (one score per candidate suit, each evaluated in its own rotated frame), and an auxiliary head that predicts which other player holds each unseen card.
- **Critic:** same trunk, but it also sees the three hidden hands. Used in training only.
- **Training** (`python -m becaccino.train --run v2 --iters 1200`):
  - one network plays all four seats; 8192 hands per iteration, 9.8M hands in total.
  - PPO, 2 epochs, minibatch 16384, clip 0.2, learning rate 3e-4 → 3e-5, entropy bonus 0.02 → 0.003, GAE λ 0.8 with no discounting.
  - reward: point difference between the teams, paid trick by trick, with the rounding to whole points added at the end of the hand.
  - forced moves (one legal card) are excluded from the policy loss; hidden-hand loss weight 0.3; briscola loss weight 0.1.
- **Margin against `heuristic` during training** (4000 deals each, ± 0.06):

| Iteration | 1 | 25 | 50 | 100 | 200 | 300 | 500 | 800 | 1000 | 1200 |
|---|---|---|---|---|---|---|---|---|---|---|
| Margin | −3.57 | +1.14 | +1.41 | +1.62 | +1.75 | +1.81 | +1.87 | +1.95 | +2.03 | +2.03 |

- **Checkpoint against checkpoint** (4000–8000 deals): 200 vs 100 +0.29 ± 0.05; 300 vs 200 +0.14 ± 0.05; 500 vs 400 +0.07 ± 0.04; 1200 vs 500 +0.22 ± 0.03; 1200 vs 1000 +0.05 ± 0.03.
- **Against the MCTS bot `ts:500`:**

| Checkpoint | Margin | Matches to 31 won | Deals |
|---|---|---|---|
| iteration 100 | +0.70 ± 0.33 | — | 120 |
| iteration 500 | +1.33 ± 0.20 | — | 240 |
| iteration 1200 | +1.28 ± 0.21 | 72% | 300 |

- **Final checkpoint against `heuristic`:** +2.00 ± 0.04 over 8000 deals, 85% of matches.
- **Hidden-hand head:** an otherwise identical run without it reached +1.57 at iteration 100 against +1.62 with it (± 0.06 each). No cost to the policy; the search in S1 depends on it.
- **Mixed precision** gave no speed-up and was not used.

**Conclusion:** the plain network beats the MCTS bot by about 1.3 points per hand. Against its own earlier versions it kept improving to the end (1200 vs 500 +0.22). Against the MCTS bot the two checkpoints are level (+1.33 → +1.28), but with ± 0.2 on a few hundred deals a gain of that size could not be seen there either way, so this does not show that the later progress is specific to its own style. The curve is flat over the last 200 iterations, but the learning rate is close to its floor there, so this does not separate "the method is exhausted" from "the schedule ended".

### S1 — Decision-time search on top of E1 (`becaccino/search.py`) — beats the network itself, no gain shown against the MCTS bot

**Method:** at each decision, sample deals of the unseen cards that respect the known voids; weight each by the probability that the network would have played the cards seen so far (exponent `beta`); resample K of them; for each legal card play the hand out in all K deals with the network in every seat; play another card than the network's own only if it is better by `z` standard errors on the paired difference.

**Development, on an early checkpoint (iteration 100), search against the same network without search:**

| Variant | Margin | Changed moves |
|---|---|---|
| critic value one card ahead, K = 32 | −0.40 ± 0.19 | — |
| play-outs, K = 32, best average wins | −0.56 ± 0.28 | 48% |
| same with `beta` 0.5 | −0.69 ± 0.28 | 48% |
| play-outs + paired test (`z` 2), K = 256 | +0.44 ± 0.27 | — |
| + deals proposed from the hidden-hand head, 2048 sampled → 128 kept | +0.96 ± 0.30 | 11.6% |

- **Diagnostics with the true hidden hands** (not a playable agent): play-outs +3.06 ± 0.21, so the machinery is right; critic one card ahead +0.19 ± 0.26, so the critic is too noisy to rank cards.
- **Why the first versions lost:** with K = 32 only 4–6 sampled deals carried real weight, and the best average over a handful of deals overrates cards that only work in those deals.
- **Effective sample size** out of 128, middle of the hand: 4–18 with uniform proposals, 6–26 with proposals from the hidden-hand head; with 2048 → 128 resampling about 90.

**Final network (iteration 1200), K = 128 from 2048, `z` 2:**

| Match-up | Margin | Matches to 31 won | Changed moves | Deals |
|---|---|---|---|---|
| search vs network | +0.74 ± 0.19 | 64% | 8.3% | 200 |
| search vs `ts:500` | +1.30 ± 0.26 | 74% | 8.5% | 200 |
| search with `beta` 0 vs `ts:500` (same deals) | +1.62 ± 0.27 | 79% | 7.5% | 200 |
| network vs `ts:500` (from E1) | +1.28 ± 0.21 | 72% | — | 300 |

Commands: `python -m becaccino.evaluate --x runs/v2/ckpt_01200.pt:search:k=128,pool=2048 --y runs/v2/ckpt_01200.pt --deals 200 --chunk 50`; against the MCTS bot `--y ts:500 --seed 777`, and `beta=0` added to the search options.

**Conclusion:** a one-move look-ahead finds better cards than the network in about 8% of its decisions, so the network is not yet playing as well as it could. But the gain is tied to the assumption that every player behaves like the network: against the MCTS bot the default search is no better than the network alone. Dropping the inference from the others' play (`beta` 0) looks better there, but +0.32 at 200 deals is within noise. Search is kept as an option of the Python tools; it is not in the web UI.

### W1 — Network in the browser (`web/`)

- **Export** (`scripts/export_web.py`): trunk, card head and briscola head as float16, 4.3 MB; the hidden-hand head is left out.
- **Runtime** (`web/rlBot.ts`): the observation encoder and the forward pass in plain TypeScript, a few milliseconds per move, no search.
- **Check against Python** (`scripts/check_web_export.py`, positions reached by sampling from the policy): 9025 decisions over 300 hands, 1 different card (a near-tie from the float16 rounding); a second run of 3021 decisions, 0 different.
- **Check through the real engine:** six full matches to 31 played with the app's engine (`app/src/lib/becaccinoEngine.ts`), network pair against MCTS pair: 5 wins, 197–166 points.
- **UI:** `web/` is a local-only version of the app's game against bots. It imports the app's screens, engine and assets unchanged and routes the bots' decisions to the network (`?bot=mcts` for the original bot).

**Conclusion:** the web bot plays the same cards as the Python network. The weights file is not versioned.

### E2 — Quarter-size policy (`runs/e2_small`) — slightly weaker than E1 head to head, level against the MCTS bot

- **Change from E1:** policy 256 wide, 2 blocks (0.59M parameters instead of 2.2M). The critic stays at 512 × 3, so only the policy size differs. Same number of hands and same schedule.
- **Command:** `python -m becaccino.train --run e2_small --iters 1200 --width 256 --blocks 2 --critic-width 512 --critic-blocks 3`. The run was stopped at iteration 600 and continued with `--resume runs/e2_small/ckpt_00600.pt`; checkpoints hold the optimizer state, so the continuation is exact.
- **Margin against `heuristic` during training** (4000 deals each, ± 0.06):

| Iteration | 25 | 50 | 100 | 200 | 300 | 500 | 800 | 1000 | 1200 |
|---|---|---|---|---|---|---|---|---|---|
| E2 (256 × 2) | +1.02 | +1.35 | +1.53 | +1.71 | +1.79 | +1.83 | +1.93 | +1.93 | +1.94 |
| E1 (512 × 3) | +1.14 | +1.41 | +1.62 | +1.75 | +1.81 | +1.87 | +1.95 | +2.03 | +2.03 |

- **Final comparisons** (8000 duplicate deals unless noted, `--seed 4242`):

| Match-up | E2 | E1 |
|---|---|---|
| E2 vs E1, both at iteration 600 | −0.11 ± 0.03 | — |
| E2 vs E1, both at iteration 1200 | −0.13 ± 0.03 (48% of matches) | — |
| iteration 1200 vs `heuristic` | +1.91 ± 0.04 | +2.00 ± 0.04 |
| iteration 1200 vs own iteration 600 | +0.15 ± 0.03 | +0.16 ± 0.03 |
| iteration 1200 vs `ts:500` (300 deals, `--seed 777`, same deals for both) | +1.45 ± 0.20 (74%) | +1.28 ± 0.21 (72%) |

- **Cost:** computing time per iteration is about 30% lower than E1, not 75%: simulating the hands and the critic do not shrink with the policy.

**Conclusion:** a policy four times smaller loses 0.13 points per hand against E1 and scores 0.09 less against the heuristic, and the gap is the same at half and at full training, so more hands at this schedule were not closing it. Against the MCTS bot no difference is visible at 300 deals. Size has a small but real effect in self-play terms; with only 30% of the training cost saved, 512 × 3 stays the working size.

### E3 — Slower learning-rate decay (`runs/e3_lr`) — no difference from E1

- **Change from E1:** the learning rate decays from 3e-4 to 1.5e-4 instead of 3e-5. Everything else is the same.
- **Command:** `python -m becaccino.train --run e3_lr --iters 1200 --lr-final 1.5e-4`
- **Margin against `heuristic` during training** (4000 deals each, ± 0.06):

| Iteration | 100 | 200 | 300 | 500 | 800 | 1000 | 1200 |
|---|---|---|---|---|---|---|---|
| E3 | +1.60 | +1.77 | +1.83 | +1.88 | +1.93 | +1.97 | +1.96 |
| E1 | +1.62 | +1.75 | +1.81 | +1.87 | +1.95 | +2.03 | +2.03 |

- **Final comparisons** (8000 duplicate deals unless noted, `--seed 4242`):

| Match-up | E3 | E1 |
|---|---|---|
| E3 vs E1, both at iteration 600 | −0.03 ± 0.03 | — |
| E3 vs E1, both at iteration 1200 | −0.03 ± 0.03 (50% of matches) | — |
| iteration 1200 vs `heuristic` | +1.95 ± 0.04 | +2.00 ± 0.04 |
| iteration 1200 vs own iteration 1000 | +0.03 ± 0.03 | +0.05 ± 0.03 |
| iteration 1200 vs `ts:500` (300 deals, `--seed 777`, same deals for both) | +1.52 ± 0.22 (76%) | +1.28 ± 0.21 (72%) |

**Conclusion:** keeping the learning rate five times higher at the end changes nothing: the two networks are level head to head at half and at full training, and both curves flatten in the same place. The plateau of E1 is not an effect of the learning rate reaching its floor. The entropy bonus still decays to the same value in both runs and was not varied. With this method, about 10M hands get what there is to get; further progress has to come from a different training signal, not from a longer or differently scheduled run.

### B1 — Look-ahead on the real deal as an extra training loss (`runs/b1_lookahead`) — worse than E1

**Idea:** S1 shows that one move of look-ahead finds better cards than the network. In self-play the real deal is known, and it is one fair draw from the deals the player could be facing. So at a sample of decisions every legal card is played out on the real deal, with the network's preferred card in every seat afterwards (`lookahead_values` in `becaccino/train.py`). Averaged over many hands these results are the quantity the search estimates from sampled deals. The network itself still sees only its own cards.

- **Check of the values:** a player that picks the best such card on the real deal (it sees the hidden hands, so it is a diagnostic, not a player) beats E1 by +3.16 ± 0.12 over 500 deals, in line with the same diagnostic in S1.
- **Cost:** look-ahead at 4 decisions per hand adds about 70% to the time of an iteration. Each of those decisions is judged on one deal, where the search uses 128.
- **Training:** E1's final network, fine-tuned for 300 iterations with the PPO loss plus the expected look-ahead result of the policy over the legal cards, differentiated directly. Constant learning rate 1e-4, entropy bonus 0.003.
- **Command:** `python -m becaccino.train --run b1_lookahead --iters 300 --cf 4 --init runs/v2/ckpt_01200.pt --eval-vs runs/v2/ckpt_01200.pt --lr 1e-4 --lr-final 1e-4 --ent 0.003 --ent-final 0.003`
- **Control (`runs/b1_control`):** the same command without `--cf`, 150 iterations.
- **Margin against E1's final network during the fine-tune** (4000 deals each, ± 0.04):

| Iteration | 1 | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|---|
| B1, with look-ahead | −0.03 | −0.06 | −0.13 | −0.14 | −0.11 | −0.13 | −0.16 |
| control, without | −0.02 | −0.06 | −0.05 | −0.02 | — | — | — |

- **Against `heuristic`:** B1 between +1.87 and +1.98 after iteration 25; control between +1.99 and +2.02 (E1 +2.03 on the same deals).
- **Cards on fresh hands, judged by the look-ahead itself** (96k decisions of E1's self-play, result of the network's card minus result of E1's card): B1 at iteration 100 −0.009 ± 0.005 points per decision; E3's final network, as a reference of equal strength, −0.009 ± 0.005. On the hands of each update B1's policy had gained +0.025 per decision.

**Conclusion:** the look-ahead values are right, but used as an extra loss they made the network about 0.1 points per hand worse, with no recovery in 300 iterations; restarting from the checkpoint accounts for at most 0.05 of that. The updates followed the results of single deals: better on the hands just played, no better on fresh ones. A changed card is worth about half a point on average, and the result of one deal varies by about two, so a label from a single deal needs far more averaging than this setup gives it.

### M1 — Playing with a partner other than itself — no meaningful dependence on its own conventions

**Question:** one network plays all four seats in training, so it could rely on habits that only its own partner shares. That would make it weaker next to any other partner, a person included.

**Method:** a team of two different players (`A+B` in the agent specs, `becaccino/agents.py: PairAgent`) plays against each of the two pure teams. If the players combine without friction, the mixed team lands halfway between them: its margin against A + A and against B + B add up to zero. The penalty is how far below halfway it lands, −(margin vs A + A + margin vs B + B) / 2. Each mixed team played in both seat orders, 8000 duplicate deals per match, `--seed 4242`. A = E1's final network.

| Partner B | E1 + E1 vs B + B | Mixed vs E1 + E1 | Mixed vs B + B | Penalty |
|---|---|---|---|---|
| E3, final (same start as E1, different schedule) | +0.06 | −0.03 | +0.03 | 0.00 |
| E2, final (smaller network, different start) | +0.16 | −0.09 | +0.07 | +0.01 |
| E1 at iteration 100 | +0.66 | −0.39 | +0.30 | +0.05 |
| `heuristic` | +1.98 | −1.10 | +0.96 | +0.07 |

Margins ± 0.03 (± 0.04 for `heuristic`); penalties about ± 0.02.

Command pattern: `python -m becaccino.evaluate --x runs/v2/ckpt_01200.pt+heuristic --y heuristic --deals 8000 --seed 4242`.

**Conclusion:** next to another network the penalty is zero within noise. Next to a player of a different style (an early checkpoint, the heuristic) it is 0.05–0.07 points per hand, a few percent of the difference between the players. The network does not lean on private conventions to any meaningful degree, at least with partners that do not use call words. Training against a pool of partners (direction C) has little to recover here; better play in itself matters more.

### B3 — Learned per-card values in place of the search's play-outs (`runs/b3_oracle_q`) — not good enough

**Idea:** S1 is too slow to run on the millions of positions a "learn from the search" loop needs. With the deal known and the network finishing the hand greedily, the result of each card is a fixed number, so a network that sees all hands can learn it by regression without label noise. Inside the search it would replace one play-out per legal card with one forward pass per sampled deal.

- **Model and data** (`becaccino/experiments/oracle_q.py`): trunk of the critic's size (512 × 3), initialised from E1's critic, one output per card; target = result of every legal card on the real deal with E1 finishing the hand (`lookahead_values`), centred over the legal cards. Positions from E1's self-play, 12 per hand, 20% of moves sampled from the policy instead of greedy. 120 iterations, 8.6M positions, 2 epochs each, learning rate 3e-4 → 3e-5.
- **Command:** `python -m becaccino.experiments.oracle_q --base runs/v2/ckpt_01200.pt --run b3_oracle_q --iters 120`
- **Fit on 143k held-out positions:** 19% of the variance between cards explained (still rising slowly at the end). The network's own card is an exact best one in 76% of positions, the predicted best card in 80%; the predicted best card gains +0.12 points per decision over the network's card, the exact best +0.72.
- **In play, choosing the predicted best card on the true deal** (a diagnostic, it sees the hidden hands) vs E1: +1.59 ± 0.05 over 4000 deals. Exact values +3.16 ± 0.12; E1's critic one card ahead +0.19 ± 0.26 (S1).

**Search with the learned values** (`ckpt:qsearch:q=...`) against E1, same deals as S1 (`--deals 200 --chunk 50`, default seed). "Weighting" = 2048 deals weighted by how likely the network makes the others' observed play, 128 resampled (S1). "Uniform" = `beta` 0: deals consistent with the known voids, all equally likely. "Hidden-hand head" = `beta` 0, `trust=1`: deals drawn from the network's prediction of who holds each card, taken as they come.

| Card values | Deals | Margin | Changed moves | Time per decision |
|---|---|---|---|---|
| play-outs (S1) | weighting | +0.74 ± 0.19 | 8.3% | ~360 ms |
| learned | weighting | +0.33 ± 0.22 | 26.8% | ~260 ms |
| play-outs | hidden-hand head | +0.16 ± 0.16 | 6.6% | ~130 ms |
| play-outs | uniform | −0.06 ± 0.16 | 3.8% | ~130 ms |
| learned | hidden-hand head | +0.01 ± 0.09 (800 deals) | 24.5% | ~18 ms |
| learned | uniform | −0.18 ± 0.09 (800 deals) | 17.8% | ~18 ms |

Times on 2 CPU threads. Timing of S1 alone: weighting 241 ms, play-outs 119 ms per decision.

**Conclusion:** the learned values are far better than the critic but keep only about half of what the exact values give, and inside the search they change three times as many cards as the play-outs and keep at most half of the gain. The table also shows where S1's gain comes from: reading the other players' play. Without the weighting, exact play-outs gain nothing (uniform) or little (hidden-hand head), and the weighting is two thirds of the cost. Neither cheap substitute is good enough today, so a cheap version of S1 is not available with these components.

### J1 — How exploitable is E1? A team trained only to beat it (`runs/j1_exploit`) — no weakness found

**Question:** E1 learned by playing itself. If self-play stopped short of good play, a player trained only to beat E1 should find its weaknesses and beat it clearly. The margin such an exploiter reaches is a lower bound on how far E1 is from best play.

- **Set-up** (`train.py --opponent`): in every hand one team is E1's final network, fixed and greedy (as in the web UI); the other team learns by PPO, starting from E1's weights. Teams alternate by hand. Only the learner's decisions are trained; advantages run over its own decisions, with the points of the moves in between credited to its next one.
- **Command:** `python -m becaccino.train --run j1_exploit --iters 600 --init runs/v2/ckpt_01200.pt --opponent runs/v2/ckpt_01200.pt --eval-vs runs/v2/ckpt_01200.pt --lr 2e-4 --lr-final 3e-5 --ent 0.005 --ent-final 0.003`. Paused at iteration 200 to check the code and resumed exactly from `ckpt_00200.pt`.
- **Code check (`runs/j1_check`):** same set-up against E1 at iteration 100, starting from it, constant learning rate 2e-4, 50 iterations: 0.00 → +0.16 ± 0.05 against it. The method does find weaknesses when they are there.
- **Exploiter against E1** (greedy, 4000 duplicate deals each, ± 0.04):

| Iteration | 1 | 50 | 100 | 200 | 300 | 400 | 500 | 550 | 600 |
|---|---|---|---|---|---|---|---|---|---|
| Margin | −0.03 | −0.09 | −0.12 | −0.09 | −0.06 | −0.02 | −0.02 | +0.00 | −0.02 |
| vs `heuristic` | +2.01 | +1.92 | +1.92 | +1.90 | +1.92 | +1.92 | +1.93 | +1.93 | +1.97 |

- **Training margin** (learner sampling its cards vs greedy E1, mean over 50 iterations): −0.11 at the start, −0.15 around iteration 100, −0.07 at 300, −0.02 over the last 50.

**Conclusion:** 600 iterations (4.9M hands) of training aimed only at beating E1 end level with it (−0.02 ± 0.04), after the usual dip from restarting a trained network. The same method gained +0.16 in 50 iterations against a weaker checkpoint. Starting from E1, there is no weakness within reach: E1 is close to a local equilibrium of its own game. This is a lower bound: an exploiter trained from scratch could find a different style that beats it, at the cost of a full training run. The remaining gains are not in patching E1 against itself, but in what the search adds (reading the others' cards, +0.74) and in the parts of the game that are not modelled.

### B4 — Learning the search's choices into the network (`runs/b4_*`) — no gain at this scale

**Idea:** one step of the AlphaZero loop. The search (S1) beats the network by +0.74 per hand; if the network is trained to play what the search plays, it should take over part of that gain at no cost per decision, and the step can be repeated.

- **Data** (`becaccino/experiments/distill.py generate`): E1 plays itself and the search (S1 settings: 2048 deals weighted, 128 played out, z = 2) picks every card that has a choice. Every position is stored with E1's card and the search's card. From the second batch on, also the search's estimate for every legal card: average gain over E1's card in hand points, and its standard error. 84 shards of 64 hands, 157k positions, of which 94k with per-card gains. The search changed 8.5% of the cards. About 8 positions per second.
- **Training** (`distill.py train`): E1's policy fine-tuned from its weights; whole shards held out (5%); then distilled vs E1 greedy over 8000 duplicate deals (`seed 4242`). "Hard": cross-entropy to the search's card. "Soft": cross-entropy to E1's own distribution tilted by the gains, π(a)·exp(gain(a)/τ); "shrunk": each gain multiplied by g²/(g² + se²).

| Target | Positions | Learning rate, epochs | Follows the search's changes (held out) | Agrees with E1 (held out) | vs E1 |
|---|---|---|---|---|---|
| hard | 60k | 5e-5, 4 | 2.5% | 94.9% | −0.01 ± 0.02 |
| hard | 63k | 3e-4, 12 | 9.1% | 88.1% | −0.14 ± 0.03 |
| soft τ 0.5 | 22k | 1e-4, 6 | 4.0% | 97.5% | −0.01 ± 0.02 |
| soft τ 0.5 shrunk | 22k | 1e-4, 6 | 2.8% | 97.8% | −0.01 ± 0.02 |
| soft τ 1 | 22k | 1e-4, 6 | 2.8% | 98.2% | +0.01 ± 0.01 |
| soft τ 1 | 28k / 51k / 93k | 1e-4, 6 | 2.7% / 2.9% / 2.2% | 98.2% / 97.6% / 97.7% | +0.01 / −0.00 / +0.00 (± 0.01) |

- **Fit, soft τ 1:** loss to the target on held-out positions 0.2827 at the start, after training 0.2880 / 0.2878 / 0.2881 with a quarter, half and all of the data. On the training positions (22k run) the distance to the target falls from 0.015 to 0.006 and 10.6% of the changes are followed; on held-out positions it rises from 0.022 to 0.027.

**Conclusion:** the network learns the search's corrections on the positions it is trained on and none of it carries over to new positions, and four times the data shows no trend. With hard labels it is worse: about 5k informative labels against 55k that only repeat E1's card, and the fit breaks E1's own choices (−0.14). The search's gain comes from computation on each position (sampling the hidden hands from the others' play and playing them out), which the network does not pick up from 10⁴–10⁵ examples; AlphaZero-style loops use millions, about 35 hours of generation per million positions at this speed. The search stays at play time (web UI) and the loop is not pursued at this scale.

### E-T1 — Shallow transformer over the cards vs the residual MLP, supervised (`becaccino/experiments/arch_test.py`) — reads the hidden hands better, even than E1's head; 30× slower

**Question:** would a transformer read the game better than the MLP at about the same number of parameters? Tested without RL: same positions, same targets, trained from scratch, compared on held-out hands.

- **Data** (`arch_test.py gen`): E1 (greedy) plays hands against itself; every position (all 40 per hand) stored with the player's observation, the true holder of every hidden card, and E1's card distribution. 10k hands (400k positions), and 40k hands (1.6M positions); 10% of the hands held out.
- **Targets:** who holds each hidden card among the other three (cross-entropy averaged over the hidden cards; guessing gives 1.099), and E1's card (cross-entropy to its distribution, positions with a choice). Both losses summed.
- **Models:** the residual MLP of E1 on the flat observation; a pre-norm transformer with one token per card (its 26 features plus a learned card embedding) and one token for the game-level features, card outputs from the card tokens. AdamW 3e-4, weight decay 0.01, cosine, minibatch 1024. E1's own hidden-card head (trained along with its policy during RL) as reference.
- **Commands:** `python -m becaccino.experiments.arch_test gen --base runs/v2/ckpt_01200.pt --out runs/et1/data.pt --hands 10000`, then `fit --data runs/et1/data.pt --model mlp --width 512 --blocks 3` / `--model tf --d 192 --layers 5` / `--model e1`.

| Model | Parameters | Training positions × epochs | Hidden cards: error | Hidden cards: right | Agrees with E1 | Forward, 4096 positions |
|---|---|---|---|---|---|---|
| E1's head | 2.2M | (RL) | 0.938 | 49.6% | — | — |
| MLP 256 × 2 | 0.59M | 360k × 10 | 1.008 | 45.3% | 76.6% | 6 ms (CPU) |
| MLP 512 × 3 | 2.2M | 360k × 10 | 0.995 | 46.3% | 79.7% | 20 ms (CPU) |
| transformer d 128, 3 layers | 0.61M | 360k × 10 | 0.984 | 46.4% | 77.1% | 180 ms (GPU) |
| transformer d 192, 5 layers | 2.25M | 360k × 10 | 0.938 | 49.5% | 83.0% | 600 ms (GPU) |
| MLP 512 × 3 | 2.2M | 1.44M × 4 | 0.971 | 47.5% | 86.5% | 22 ms (CPU) |
| transformer d 192, 5 layers | 2.25M | 1.44M × 2 | 0.956 | 48.3% | 80.9% | 670 ms (GPU) |
| transformer d 192, 5 layers | 2.25M | 1.44M × 6 | **0.904** | **51.6%** | 87.4% | 680 ms (GPU) |
| E1's head, same held-out hands | 2.2M | (RL) | 0.940 | 49.4% | — | — |

Training time for 360k × 10: MLP 512 × 3 1 minute, transformer d 192 27 minutes; 1.44M × 6: 65 minutes. The MLPs stop improving and overfit within 10 epochs; the large transformer was still improving slowly at the end of every run.

**Conclusion:** at the same size and data the transformer reads the hidden hands clearly better than the MLP, and with 1.44M positions it goes beyond E1's own head (0.904 against 0.940, i.e. 23% more of the gap from guessing closed), even though that head was trained on far more positions during RL; with enough training it also imitates E1's card better than an MLP does. The price is about 30 times the compute per forward pass, which makes a full self-play training with it about ten times longer and rules it out for the search's play-outs. It fits where it is called once per decision: as the hidden-card model that proposes the deals for the search (saved in `runs/et1/tf_d192_L5.pt`).

### E-A1 — Cheaper ways to a better MLP, same supervised benchmark (`becaccino/experiments/arch_test.py`) — read features and side-suit swapping help, width needs more data

**Question:** which changes to the MLP read the hidden hands better without the transformer's cost? Same data, targets and held-out hands as E-T1 (1.6M positions, 1.44M for training), MLPs only.

- **Variants** (`fit` options): shape (`--width`, `--blocks`); gated blocks, SwiGLU with 2/3 hidden width at the same parameters (`--block glu`); the same blocks applied twice or one block six times (`--repeat`); a random permutation of the three side suits per position, exact since the briscola is always suit 0 (`--augment`); extra training-only targets: next card of each other player, who wins the current trick, share of the points still to come for the player's team (`--aux`); without the hidden-card target (`--belief-weight 0`); read features worked out from the play so far and appended to the input (`--read`): per other player and suit, cards played, leads, high leads, discards, points thrown on a trick the partner was winning, points given to the opponents, the highest rank still possible after following low on a trick the opponents were winning, and per hidden card whether a void or that ceiling rules it out for each player.
- **Commands:** `python -m becaccino.experiments.arch_test sweep --data runs/et1/data_big.pt --grid runs/ea1/grid.txt --log runs/ea1/results.jsonl`, one line of `fit` options per model. Two seeds of the reference differ by 0.0005 in error and 0.1% in agreement.

| Model | Parameters | Epochs | Hidden cards: error | Hidden cards: right | Agrees with E1 | Forward, 4096 positions (GPU) |
|---|---|---|---|---|---|---|
| MLP 512 × 3 (reference) | 2.2M | 4 | 0.970 | 47.5% | 86.5% | 9 ms |
| 384 × 6 | 2.3M | 4 | 0.976 | 47.1% | 86.5% | 10 ms |
| 256 × 12 | 1.9M | 4 | 0.985 | 46.5% | 85.5% | 9 ms |
| 512 × 3, gated blocks | 2.2M | 4 | 0.975 | 47.2% | 86.8% | 9 ms |
| 512 × 3, blocks applied twice | 2.2M | 4 | 0.972 | 47.3% | 86.7% | 14 ms |
| 512 × 1, applied six times | 1.2M | 4 | 0.983 | 46.6% | 85.0% | 14 ms |
| 512 × 3, extra targets (weight 1) | 2.2M | 4 | 0.983 | 46.7% | 83.3% | 9 ms |
| 512 × 3, no hidden-card target | 2.2M | 4 | — | — | 85.8% | 9 ms |
| 512 × 3 | 2.2M | 12 | 0.953 | 48.6% | 88.8% | 10 ms |
| 512 × 3, read features | 2.4M | 12 | 0.946 | 49.1% | 88.7% | 20 ms |
| 512 × 3, side suits swapped | 2.2M | 12 | 0.946 | 49.0% | 86.5% | 9 ms |
| 512 × 3, extra targets (weight 0.2) | 2.2M | 12 | 0.953 | 48.6% | 88.5% | 9 ms |
| 512 × 6 | 3.8M | 12 | 0.952 | 48.8% | 89.3% | 14 ms |
| 1024 × 3 | 7.6M | 4 / 12 | 0.954 / 0.958 | 48.5% / 48.9% | 88.6% / 89.3% | 25 ms |
| 1024 × 3, read features, side suits swapped | 7.9M | 12 | **0.927** | **50.2%** | 87.0% | 36 ms |

The forward time with read features includes computing them from the observation in Python; inside the simulator they would cost about as much as the existing features. Agreement with E1 drops with swapped suits because E1 never saw them and its choices depend on the suits' labels where the suits are equivalent; it is not a measure of play there.

**Conclusion:** at 4 epochs the comparison mostly measured learning speed: three times the epochs gives the reference as much as doubling its width did. With enough training, more depth or width alone adds little to reading the hidden hands, and 1024 × 3 begins to overfit 1.44M positions; gated blocks, repeated blocks and the extra targets give nothing, while the hidden-card target does help the choice of card. What helps is information and data: the read features and the swapped side suits each lower the error by 0.007 on top of the longer training, and on the wide network together they reach 0.927: better than E1's own head (0.940), about halfway from the plain MLP (0.953) to the transformer (0.904), at about a twentieth of the transformer's compute. Next: a PPO run with read features computed in the simulator and side-suit swapping, on a wider network.

### E-A2 — More input features, same benchmark (`becaccino/experiments/arch_test.py --more`) — the read features carry the gain, the rest adds little

**Question:** do further hand-made inputs help beyond E-A1's read features? All new groups at once against the best inputs so far, same size.

- **New features** (`--more`, 353 inputs), all from what the player has seen: certain deductions from the voids (per hidden card, how many other players can hold it and the certain holder; per player, cards it could hold minus cards in hand; can cut; trumps it could hold), the current trick (per card in hand, takes the trick now; my team surely takes it, i.e. no opponent still to play can beat the team's best card; partner still to play), score (each team's thirds modulo 3, points still out in total and per suit, unseen and in hand), more signals (highest and lowest rank played per player and suit, first suit discarded, beating the partner's winning card). Checked against the simulator: the certain facts are never wrong (about 3,500 cases).
- **Setup:** MLP 512 × 3, side suits swapped, 12 epochs, plus the extra targets at weight 0.2 to measure the score prediction (error of the points still to come for the player's team, in hand points) and who takes the current trick.

| Inputs | Parameters | Hidden cards: error | Hidden cards: right | Agrees with E1 | Points to come: error | Trick winner: right |
|---|---|---|---|---|---|---|
| observation | 2.2M | 0.946 | 48.9% | 86.3% | 1.355 | 79.8% |
| + read features (E-A1) | 2.4M | 0.938 | 49.6% | 86.3% | 1.348 | 80.1% |
| + read features + new features | 2.6M | 0.936 | 49.7% | 86.2% | 1.344 | 80.3% |

**Conclusion:** the read features and the swapped side suits add up (0.938 at 2.2M parameters, about E1's own head). The new groups add a quarter of that on the hidden cards and almost nothing on the score and the trick: the network already works out the certain deductions and the trick and score facts from the observation, while what it does not infer well is the behaviour of the other players over the hand, which is what the read features summarise. Every input must also be computed in the browser's copy of the observation, so only the read features go into the next training.

### E2 — Read features in self-play training (`runs/v3_read`) — reads the hidden hands better, small gain in play (+0.04)

**Question:** does E1's training with the read features (E-A1, E-A2) give a stronger network? From scratch, same size and settings as E1; only the inputs change, plus the side suits swapped at random in the critic's minibatches (same value, so it cannot hurt; not on the hidden-card head, where it would cost a second pass, and PPO's ~390M fresh positions leave little for it to add).

- **Code:** `becaccino/features.py` (read features and side-suit swapping, shared with the benchmark); `Actor(read=True)` computes the features from the plain observation inside the network, so simulator, search, server and evaluation are unchanged and older checkpoints load as before; browser copy `readFeatures` in `web/rlBot.ts` (identical to Python on 4,000 positions × 324 features; export check of a read network: 4,421 decisions, 0 differ).
- **Cost:** the features are rebuilt from the observation at every call: training about a third slower per iteration; network alone in the browser unchanged (2.0 ms per move); search at the UI's default 0.46 → 0.72 s per move on 2 CPU threads. Keeping the counts up to date in the simulator would remove most of it.
- **Command:** `python -m becaccino.train --run v3_read --iters 1200 --read --swap-critic --eval-vs runs/v2/ckpt_01200.pt`, then `python -m becaccino.evaluate --x runs/v3_read/ckpt_01200.pt --y runs/v2/ckpt_01200.pt --deals 8000 --seed 4242` (and seeds 4243-4245).

| Iteration | Hidden cards, E1 | Hidden cards, E2 | vs heuristic, E1 | vs heuristic, E2 | E2 vs final E1 |
|---|---|---|---|---|---|
| 200 | 0.908 | 0.890 | +1.75 | +1.79 | −0.45 |
| 600 | 0.889 | 0.877 | +1.92 | +1.95 | −0.16 |
| 1000 | 0.875 | 0.866 | +2.03 | +2.06 | +0.01 |
| 1200 | 0.876 | **0.865** | +2.00 (8000 deals) | +2.05 (8000 deals) | **+0.04 ± 0.015** (32,000 deals) |

(Hidden cards: the training loss on the positions played, lower is better. Per-iteration scores over 4,000 deals, ± 0.04-0.06.)

- **With the search** (S1 settings, k 128, pool 2048), search on E2 against search on E1, head to head: +0.05 ± 0.10 over 1,000 deals (default seed, the deals of S1) and +0.08 ± 0.16 over 400 more (`--seed 99`), together **+0.06 ± 0.09** over 1,400 deals. `python -m becaccino.evaluate --x runs/v3_read/ckpt_01200.pt:search:k=128,pool=2048 --y runs/v2/ckpt_01200.pt:search:k=128,pool=2048 --deals 1000 --chunk 50`.

**Conclusion:** the read features make the network read the other players better from the first iterations to the end (0.865 against 0.876), and the network is slightly stronger: +0.04 points per hand against E1 over 32,000 duplicate deals, about 2.5 standard errors, and +2.05 against the heuristic where E1 makes +2.00. With the search the difference stays of the same size (+0.06 ± 0.09): no large gain, and a gain of this size cannot be confirmed with the search at a reasonable cost (about ±0.05 would take 4,000 deals, some 12 hours at the measured speed). Better reading of the hidden hands turns into points only a little: the network's play, not its inference, is now the main limit. Not adopted: the gain is too small for a network a third slower to train and a slower search; E1 stays the reference.

### E4 — E1's recipe with three times the hands (`runs/v4_long`) — +0.15 against E1, new default network

**Question:** is E1 limited by how long it trained? E3 had ruled out the learning-rate floor at the same number of hands, but more hands were never tried, and E1 and E2 were both still gaining when their learning rate reached its floor. Same size, inputs and settings as E1, from scratch; only the length changes, 3,600 iterations instead of 1,200, so the learning rate and the exploration bonus decay three times more slowly. From scratch rather than resumed: resuming E1 with a longer schedule would push the learning rate back up halfway, and a new schedule on E1's weights would mix two effects.

- **Command:** `python -m becaccino.train --run v4_long --iters 3600 --eval-vs runs/v2/ckpt_01200.pt --save-every 200`, then `python -m becaccino.evaluate --x runs/v4_long/ckpt_03200.pt --y runs/v2/ckpt_01200.pt --deals 8000 --seed 4242` (and seeds 4243-4245).
- Stopped after iteration 3200 of 3600, learning rate at 3% of its maximum: the curve had been flat since about iteration 2600, and the remaining 400 iterations were not expected to add a measurable gain. About 8 hours, the same cost per iteration as E1.

| Iteration | vs heuristic | vs final E1 (training deals) |
|---|---|---|
| 200 | +1.77 | −0.42 |
| 600 | +1.88 | −0.25 |
| 1200 | +1.96 | −0.09 |
| 1800 | +2.02 | +0.00 |
| 2600 | +2.08 | +0.08 |
| 3200 | +2.07 (8000 deals; E1 +2.01 on the same) | +0.08 on the training deals, **+0.15 ± 0.015** over 32,000 deals |

(Per-iteration scores over the same 4,000 deals at every evaluation, ± 0.04-0.06. That fixed set keeps checkpoints comparable but understates this pair: on it iteration 3200 scores +0.08, on four other sets of 4,000 deals +0.15 to +0.18. Final numbers come only from the four 8,000-deal sets.)

**Conclusion:** E1 was limited by training length. With three times the hands the same network is +0.15 points per hand stronger head to head (each of the four 8,000-deal sets between +0.14 and +0.16), the largest gain of the network alone so far, at no cost in play. With the same number of hands as E1 it was still behind (−0.09 at iteration 1200, learning rate still high), so the gain comes from the longer schedule as a whole, not from more hands at the end. E4 replaces E1 as the default network in the UI and the terminal (browser export checked: 9,059 decisions, 0 differ).

### J2 — An exploiter trained from scratch against E4 (`runs/j2_exploit`) — no weakness found

**Question:** J1 started its exploiter from E1's own weights, which may share E1's blind spots. A fresh network trained only to beat E4, with E4's full schedule, is the stronger test: if self-play stopped short of good play, it should find a style that beats E4.

- **Set-up:** as J1 (`train.py --opponent`): one team is E4, fixed and greedy; the other learns by PPO from fresh weights, with E1's and E4's settings and schedule. Only the learner's decisions are trained, so an iteration is about 40% cheaper than self-play.
- **Command:** `python -m becaccino.train --run j2_exploit --iters 3600 --opponent runs/v4_long/ckpt_03200.pt --eval-vs runs/v4_long/ckpt_03200.pt --save-every 200`. Stopped after iteration 2800 (learning rate at 15% of its maximum, the curve flat since about 2400); about 4.5 hours.

| Iteration | 200 | 600 | 1200 | 1800 | 2400 | 2800 |
|---|---|---|---|---|---|---|
| vs E4 (training deals) | −0.73 | −0.41 | −0.27 | −0.14 | −0.12 | −0.11 |
| vs heuristic | +1.42 | +1.67 | +1.80 | +1.85 | +1.90 | +1.96 |

- **Final** (iteration 2800, 4 × 8,000 duplicate deals, seeds 4242-4245): against E4 **−0.12 ± 0.016** (−0.10 to −0.14 per set); against E1 −0.05 ± 0.016; against the heuristic +1.91 (8,000 deals).

**Conclusion:** a network trained only to beat E4, with as many hands as E4 itself, ends 0.12 points per hand below it. There is no weakness in E4 that this kind of training finds, so training against exploiters (a league) is not worth it here. If anything the exploiter is a little specialised (it loses 0.12 to E4 and only 0.05 to E1, although E4 is 0.15 stronger than E1), but that is far from beating E4. Together with J1: self-play has not stalled in an exploitable spot; the remaining gains are in the parts of the game not yet modelled (call words, match score), in the search, and in size.

### E5 — PPO sample efficiency: 4 epochs, GAE λ 0.95 (`runs/s_epochs4`, `runs/s_lam95`) — both worse than E1

**Question:** E4 showed that E1 was limited by data. Before training longer or larger, could the same hands be used better? Only the learning rate had been varied (E3). Two single changes to E1's recipe, each 1200 iterations with E1's seed and judged against E1 itself (the same recipe at the same length):

- **4 epochs** instead of 2 (`--epochs 4`): each batch is reused twice as often.
- **GAE λ 0.95** instead of 0.8 (`--lam 0.95`): the advantage leans more on the actual game outcome and less on the critic.
- **Commands:** `python -m becaccino.train --run s_epochs4 --iters 1200 --epochs 4 --eval-vs runs/v2/ckpt_01200.pt` and the same with `--run s_lam95 --lam 0.95`.

| Iteration | 200 | 400 | 600 | 800 | 1000 | 1200 |
|---|---|---|---|---|---|---|
| 4 epochs vs final E1 (training deals) | −0.44 | −0.30 | −0.23 | −0.17 | −0.05 | −0.04 |
| λ 0.95 vs final E1 (training deals) | −0.55 | −0.36 | −0.22 | −0.16 | −0.13 | −0.08 |
| 4 epochs vs heuristic | +1.72 | +1.82 | +1.90 | +1.95 | +1.97 | +2.02 |
| λ 0.95 vs heuristic | +1.70 | +1.79 | +1.85 | +1.92 | +1.95 | +1.97 |
| E1 vs heuristic | +1.75 | +1.86 | +1.91 | +1.95 | +2.03 | +2.03 |

- **Final** (iteration 1200, 4 × 8,000 duplicate deals, seeds 4242-4245):

| | vs E1 | each set | vs heuristic (8,000 deals; E1 +2.01) | Cost per iteration |
|---|---|---|---|---|
| 4 epochs | **−0.021 ± 0.008** | −0.017 to −0.024 | +1.96 | about twice E1's |
| λ 0.95 | **−0.079 ± 0.008** | −0.056 to −0.105 | +1.94 | as E1 |

**Conclusion:** neither change helps; E1's settings stay. Four epochs move the policy about twice as far per iteration (KL 0.03-0.05 against 0.02) without learning more per hand, and cost twice the time. With λ 0.95 the critic explains less of the return (0.935 against 0.977) and the policy ends clearly weaker: with a critic that sees all hands, leaning on it (λ 0.8) is the better trade. With E3 (learning-rate schedule), the PPO settings around E1's recipe are now checked in all three directions; the gain from more data (E4) is not available more cheaply by reusing data.

### S2 — Search on top of E4 against search on top of E1 — most of the network's gain is absorbed by the search

**Question:** E4 beats E1 by +0.15 per hand as a network alone. Does the gain survive when both play with the search (S1 settings: K = 128 from 2048, `z` 2, trump from the network's head)?

- **Command:** `python -m becaccino.evaluate --x runs/v4_long/ckpt_03200.pt:search:k=128,pool=2048 --y runs/v2/ckpt_01200.pt:search:k=128,pool=2048 --deals 2000 --chunk 50`, CPU, played in three parts (1400 + 300 + 300 deals, different seeds, combined by deal count).

| Part | Deals | E4 + search vs E1 + search |
|---|---|---|
| 1 | 1400 | +0.12 ± 0.08 |
| 2 | 300 | −0.05 ± 0.15 |
| 3 | 300 | +0.01 ± 0.16 |
| **All** | **2000** | **+0.08 ± 0.065** |

**Conclusion:** with the search on both sides, E4's advantage shrinks from +0.15 to about +0.08, not distinguishable from zero at 2000 deals (about 15 hours of CPU). The search corrects much of what separates the two networks, at least against opponents that play like the networks. Gains of the network alone reach the browser bot (no search) in full, and only partly the search bot.

### C1 — Call words, truthful (`runs/c1_calls`) — level with E4 and talks; the calls are worth +0.04 per hand

**Question:** the leader of a trick may add one call about the suit led: *busso* (asks the partner to win with their best card of the suit and lead it back), *volo* (that was the last card of the suit), *striscio* (still holds low cards of the suit, King to Four). With truthful calls, how much are they worth to the network, and does a network that calls beat one that cannot?

- **Set-up:** E4's recipe and schedule from scratch, with the calls block in the observation (171 inputs: each led card's call, each seat's calls per suit, the current trick's call) and a call head (3 logits per card plus "none"). The call is chosen after the card on the lead; PPO trains the card and call as one action. Calls are truthful by rule: volo only with the last card of the suit, striscio only with another card of the suit below the Ace left; busso always allowed; saying nothing always allowed.
- **Command:** `python -m becaccino.train --run c1_calls --iters 3600 --calls --eval-vs runs/v4_long/ckpt_03200.pt --eval-every 50 --save-every 200`. Stopped after iteration 3200, as E4 was, for a comparison with the same hands.

| Iteration | 200 | 600 | 1200 | 2000 | 2600 | 3200 |
|---|---|---|---|---|---|---|
| vs heuristic | +1.76 | +1.96 | +2.03 | +2.07 | +2.08 | +2.12 (8000 deals; E4 +2.07) |
| E4 at the same iteration, vs heuristic | +1.77 | +1.88 | +1.96 | +2.04 | +2.08 | — |
| vs E4 at the same iteration (2 × 8000 deals) | — | +0.02 | +0.01 | +0.02 | +0.01 | +0.01 |
| Hidden-hand error (belief) | 0.879 | 0.865 | 0.851 | 0.846 | 0.844 | 0.837 (E4 0.865) |
| Leads with a call (sampled in training) | 62% | 63% | 61% | 64% | 61% | 67% |

- **Final** (iteration 3200, 4 × 8,000 duplicate deals, seeds 4242-4245):

| Match-up | Margin | Each set |
|---|---|---|
| vs E4 (which ignores calls) | +0.014 ± 0.008 | +0.004 to +0.025 |
| calls on vs the same network never calling (both teams read calls) | **+0.039 ± 0.006** | +0.027 to +0.053 |
| vs heuristic (8000 deals) | +2.12 (E4 +2.07) | — |

- **How often it calls** (iteration 2000, greedy): 64% of leads (busso 32%, volo 10%, striscio 22%). A bias added to the "none" logit at play time, with no retraining, lowers it with no measurable loss against the unbiased network: +1 → 45% (+0.000), +2 → 29% (−0.006), +4 → 12% (+0.000), never → −0.012. Most calls are worth nothing; the few the network is most sure of carry the value. The bias can be a play-time setting ("few", "normal", "often").

**Conclusion:** the call words do not cost the network anything: trained with the same hands it plays at E4's level and beats the heuristic by more. It reads the hidden hands clearly better (0.837 against 0.865), and by the end of training its own calls are worth +0.04 per hand against itself without them, but against E4, which cannot use the words, the gain is only +0.014: the network already infers most of what the calls say from the play. The calls matter more for human partners, who cannot infer as much, and for the search, which can use truthful calls to rule out impossible deals. The calls network becomes the candidate default once the browser bot and the search support calls.

### S3 — Search with call words: C1 + search against E4 + search — a small lean to C1, within noise

**Question:** with truthful calls the search can rule out deals (after a volo the caller has no card left in that suit; a striscio needs another card of that suit below the Ace), and it weighs each deal by how likely the other players' calls are under it, as it does for their cards. Does this make C1 + search clearly better than E4 + search, beyond the +0.014 between the two networks alone?

- **Search changes:** deals are sampled with the volo voids; during the replay a deal where a call would break the truthful rules is dropped; the call is evidence in the weighting (the network's call probabilities, like its card probabilities); the play-outs make the network's own calls. Checks: the true deal is never dropped (0 of 466 decisions with the deal visible); C1 + search vs C1 +1.12 ± 0.26 (32 deals).
- **Command:** `python -m becaccino.evaluate --x runs/c1_calls/ckpt_03200.pt:search:k=128,pool=2048 --y runs/v4_long/ckpt_03200.pt:search:k=128,pool=2048 --chunk 50`, S1 settings, in two halves run side by side on the GPU and the CPU, with different seeds, combined by deal count.

| Part | Deals | C1 + search vs E4 + search |
|---|---|---|
| GPU | 1350 | +0.04 ± 0.08 |
| CPU | 650 | +0.04 ± 0.11 |
| **All** | **2000** | **+0.04 ± 0.065** |

| | C1 + search | E4 + search |
|---|---|---|
| Network's card changed | 7.7% | 7.6% |
| Effective deals of the 128 | 54 | 62 |
| Dead-end deals | 1.3% | 4.3% |

**Conclusion:** C1 + search leads by +0.04, within noise at 2000 deals, and the result does not separate the effect of the calls on the search from C1's own small edge (+0.014). The calls do what was intended inside the search: far fewer sampled deals run into a dead end (1.3% against 4.3%), and the weights are more selective (fewer effective deals), but this does not turn into a clear gain against a search that ignores calls. As with S2, the search absorbs most of the difference between the networks. C1 is at least as strong as E4 with or without search, and it talks, so it becomes the default of the UI.

### A1 — How often the bot speaks: levels for the UI (C1, iteration 3200)

**Question:** how many words should the bot say for a human partner, and at what cost? The level is a bias added to the "none" logit of the call head at play time, with no retraining.

- **Measure:** greedy C1 with the bias against greedy C1 without it, 2 × 8,000 duplicate deals (seeds 4242-4243); both teams read the calls.

| Bias | Leads with a word | Busso / volo / striscio | vs bias 0 | UI level |
|---|---|---|---|---|
| 0 | 68% | 41 / 10 / 18 | — | Tante |
| +1 | 51% | 29 / 7 / 15 | −0.002 ± 0.008 | |
| +2 | 34% | 18 / 5 / 11 | +0.005 ± 0.012 | Normali (default) |
| +3 | 22% | 10 / 3 / 9 | −0.009 ± 0.013 | |
| +4 | 14% | 5 / 2 / 6 | −0.015 ± 0.014 | Poche |
| never | 0% | — | −0.039 ± 0.006 | |

**Conclusion:** half of the words can go at no measurable cost, which leaves the more meaningful ones for a human partner: busso drops the most, striscio the least. Below about one lead in five, the bot starts to lose a little. The UI's "Parole" setting (per bot) uses 0 / +2 / +4; the browser bot and the server give the same cards and calls as the Python network (C1 export: 12,089 cards, 3 float16 near-ties; 4,000 calls, 0 differ).

### P1 — More training for C1: 1200 more iterations from its last checkpoint (`runs/p1_more`) — +0.05, the network is not saturated

**Question:** is the network still limited by the number of hands it has played, or has it reached what this size can learn? A cheap probe before choosing between a longer run and a larger network.

- **Set-up:** C1's iteration-3200 weights (26 M hands), 1200 more iterations (9.8 M hands, +37%) with a fresh optimizer and a short schedule: learning rate 1e-4 → 3e-5 (C1 ended at about 4e-5), entropy weight 0.005 → 0.003 (C1 ended at about 0.005), new deal seed.
- **Command:** `python -m becaccino.train --run p1_more --init runs/c1_calls/ckpt_03200.pt --calls --iters 1200 --lr 1e-4 --lr-final 3e-5 --ent 0.005 --ent-final 0.003 --seed 1 --eval-vs runs/c1_calls/ckpt_03200.pt --eval-every 50 --save-every 200`

| Iteration | 400 | 600 | 800 | 1000 | 1200 |
|---|---|---|---|---|---|
| vs C1 (2 × 8000 deals; 4 × 8000 at 1200) | 0.00 ± 0.02 | +0.02 ± 0.02 | +0.036 ± 0.02 | +0.043 ± 0.02 | **+0.053 ± 0.014** |
| Hidden-hand error (belief) | 0.836 | 0.833 | 0.831 | 0.836 | 0.832 (C1 0.838) |

- **Final** (iteration 1200): vs C1 +0.054 / +0.048 / +0.052 / +0.058 over the four sets of 8,000 deals (seeds 4242-4245); vs heuristic +2.13 (C1 +2.12, seed 777).

**Conclusion:** the gain is small but clear and grows steadily as the learning rate comes down: the network is still limited by the hands it has played, not by its size. The rate is falling (E4 gained +0.15 from three times E1's hands; here +37% more hands give +0.05), but it has not stopped. The probe cannot say how much of the gain comes from the new hands and how much from running the learning rate down a second time; either way, more training at this size still pays. The heuristic no longer separates these networks (+2.12 against +2.13): head-to-head play is the measure from here on.

### L1 — C1's recipe from scratch with twice the hands (`runs/l1_long`) — +0.13 over C1, +0.09 over P1

**Question:** P1 showed that more training still helps, but could not separate the new hands from the second learning-rate cycle. Does a single run with twice the hands do better than C1 and than C1 continued?

- **Set-up:** C1 exactly (same seed, network, calls block, schedule shape), with 7200 iterations instead of 3600, so the learning rate and entropy weight fall over twice as long. 59 M hands, about 12 hours of training.
- **Command:** `python -m becaccino.train --run l1_long --iters 7200 --calls --eval-vs runs/c1_calls/ckpt_03200.pt --eval-every 50 --save-every 200` (stopped at 2400 and continued with `--resume runs/l1_long/latest.pt`).

| Iteration | 1200 | 2400 | 3600 | 4800 | 6000 | 7200 |
|---|---|---|---|---|---|---|
| vs C1, training check (4000 fixed deals) | −0.23 | −0.08 | −0.02 | +0.06 | +0.13 | +0.12 |
| Hidden-hand error (belief) | 0.856 | 0.849 | 0.834 | 0.831 | 0.826 | 0.823 |

- **Final** (iteration 7200, 4 × 8000 duplicate deals, seeds 4242-4245): vs C1 **+0.126 ± 0.015** (+0.123 / +0.109 / +0.140 / +0.132); vs P1 **+0.087 ± 0.015** (+0.072 / +0.084 / +0.107 / +0.083). Vs heuristic +2.11 (C1 +2.12, P1 +2.13, seed 777).

**Conclusion:** twice the hands in one run is clearly worth it: +0.13 over C1, more than twice P1's +0.05, and +0.09 over P1, which had seen 36 M hands against L1's 59 M. With the same hands as C1 (iteration 3200) L1 was still behind, because its learning rate was still high; the gain came in the second half as the rate fell. The network is still limited by training, not by its size, and it reads the hidden hands better than any earlier network. The heuristic does not separate these networks. L1 is the new strongest network and the reference for the next comparisons.

### S4 — Search with the stronger network: L1 + search against C1 + search — +0.03, within noise

**Question:** without search L1 beats C1 by +0.126 ± 0.015. Does the gap survive when both play with the search?

- **Command:** `python -m becaccino.evaluate --x runs/l1_long/ckpt_07200.pt:search:k=128,pool=2048 --y runs/c1_calls/ckpt_03200.pt:search:k=128,pool=2048 --chunk 50`, S1 settings, the same two halves and seeds as S3 (GPU and CPU side by side), combined by deal count.

| Part | Deals | L1 + search vs C1 + search |
|---|---|---|
| GPU | 1350 | +0.02 ± 0.08 |
| CPU | 650 | +0.04 ± 0.11 |
| **All** | **2000** | **+0.03 ± 0.065** |

| | L1 + search | C1 + search |
|---|---|---|
| Network's card changed | 7.4% | 7.6% |
| Effective deals of the 128 | 54 | 57 |
| Dead-end deals | 4.2% | 4.2% |

**Conclusion:** the search absorbs most of the gap between the networks again (S2, S3): +0.126 without search becomes +0.03 with it, within noise at 2000 deals. Both searches change the network's card equally often and keep about as many useful deals. Dead-end deals rise to 4.2% for both (C1 had 1.3% in S3, where the opponents never spoke): with both teams calling, more sampled deals break a call. The stronger network pays off fully where the bot plays without search (the browser), and only a little under the search; making the search itself better (more deals, deeper play-outs) is the lever for the search bot.

### Q1 — Smaller weights for the browser: L1 with float16, int8 and 4-bit weights (`runs/l1_long/quant_test.py`) — int8 plays the same at half the size

**Question:** the browser file is 4.6 MB (float16). Can it be smaller without the bot playing worse?

- **Set-up:** each variant rounds L1's weights as the file would store them and plays L1 at full precision on 4 × 8000 duplicate deals (seeds 4242-4245), then the heuristic (seed 777). int8: one float16 scale per output row of every matrix; 4-bit: one float16 scale per 32 weights; vectors (biases, norms) stay float16 in both.

| Weights | File | vs full precision | vs heuristic |
|---|---|---|---|
| float16 (current file) | 4.62 MB | +0.000 ± 0.001 | +2.113 |
| **int8, scale per row** | **2.32 MB** | **−0.001 ± 0.004** | **+2.113** |
| 4-bit, scale per 32 | 1.31 MB | −0.025 ± 0.011 | +2.099 |

(Full precision vs heuristic +2.111.)

**Conclusion:** int8 halves the file with no measurable change in play (the margin is within ±0.004, all four sets within ±0.007). 4 bits cost a small but clear 0.025 points per hand. int8 is the format for a public demo.

**Same check on K2, the published network:** int8 against full precision +0.000 ± 0.005 (4 × 8000 duplicate deals); against the heuristic +2.10 in int8 and +2.11 at full precision (the same 8000 deals, ± 0.04).

### L1b — Is the last checkpoint the best? L1's previous four checkpoints against its last (`runs/l1_long/late_ckpts.py`) — yes, by a little

**Question:** self-play sees new hands at every iteration, so there is no fixed set to overfit, but a network could drift into play that only works against itself. Is L1 at iteration 7200 better than its earlier checkpoints?

| Checkpoint | vs 7200 (4 × 8000) | vs C1 (4 × 8000) |
|---|---|---|
| 6400 | −0.015 ± 0.013 | +0.118 ± 0.015 |
| 6600 | −0.023 ± 0.012 | +0.117 ± 0.015 |
| 6800 | −0.007 ± 0.012 | +0.124 ± 0.015 |
| 7000 | −0.003 ± 0.012 | +0.118 ± 0.015 |
| **7200** | — | **+0.126 ± 0.015** |

**Conclusion:** no checkpoint beats the last one: 6400 and 6600 are 0.015-0.023 behind, 6800 and 7000 level within noise, so the network was still improving slowly as the learning rate reached its minimum and did not degrade. Against an outside network (C1) all five are level (+0.117 to +0.126): differences of 0.01-0.02 show only head to head, where the paired deals cancel more of the noise. Taking the last checkpoint is right for this schedule; the check is kept as the last step of every run.

### L2 — L1's recipe with a network twice as wide (`runs/l2_wide`) — +0.03 over L1, size is not the bottleneck

**Question:** L1 is still limited by training, not by its size (P1, L1). Does a larger network on the same schedule play clearly better, and is it worth using as a teacher for the browser-size network?

- **Set-up:** L1 exactly (seed, calls, schedule over 7200 iterations, hands per iteration), with 1024 units per layer instead of 512 for the policy and the critic: 7.9 M policy parameters against 2.4 M (3.3×), 2.8× the training time per iteration (about 24 s). Stopped at iteration 6600 of 7200, with the learning rate already at 3.5e-5 against a final 3e-5; the last 800 iterations of L1 were worth about +0.015 (L1b).
- **Command:** `python -m becaccino.train --run l2_wide --width 1024 --iters 7200 --calls --eval-vs runs/l1_long/ckpt_07200.pt --eval-every 50 --save-every 200`, stopped and continued several times with `--resume runs/l2_wide/latest.pt` (exact). The training loop now returns the memory cache of the device to the system at every iteration: the batch size varies, and at this width the cache grew until the run stopped out of memory (results unchanged).
- **Same stage of training** (`runs/l2_wide/same_iter.py`): L2 against L1 at the same iteration, 4 × 8000 duplicate deals (seeds 4242-4245).

| Iteration | 1200 | 2400 | 3600 | 4800 | 6000 | 6600 |
|---|---|---|---|---|---|---|
| L2 vs L1 at the same iteration | +0.048 ± 0.016 | +0.037 ± 0.016 | +0.028 ± 0.015 | +0.041 ± 0.015 | +0.045 ± 0.014 | — |
| vs final L1, training check (4000 fixed deals) | −0.32 | −0.21 | −0.14 | −0.06 | +0.00 | −0.00 |
| Hidden-hand error (belief), L2 / L1 | 0.845 / 0.856 | 0.837 / 0.849 | 0.829 / 0.834 | 0.826 / 0.831 | 0.822 / 0.826 | 0.820 / 0.824 |

- **Final** (iteration 6600, `runs/l2_wide/final_eval.py`, 4 × 8000 duplicate deals, seeds 4242-4245): vs L1 **+0.030 ± 0.015** (+0.016 / +0.022 / +0.030 / +0.052); vs C1 **+0.137 ± 0.015** (L1: +0.126). Vs heuristic +2.13 (L1 +2.11, seed 777).

**Conclusion:** the wider network is better, but only a little: a steady +0.04 per hand at every stage of training, and +0.03 against the finished L1, for three times the parameters and nearly three times the computing time. The gap did not grow as the learning rate fell, so size buys a constant small edge, not a higher ceiling that more training would reach. It also reads the hidden hands slightly better (0.820 against 0.824 at the same iteration), which turns into few points, as in E2. For comparison, twice the hands at the same size gave +0.13 (L1 over C1). Network size is not what limits the agent. Not adopted: L1 stays the default (the int8 browser file would grow from 2.3 to about 8 MB, and each move would cost three times as much). Distilling L2 into the browser-size network is dropped: the teacher is only 0.03 stronger than the student.

### S5 — Forte against Normale: the two search presets of the app, both on L1 — +0.03, within noise

**Question:** the app's Forte preset looks at three times as many deals as Normale (384 of 6144 against 128 of 2048, both z = 2), so each move takes about three times as long. Is it stronger?

- **Command:** `python -m becaccino.evaluate --x runs/l1_long/ckpt_07200.pt:search:k=384,pool=6144 --y runs/l1_long/ckpt_07200.pt:search:k=128,pool=2048 --chunk 50`, the same two halves and seeds as S3 and S4, combined by deal count. Stopped early by a rule fixed in advance: look at about 400 deals and go on only if Forte is ahead by more than the error.

| Part | Deals | Forte vs Normale |
|---|---|---|
| GPU | 300 | +0.06 ± 0.13 |
| CPU | 100 | −0.05 ± 0.22 |
| **All** | **400** | **+0.03 ± 0.11** |

**Conclusion:** no visible gain: +0.03 per hand, with the error allowing at most about +0.15. Search on top of the network is worth +0.74 (S1), so whatever Forte adds is small next to that. More deals make each card's estimate less noisy, but the look-ahead is still one move played out by the same network, and that is what limits the search, not the number of deals. Forte costs three times as much per move for no measurable gain; Normale is the setting worth using.

### S6 — L1 and L1 + search against the app's MCTS bot — +1.8 alone, the search does not help here

**Question:** the MCTS bot (`ts:500`) was last measured against E1 (+1.28 alone, +1.30 with search, S1). How does L1, the default network, do against it, with and without the search?

- **Commands:** `python -m becaccino.evaluate --x runs/l1_long/ckpt_07200.pt --y ts:500 --deals 300 --seed 777 --chunk 60` (E1's deals); the same with `--deals 200 --chunk 50`, and with `runs/l1_long/ckpt_07200.pt:search:k=128,pool=2048` as X (S1's deals, default search).

| X vs `ts:500` | Margin per hand | Matches to 31 | Deals |
|---|---|---|---|
| L1 (E1 on the same deals: +1.28 ± 0.21, 72%) | **+1.77 ± 0.21** | 82% | 300 |
| L1 | +1.55 ± 0.28 | 77% | 200 |
| L1 + search (same 200 deals) | +1.22 ± 0.25 | 72% | 200 |

Search statistics: network's card changed in 9.2% of decisions (7.4% against C1 + search in S4), 38 effective deals of the 128 (54 in S4), 1.6% dead-end deals.

**Conclusion:** L1 alone beats the MCTS bot by about 1.8 points per hand and wins about four matches in five, half a point more than E1 on the same deals: the self-play gains since E1 carry over to an outside opponent. The search scores 0.33 less than the network alone on the same deals. That is within the noise of 200 deals, but it points the same way as S1: against a player whose habits differ from the network's, the search's inference from the others' cards misleads it (fewer deals keep a real weight, and it overrides the network more often). Against players other than the network, such as the MCTS bot and probably people, the network alone is at least as strong as the search.

### K1 — the busso habit: L1's recipe from scratch with a penalty for ignoring a busso — failed: the bots stop saying busso where it matters, so they never learn to answer it there; −0.04 against L1

**Question:** L1 says busso on about 40% of its leads, but its partner plays its highest card of the suit 61% of the time after a busso and 60% after no word: the word has no shared meaning, so a person who says busso is not understood. Busso's meaning in the game: the partner plays its highest card of the suit, and if that wins the trick, leads the suit back while it can. Can the network learn that as a habit, not a rule, and at what cost?

- **Change (one):** during training only, a team loses 0.5 hand points of reward each time a player does not answer its partner's busso (the highest card of the suit when it has the suit; leading the suit back after winning that trick while it still holds it). The game, its score and the legal moves are unchanged, so a bot can still ignore a busso when its cards make that worth more.
- **Command:** `python -m becaccino.train --run k1_busso --iters 7200 --calls --busso 0.5 --eval-vs runs/l1_long/ckpt_07200.pt --eval-every 50 --save-every 200`, otherwise L1's recipe and size.
- **Judge:** K1@7200 against L1@7200, 4 × 8000 duplicate deals (seeds 4242–4245), both against the heuristic (8000 deals, seed 777); `runs/busso_check/check.py` on both (8000 self-play hands, greedy).

| | K1 | L1 |
|---|---|---|
| Against L1@7200 | **−0.038 ± 0.015** | — |
| Against the heuristic | +2.15 | +2.11 |
| Partner plays its highest card of the suit after busso / after no word | **99%** / 60% | 61% / 60% |
| Partner leads the suit back after winning (training, last 200 iterations) | about 60% | 56% (self-play check) |
| Leads with busso, trick 1 → trick 10 | 0% → 29% | about 40% at every trick |
| Busso leads where the partner holds the suit | 484 of 6266 (8%) | 22124 of 33720 (66%) |

**Second check, the one that matters** (`runs/busso_check/caller.py`): the textbook busso, said when leading a low card of a suit while keeping its ace, 2 or 3, in tricks 1–6. How often do the bots say it there, and is it answered when it is always said there, as a person would?

| | K1 | L1 |
|---|---|---|
| Busso said in the textbook spots | 2% | 48% |
| Caller keeps the ace, 2 or 3 of the suit | 13% | 27% |
| Partner has none of the suit | 92% | 34% |
| Textbook busso on trick 1: partner plays its highest card | 61% | 56% |
| Textbook busso on tricks 2–6: partner plays its highest card | 67–70% | 62–64% |
| Textbook busso on trick 1: partner holds the 2 or 3 and plays one of them | 73% | 73% |

**Conclusion:** the convention was not learned, on either side. The 99% in the first table comes from the 484 bussos K1 says itself with the partner holding the suit; said early in the hand, a busso is answered hardly more often than by L1. The penalty was part of the team's reward, so it also punished the player who said busso, and nothing rewarded saying it with the right cards. Saying it less was the cheapest way out: busso fell to 3% of leads within 200 iterations, and the partner then had almost no early bussos to learn from. The price is 0.04 points per hand against L1. K1 is not adopted.

### K2 — busso taught on both sides, starting from L1 — learned: said with the 2 or 3 and answered; −0.07 against L1

**Question:** can the network learn busso as people use it? "I keep the 2 or 3 of this suit: win this trick with your highest card and lead the suit back, so that I win the next one too." K1 taught only the partner's side.

- **Change from K1:** the habit covers both players (`becaccino/busso.py`; K1 used an earlier form of `--busso`). The caller says busso when it leads a card below the ace and keeps the 2 or 3 of the suit, in tricks 1–6, and never without one of them. The partner plays its highest card of the suit when that would take the trick and, after winning, leads the suit back. A lapse costs 0.5 hand points on that player's own decision only, not in the team's return. In a quarter of the training hands every expected busso is said for the leader, so partners always have some to learn from.
- **Command:** `python -m becaccino.train --run k2b_busso --init runs/l1_long/ckpt_07200.pt --iters 1200 --calls --busso 0.5 --busso-practice 0.25 --lr 1e-4 --lr-final 3e-5 --ent 0.01 --ent-final 0.003 --eval-vs runs/l1_long/ckpt_07200.pt --eval-every 50 --save-every 100` (3 hours).
- **A first version was stopped at 200 iterations:** the cost of staying silent also fell on the card led, so the bots halved their low leads from suits with the 2 or 3 (15% to 7% of leads). The cost of a word is now counted against its average over the words for that card.

| Tricks 1–6 | L1 | K2 |
|---|---|---|
| Busso said where expected | 43% | **83%** |
| Busso said with the 2 or 3 kept (whole hand) | 15% | **100%** |
| Partner's 2 or 3 would take the trick: plays it | 72% | **90%** |
| Partner's ace would take the trick: plays it | 30% | **79%** |
| Partner won: leads the suit back after busso / after silence | 58% / 48% | **82%** / 52% |
| Low leads from a suit with the 2 or 3 | 15% | 13% |

| Strength (4 × 8000 duplicate deals, seeds 4242–4245) | L1 | K2 |
|---|---|---|
| Against L1 | — | **−0.069 ± 0.015** |
| Against the heuristic (8000 deals, seed 777) | +2.11 | +2.14 |
| Against the app's MCTS bot (`ts:500`, 300 deals, seed 777) | +1.77 ± 0.21, 82% of matches | +1.57 ± 0.20, 79% |
| Partner of a strong player who says busso this way, against two L1 | −0.028 ± 0.010 | −0.071 ± 0.014 |
| Partner of a plain player (the heuristic) who says busso this way, against two L1 | −1.255 ± 0.018 | −1.258 ± 0.018 |

**Conclusion:** the convention is learned in 1200 iterations, on both sides, and stays a habit: about one busso in ten that the partner's 2 or 3 could win is still refused. It does not win points. K2 is 0.07 per hand behind L1, whose words are a private code tuned over 59 million hands, and as partner of a player who says busso this way it scores no better than L1. What it buys is a partner whose busso means what people mean by it and who answers theirs.
