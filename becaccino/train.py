"""Self-play PPO with an oracle critic for Becaccino.

* One actor network plays all four seats (only ever sees its own information set).
* A separate critic sees all four hands ("perfect-information training, imperfect-
  information execution").  It absorbs the luck of the deal, so advantages are low
  variance and credit assignment is fast.  The critic is never needed to play.
* Reward = hand points difference (floor(units/3), exactly what the scoreboard adds),
  delivered trick by trick, normalised by 11.
* The trump choice is one more action of the same policy: the chooser's hand is encoded
  under each of the 4 candidate trumps and a scalar head scores each candidate.

The hands are played in rollout.py; the habit of busso (`--busso`) is in busso.py.

    python -m becaccino.train --run v1 --iters 2000
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .agents import HeuristicAgent, NNAgent
from .arena import play_duplicate
from .device import pick_device
from .features import random_side_suits, swap_cards, swap_obs
from .nets import Actor, Critic, load_checkpoint, read_checkpoint, save_checkpoint
from .paths import RUNS
from .rollout import collect, collect_vs
from .venv import VecEnv


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="v1")
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--envs", type=int, default=8192)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=16384)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-final", type=float, default=3e-5)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--lam", type=float, default=0.8)
    p.add_argument("--ent", type=float, default=0.02)
    p.add_argument("--ent-final", type=float, default=0.003)
    p.add_argument("--aux", type=float, default=0.3, help="weight of the hidden-hand prediction loss")
    p.add_argument("--read", action="store_true", help="the actor also gets the read features (features.py)")
    p.add_argument("--calls", action="store_true",
                   help="the leader may add a call (busso, volo, striscio); the actor learns when to call")
    p.add_argument("--busso", type=float, default=0.0,
                   help="with --calls: cost in hand points, on the player's own decision, of not using busso as "
                        "people do (busso.py); a habit, not a rule (0 = off)")
    p.add_argument("--busso-practice", type=float, default=0.25,
                   help="with --busso: share of the hands where every expected busso is said for the leader")
    p.add_argument("--bluff", action="store_true",
                   help="with --calls: volo and striscio are allowed even when false (default: truthful)")
    p.add_argument("--swap-critic", action="store_true",
                   help="relabel the three side suits at random in the critic's minibatches (its targets do not change)")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--critic-width", type=int, default=0, help="0 = same as --width")
    p.add_argument("--critic-blocks", type=int, default=0, help="0 = same as --blocks")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-deals", type=int, default=4000)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--resume", default=None)
    p.add_argument("--init", default=None,
                   help="start from the weights of this checkpoint, with a fresh schedule and optimizer")
    p.add_argument("--cf", type=float, default=0.0,
                   help="look-ahead targets: expected number of decisions per hand at which every legal "
                        "card is played out to the end of the hand (0 = off)")
    p.add_argument("--cf-coef", type=float, default=1.0, help="weight of the look-ahead loss")
    p.add_argument("--eval-vs", default=None, help="checkpoint to play against at every evaluation")
    p.add_argument("--opponent", default=None,
                   help="checkpoint that holds one team in every hand, fixed and greedy; only the other "
                        "team learns (a best response to it, to measure how exploitable it is)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = library default)")
    p.add_argument("--duty", type=float, default=1.0,
                   help="fraction of the time spent computing; below 1 the trainer pauses after every "
                        "iteration so the machine stays usable for other work")
    return p.parse_args()


def ppo_update(batch, actor, critic, opt_a, opt_c, args, ent_coef):
    n_samples = batch["obs"].shape[0]
    dev = batch["obs"].device
    multi = (batch["legal"].sum(1) > 1) | (batch["cmask"].sum(1) > 1)
    multi_idx = multi.nonzero().squeeze(1)
    adv = batch["adv"]
    adv = (adv - adv[multi].mean()) / (adv[multi].std() + 1e-8)
    t_adv = batch["t_adv"]
    t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)
    logs = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "kl": 0.0, "clipfrac": 0.0, "belief_nll": 0.0}
    n_cf = batch["cf_idx"].numel() if "cf_idx" in batch else 0
    if n_cf:
        logs["cf_gain"] = 0.0
    steps = 0
    for _ in range(args.epochs):
        # forced moves (a single legal card) carry no policy gradient: the actor skips them
        perm_a = multi_idx[torch.randperm(multi_idx.numel(), device=dev)]
        perm_c = torch.randperm(n_samples, device=dev)
        n_trump = batch["t_obs"].shape[0]
        t_perm = torch.randperm(n_trump, device=dev)
        n_mb = math.ceil(n_samples / args.minibatch)
        t_chunk = math.ceil(n_trump / n_mb)
        a_chunk = math.ceil(perm_a.numel() / n_mb)
        cf_perm = torch.randperm(n_cf, device=dev)
        cf_chunk = math.ceil(n_cf / n_mb)
        for i in range(n_mb):
            idx = perm_a[i * a_chunk:(i + 1) * a_chunk]
            n_pg = idx.numel()
            cf_sel = cf_perm[i * cf_chunk:(i + 1) * cf_chunk]
            if cf_sel.numel():  # the look-ahead positions go through the network in the same pass
                idx = torch.cat([idx, batch["cf_idx"][cf_sel]])
            logits, belief, h = actor.policy_and_belief(batch["obs"][idx], batch["legal"][idx], with_hidden=True)
            cf_loss = logits.sum() * 0.0
            if cf_sel.numel():
                # every legal card has a measured result, so the expected result of the policy
                # is differentiated directly: no sampled action, no critic
                cf_p = logits[n_pg:].softmax(-1)
                cf_q = batch["cf_q"][cf_sel]
                cf_now = (cf_p * cf_q).sum(-1)
                cf_loss = -cf_now.mean()
                # points per decision gained on these deals since the hands were played
                logs["cf_gain"] += (cf_now.detach() - (batch["cf_p0"][cf_sel] * cf_q).sum(-1)).mean().item()
                idx, logits, belief, h = idx[:n_pg], logits[:n_pg], belief[:n_pg], h[:n_pg]
            logp_all = logits.log_softmax(-1)
            # auxiliary task: predict which other player holds each card that is still hidden
            holder = batch["extra"][idx].view(-1, 40, 3)
            hidden = holder.sum(-1)
            aux = -(belief.log_softmax(-1) * holder).sum(-1).sum(-1) / hidden.sum(-1).clamp(min=1)
            aux_loss = aux.mean()
            logp = logp_all.gather(1, batch["action"][idx][:, None]).squeeze(1)
            entropy = -(logp_all.exp() * logp_all.clamp(min=-30)).sum(-1).mean()
            if actor.calls:  # the call is part of the same action: joint probability card x call
                c_logp_all = actor.call_logits(h, batch["action"][idx], batch["cmask"][idx]).log_softmax(-1)
                logp = logp + c_logp_all.gather(1, batch["call"][idx][:, None]).squeeze(1)
                entropy = entropy - (c_logp_all.exp() * c_logp_all.clamp(min=-30)).sum(-1).mean()
            ratio = (logp - batch["logp"][idx]).exp()
            a = adv[idx]
            pi_loss = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()

            # trump head (one decision per hand)
            tidx = t_perm[i * t_chunk:(i + 1) * t_chunk]
            t_logp_all = actor.trump_logits(batch["t_obs"][tidx]).log_softmax(-1)
            t_logp = t_logp_all.gather(1, batch["t_action"][tidx][:, None]).squeeze(1)
            t_ratio = (t_logp - batch["t_logp"][tidx]).exp()
            ta = t_adv[tidx]
            t_loss = -torch.min(t_ratio * ta, t_ratio.clamp(1 - args.clip, 1 + args.clip) * ta).mean()
            t_entropy = -(t_logp_all.exp() * t_logp_all).sum(-1).mean()

            loss = (pi_loss - ent_coef * entropy + 0.1 * (t_loss - ent_coef * t_entropy)
                    + args.aux * aux_loss + args.cf_coef * cf_loss)
            opt_a.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt_a.step()

            cidx = perm_c[i * args.minibatch:(i + 1) * args.minibatch]
            c_obs, c_extra = batch["obs"][cidx], batch["extra"][cidx]
            if args.swap_critic:  # an equivalent position: same value, more varied inputs
                src, inv, _ = random_side_suits(c_obs.shape[0], dev)
                c_obs = swap_obs(c_obs, src, inv)
                c_extra = swap_cards(c_extra.view(-1, 40, 3), src).reshape(c_extra.shape)
            value = critic(c_obs, c_extra)
            v_loss = F.mse_loss(value, batch["ret"][cidx])
            opt_c.zero_grad(set_to_none=True)
            v_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt_c.step()

            with torch.no_grad():
                logs["pi_loss"] += pi_loss.item()
                logs["v_loss"] += v_loss.item()
                logs["entropy"] += entropy.item()
                logs["belief_nll"] += aux_loss.item()
                logs["kl"] += (batch["logp"][idx] - logp).mean().item()
                logs["clipfrac"] += ((ratio - 1).abs() > args.clip).float().mean().item()
            steps += 1
    logs = {k: v / steps for k, v in logs.items()}
    ret, val = batch["ret"], batch["value"]
    logs["explained_var"] = (1 - (ret - val).var() / ret.var()).item()
    return logs


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    dev = pick_device(args.device)
    run_dir = RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    start = args.resume or args.init
    payload = read_checkpoint(start, dev) if start else None
    # a resumed run keeps the shape and inputs of its checkpoint
    if args.resume:
        actor, critic = Actor(**payload["actor_cfg"]), Critic(**payload["critic_cfg"])
    else:
        actor = Actor(args.width, args.blocks, read=args.read, calls=args.calls)
        critic = Critic(args.critic_width or args.width, args.critic_blocks or args.blocks, calls=args.calls)
    actor, critic = actor.to(dev), critic.to(dev)
    if args.busso > 0 and not actor.calls:
        raise SystemExit("--busso needs a network with calls (--calls)")
    start_iter = 0
    if payload is not None:
        actor.load_state_dict(payload["actor"], strict=False)
        critic.load_state_dict(payload["critic"])
    if args.resume:
        start_iter = payload["meta"].get("iter", 0)
    opt_a = torch.optim.Adam(actor.parameters(), lr=args.lr, eps=1e-5)
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr, eps=1e-5)
    if args.resume and "optim" in payload:
        opt_a.load_state_dict(payload["optim"]["actor"])
        opt_c.load_state_dict(payload["optim"]["critic"])
    elif args.resume:
        print("warning: checkpoint has no optimizer state, the optimizers start fresh", flush=True)
    env = VecEnv(args.envs, device=dev, seed=args.seed, truthful=not args.bluff)
    heuristic = HeuristicAgent()
    rival = NNAgent(load_checkpoint(args.eval_vs, dev), greedy=True) if args.eval_vs else None
    opponent = NNAgent(load_checkpoint(args.opponent, dev), greedy=True) if args.opponent else None
    log_path = run_dir / "log.jsonl"
    t0 = time.time()
    print(f"run={args.run} device={dev} envs={args.envs} actor_params="
          f"{sum(p.numel() for p in actor.parameters()):,}", flush=True)

    for it in range(start_iter, args.iters):
        t_iter = time.time()
        frac = it / max(1, args.iters - 1)
        lr = args.lr_final + 0.5 * (args.lr - args.lr_final) * (1 + math.cos(math.pi * frac))
        ent_coef = args.ent + (args.ent_final - args.ent) * frac
        for opt in (opt_a, opt_c):
            for group in opt.param_groups:
                group["lr"] = lr

        actor.eval(); critic.eval()
        if opponent is not None:
            batch, stats = collect_vs(env, actor, critic, args.lam, opponent)
        else:
            batch, stats = collect(env, actor, critic, args.lam, args.cf, args.busso, args.busso_practice)
        actor.train(); critic.train()
        logs = ppo_update(batch, actor, critic, opt_a, opt_c, args, ent_coef)
        del batch

        row = {"iter": it + 1, "hands": (it + 1 - start_iter) * args.envs, "time": time.time() - t0,
               "lr": lr, "ent_coef": ent_coef, **logs, **stats}
        if (it + 1) % args.eval_every == 0 or it == start_iter:
            actor.eval()
            res = play_duplicate(NNAgent(actor, greedy=True), heuristic, args.eval_deals, device=dev, seed=12345)
            row["vs_heuristic"] = res["margin"]
            row["vs_heuristic_se"] = res["se"]
            line = (f"it {it + 1:5d} | {row['time'] / 60:6.1f} min | {(it + 1) * args.envs / 1e6:6.2f}M hands | "
                    f"ent {logs['entropy']:.3f} | belief {logs['belief_nll']:.3f} | EV {logs['explained_var']:.3f} | kl {logs['kl']:.4f} | "
                    f"vs heuristic {res['margin']:+.2f} ± {1.96 * res['se']:.2f}")
            if rival is not None:
                res = play_duplicate(NNAgent(actor, greedy=True), rival, args.eval_deals, device=dev, seed=12345)
                row["vs_rival"] = res["margin"]
                row["vs_rival_se"] = res["se"]
                line += f" | vs {Path(args.eval_vs).parent.name}/{Path(args.eval_vs).stem} {res['margin']:+.2f} ± {1.96 * res['se']:.2f}"
            if "busso_answer" in stats:
                line += (f" | busso said {stats['busso_said']:.0%}, true {stats['busso_true']:.0%}, "
                         f"answered {stats['busso_answer']:.0%}, led back {stats['busso_lead_back']:.0%}")
            print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        if (it + 1) % args.save_every == 0 or it + 1 == args.iters:
            optim = {"actor": opt_a.state_dict(), "critic": opt_c.state_dict()}
            save_checkpoint(run_dir / f"ckpt_{it + 1:05d}.pt", actor, critic, optim, iter=it + 1)
            save_checkpoint(run_dir / "latest.pt", actor, critic, optim, iter=it + 1)
        # The batch size changes every iteration, so the allocator's cache fragments and grows
        # over a long run; hand the cached blocks back (results do not change).
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        elif dev.type == "mps":
            torch.mps.empty_cache()
        if args.duty < 1.0:
            time.sleep((time.time() - t_iter) * (1.0 - args.duty) / max(args.duty, 0.05))


if __name__ == "__main__":
    main()
