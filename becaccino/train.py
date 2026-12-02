"""Self-play PPO with an oracle critic for Becaccino.

* One actor network plays all four seats (only ever sees its own information set).
* A separate critic sees all four hands ("perfect-information training, imperfect-
  information execution").  It absorbs the luck of the deal, so advantages are low
  variance and credit assignment is fast.  The critic is never needed to play.
* Reward = hand points difference (floor(units/3), exactly what the scoreboard adds),
  delivered trick by trick, normalised by 11.
* The trump choice is one more action of the same policy: the chooser's hand is encoded
  under each of the 4 candidate trumps and a scalar head scores each candidate.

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

from .agents import HeuristicAgent, NNAgent, trump_candidates
from .arena import play_duplicate
from .device import pick_device
from .nets import Actor, Critic, save_checkpoint
from .venv import ACTOR_DIM, CRITIC_EXTRA, VecEnv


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
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--critic-width", type=int, default=0, help="0 = same as --width")
    p.add_argument("--critic-blocks", type=int, default=0, help="0 = same as --blocks")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-deals", type=int, default=4000)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--resume", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = library default)")
    p.add_argument("--duty", type=float, default=1.0,
                   help="fraction of the time spent computing; below 1 the trainer pauses after every "
                        "iteration so the machine stays usable for other work")
    return p.parse_args()


@torch.no_grad()
def collect(env: VecEnv, actor: Actor, critic: Critic, lam: float):
    n, dev = env.N, env.device
    env.reset()

    # ---- trump choice
    cand_actor, cand_obs, cand_extra = trump_candidates(env)
    t_logits = actor.trump_logits(cand_actor)
    t_probs = t_logits.softmax(-1)
    t_action = torch.multinomial(t_probs, 1, generator=env.gen).squeeze(1)
    t_logp = t_logits.log_softmax(-1).gather(1, t_action[:, None]).squeeze(1)
    cand_v = critic(cand_obs.view(n * 4, -1), cand_extra.view(n * 4, -1)).view(n, 4)
    chooser_sign = 1.0 - 2.0 * (env.cur % 2).float()
    baseline0 = chooser_sign * (t_probs * cand_v).sum(-1)  # team-0 frame, action independent
    env.choose_trump(t_action)

    # ---- card play
    obs_b = torch.empty(40, n, ACTOR_DIM, device=dev)
    extra_b = torch.empty(40, n, CRITIC_EXTRA, device=dev)
    legal_b = torch.empty(40, n, 40, device=dev, dtype=torch.bool)
    act_b = torch.empty(40, n, device=dev, dtype=torch.long)
    logp_b = torch.empty(40, n, device=dev)
    v0_b = torch.empty(41, n, device=dev)  # critic value in the team-0 frame
    sign_b = torch.empty(40, n, device=dev)
    rew_b = torch.empty(40, n, device=dev)
    v0_b[40] = 0.0
    for t in range(40):
        obs, extra, legal = env.observe()
        logits = actor(obs, legal)
        logp_all = logits.log_softmax(-1)
        action = torch.multinomial(logp_all.exp(), 1, generator=env.gen).squeeze(1)
        sign = 1.0 - 2.0 * (env.cur % 2).float()
        obs_b[t], extra_b[t], legal_b[t], act_b[t] = obs, extra, legal, action
        logp_b[t] = logp_all.gather(1, action[:, None]).squeeze(1)
        v0_b[t] = sign * critic(obs, extra)
        sign_b[t] = sign
        rew_b[t] = env.step(action).float() / 33.0
    pts = env.points().float()
    units = env.units.float()
    # make the total return exactly (points0 - points1) / 11
    rew_b[39] += (pts[:, 0] - pts[:, 1]) / 11.0 - (units[:, 0] - units[:, 1]) / 33.0

    # ---- GAE(lambda), gamma = 1, in the team-0 frame (zero-sum between the two teams)
    adv0 = torch.empty(40, n, device=dev)
    last = torch.zeros(n, device=dev)
    for t in reversed(range(40)):
        delta = rew_b[t] + v0_b[t + 1] - v0_b[t]
        last = delta + lam * last
        adv0[t] = last
    ret = sign_b * (adv0 + v0_b[:40])   # value target in the actor's frame
    adv = sign_b * adv0
    t_adv = chooser_sign * ((v0_b[0] - baseline0) + lam * adv0[0])

    flat = lambda x: x.reshape(40 * n, *x.shape[2:])  # noqa: E731
    batch = {
        "obs": flat(obs_b), "extra": flat(extra_b), "legal": flat(legal_b), "action": flat(act_b),
        "logp": flat(logp_b), "adv": flat(adv), "ret": flat(ret), "value": flat(sign_b * v0_b[:40]),
        "t_obs": cand_actor, "t_action": t_action, "t_logp": t_logp, "t_adv": t_adv,
    }
    stats = {"points0": pts[:, 0].mean().item(), "chooser_points": (pts[:, 0] * (chooser_sign > 0) + pts[:, 1] * (chooser_sign < 0)).mean().item()}
    return batch, stats


def ppo_update(batch, actor, critic, opt_a, opt_c, args, ent_coef):
    n_samples = batch["obs"].shape[0]
    dev = batch["obs"].device
    multi = batch["legal"].sum(1) > 1
    multi_idx = multi.nonzero().squeeze(1)
    adv = batch["adv"]
    adv = (adv - adv[multi].mean()) / (adv[multi].std() + 1e-8)
    t_adv = batch["t_adv"]
    t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)
    logs = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "kl": 0.0, "clipfrac": 0.0, "belief_nll": 0.0}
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
        for i in range(n_mb):
            idx = perm_a[i * a_chunk:(i + 1) * a_chunk]
            logits, belief = actor.policy_and_belief(batch["obs"][idx], batch["legal"][idx])
            logp_all = logits.log_softmax(-1)
            # auxiliary task: predict which other player holds each card that is still hidden
            holder = batch["extra"][idx].view(-1, 40, 3)
            hidden = holder.sum(-1)
            aux = -(belief.log_softmax(-1) * holder).sum(-1).sum(-1) / hidden.sum(-1).clamp(min=1)
            aux_loss = aux.mean()
            logp = logp_all.gather(1, batch["action"][idx][:, None]).squeeze(1)
            ratio = (logp - batch["logp"][idx]).exp()
            a = adv[idx]
            pi_loss = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
            entropy = -(logp_all.exp() * logp_all.clamp(min=-30)).sum(-1).mean()

            # trump head (one decision per hand)
            tidx = t_perm[i * t_chunk:(i + 1) * t_chunk]
            t_logp_all = actor.trump_logits(batch["t_obs"][tidx]).log_softmax(-1)
            t_logp = t_logp_all.gather(1, batch["t_action"][tidx][:, None]).squeeze(1)
            t_ratio = (t_logp - batch["t_logp"][tidx]).exp()
            ta = t_adv[tidx]
            t_loss = -torch.min(t_ratio * ta, t_ratio.clamp(1 - args.clip, 1 + args.clip) * ta).mean()
            t_entropy = -(t_logp_all.exp() * t_logp_all).sum(-1).mean()

            loss = (pi_loss - ent_coef * entropy + 0.1 * (t_loss - ent_coef * t_entropy)
                    + args.aux * aux_loss)
            opt_a.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt_a.step()

            cidx = perm_c[i * args.minibatch:(i + 1) * args.minibatch]
            value = critic(batch["obs"][cidx], batch["extra"][cidx])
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
    run_dir = Path(__file__).resolve().parents[1] / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    actor = Actor(args.width, args.blocks).to(dev)
    critic = Critic(args.critic_width or args.width, args.critic_blocks or args.blocks).to(dev)
    start_iter = 0
    if args.resume:
        payload = torch.load(args.resume, map_location=dev, weights_only=False)
        actor.load_state_dict(payload["actor"], strict=False)
        critic.load_state_dict(payload["critic"])
        start_iter = payload["meta"].get("iter", 0)
    opt_a = torch.optim.Adam(actor.parameters(), lr=args.lr, eps=1e-5)
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr, eps=1e-5)
    if args.resume and "optim" in payload:
        opt_a.load_state_dict(payload["optim"]["actor"])
        opt_c.load_state_dict(payload["optim"]["critic"])
    elif args.resume:
        print("warning: checkpoint has no optimizer state, the optimizers start fresh", flush=True)
    env = VecEnv(args.envs, device=dev, seed=args.seed)
    heuristic = HeuristicAgent()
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
        batch, stats = collect(env, actor, critic, args.lam)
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
            print(f"it {it + 1:5d} | {row['time'] / 60:6.1f} min | {(it + 1) * args.envs / 1e6:6.2f}M hands | "
                  f"ent {logs['entropy']:.3f} | belief {logs['belief_nll']:.3f} | EV {logs['explained_var']:.3f} | kl {logs['kl']:.4f} | "
                  f"vs heuristic {res['margin']:+.2f} ± {1.96 * res['se']:.2f}", flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        if (it + 1) % args.save_every == 0 or it + 1 == args.iters:
            optim = {"actor": opt_a.state_dict(), "critic": opt_c.state_dict()}
            save_checkpoint(run_dir / f"ckpt_{it + 1:05d}.pt", actor, critic, optim, iter=it + 1)
            save_checkpoint(run_dir / "latest.pt", actor, critic, optim, iter=it + 1)
        if args.duty < 1.0:
            time.sleep((time.time() - t_iter) * (1.0 - args.duty) / max(args.duty, 0.05))


if __name__ == "__main__":
    main()
