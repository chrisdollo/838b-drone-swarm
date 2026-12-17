"""Phase 3 RL baseline: PPO with a shared decentralized actor and a centralized critic (MAPPO-style).

    uv run python -m swarm.ppo --out runs/phase3_ppo/seed0 --resume           # settings: configs/default.yaml, ppo:

Same task as the Phase 2 policy, only the optimizer differs:
  actor      exactly the Phase 2 network and observation (policy.*, 110 inputs, 2 x 64 SiLU). During training the
             pre-squash output r is the mean of a Gaussian with a learned per-axis std; the applied command is
             a_max * tanh(u), u ~ N(r, std). Evaluation uses the mean, i.e. a_max * tanh(r), so the saved
             best.pt is a plain Policy and loads with swarm.policy.load_policy.
  critic     centralized (training only): V(scene, t) = rho(mean_i phi([obs_i, t/T])). Each obs_i already holds
             the whole scene relative to drone i, so the mean over drones sees everything.
  reward     team reward, shared by all drones: minus the per-step terms of the Phase 2 loss,
               r_t = -(shape_t + w_coll coll_t + w_acc acc_t + w_jerk jerk_t) - [t = T] * T * w_stop |v_T|^2
             so sum_t r_t = -T * flight_loss (checked in tests). Rewards are divided by a running std of the
             discounted return.
  data       fresh training batches from swarm.dataset.train_batch, scenes_per_iter scenes per iteration;
             "flights" = iterations * scenes_per_iter, comparable to the policy's 40,000 * 32 = 1.28M.
  stopping   until validation coverage plateaus (no gain of min_delta for patience_flights) or max_flights.
             Full state saved to last.pt every ckpt_every iterations; --resume continues from it.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from swarm.config import ROOT, load_config
from swarm.dataset import load_or_build, train_batch
from swarm.losses import collision_penalty, hungarian_distance
from swarm.policy import make_policy, policy_observe
from swarm.sim import State, step
from swarm.train import evaluate


class Critic(nn.Module):
    """phi: [obs, t/T] -> 128 -> 128, mean over drones, rho: 128 -> 128 -> 1."""

    def __init__(self, obs_dim: int, h: int = 128):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(obs_dim + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.rho = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, obs: torch.Tensor, tfrac: torch.Tensor) -> torch.Tensor:
        """obs [..., N, D], tfrac [...] -> V [...]."""
        t = tfrac[..., None, None].expand(*obs.shape[:-1], 1)
        return self.rho(self.phi(torch.cat([obs, t], -1)).mean(-2)).squeeze(-1)


class RunningStd:
    """Running variance (Welford, batched) of the discounted return, to scale rewards."""

    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def update(self, x: torch.Tensor):
        x = x.double().flatten()
        n, mean, var = x.numel(), x.mean().item(), x.var(unbiased=False).item()
        tot = self.n + n
        delta = mean - self.mean
        self.m2 += var * n + delta ** 2 * self.n * n / tot
        self.mean += delta * n / tot
        self.n = tot

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / self.n) if self.n > 1 else 1.0


def step_rewards(pos, vel, acc, goals, cfg) -> torch.Tensor:
    """Team reward per step from a flight: pos, vel [B, T+1, N, 2], acc [B, T, N, 2] -> [B, T]."""
    lc, dt = cfg.loss, cfg.sim.dt
    p = pos[:, 1:]
    T = p.shape[1]
    shape = hungarian_distance(p, goals[:, None].expand(-1, T, -1, -1))                     # [B, T]
    coll = torch.stack([collision_penalty(p[:, t:t + 1], lc.d_min, lc.collision) for t in range(T)], 1)
    a2 = (acc ** 2).sum(-1).mean(-1)                                                        # [B, T]
    jerk = torch.zeros_like(a2)
    jerk[:, 1:] = (((acc[:, 1:] - acc[:, :-1]) / dt) ** 2).sum(-1).mean(-1) * T / (T - 1)   # the loss averages T - 1 pairs
    r = -(shape + lc.w_collision * coll + lc.w_acc * a2 + lc.w_jerk * jerk)
    r[:, -1] -= T * lc.w_stop * (vel[:, -1] ** 2).sum(-1).mean(-1)
    return r


def collect(actor, log_std, critic, batch, cfg, device):
    """One batch of flights with the stochastic actor. Returns per-step tensors (time first)."""
    goals, pos = batch["goals"].to(device), batch["start"].to(device)
    state = State(pos, torch.zeros_like(pos))
    T = cfg.sim.steps
    obs_l, u_l, logp_l, v_l, pos_l, vel_l, acc_l = [], [], [], [], [state.pos], [state.vel], []
    std = log_std.exp()
    with torch.no_grad():
        for t in range(T):
            obs = policy_observe(state.pos, state.vel, goals, actor.pcfg)                 # [B, N, D]
            mean = actor.net(obs)
            u = mean + std * torch.randn_like(mean)
            logp = torch.distributions.Normal(mean, std).log_prob(u).sum(-1)              # [B, N]
            v_l.append(critic(obs, torch.full(obs.shape[:1], t / T, device=device)))
            state, a = step(state, actor.a_max * torch.tanh(u), cfg.sim)
            obs_l.append(obs); u_l.append(u); logp_l.append(logp)
            pos_l.append(state.pos); vel_l.append(state.vel); acc_l.append(a)
    st = lambda xs: torch.stack(xs, 1)
    r = step_rewards(st(pos_l), st(vel_l), st(acc_l), goals, cfg)                           # [B, T]
    return dict(obs=torch.stack(obs_l), u=torch.stack(u_l), logp=torch.stack(logp_l),   # [T, B, ...]
                value=torch.stack(v_l), reward=r.T.contiguous())


def gae(reward, value, gamma, lam):
    """reward, value [T, B]; the flight ends at T (value after the last step = 0)."""
    T = reward.shape[0]
    adv = torch.zeros_like(reward)
    last = torch.zeros_like(reward[0])
    for t in reversed(range(T)):
        nxt = value[t + 1] if t + 1 < T else torch.zeros_like(value[0])
        delta = reward[t] + gamma * nxt - value[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + value


def discounted(reward, gamma):
    out, run = torch.zeros_like(reward), torch.zeros_like(reward[0])
    for t in reversed(range(reward.shape[0])):
        run = reward[t] + gamma * run
        out[t] = run
    return out


def train(cfg, seed: int, out_dir: Path, resume: bool = False, log_every: int = 10) -> dict:
    pc = cfg.ppo
    device = torch.device(pc.device if pc.device != "cuda" or torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    actor = make_policy(cfg.policy, cfg.sim.a_max).to(device)
    actor.pcfg = cfg.policy
    log_std = nn.Parameter(torch.full((2,), math.log(pc.init_std), device=device))
    critic = Critic(actor.net[0].in_features).to(device)
    opt = torch.optim.Adam([dict(params=list(actor.parameters()) + [log_std], lr=pc.lr_actor),
                            dict(params=critic.parameters(), lr=pc.lr_critic)])
    ret_std = RunningStd()
    val = load_or_build("val", cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = dict(seed=seed, device=str(device), scenes_per_iter=pc.scenes_per_iter, train=[], val=[], stopped_at=None)
    best, ref, ref_flights, it0, t0 = -1.0, -1.0, 0, 0, time.time()
    if resume and (out_dir / "last.pt").exists():
        ck = torch.load(out_dir / "last.pt", map_location=device, weights_only=False)
        actor.load_state_dict(ck["actor"]); critic.load_state_dict(ck["critic"]); opt.load_state_dict(ck["opt"])
        with torch.no_grad():
            log_std.copy_(ck["log_std"])
        ret_std.__dict__.update(ck["ret_std"])
        rng.bit_generator.state = ck["rng"]; torch.set_rng_state(ck["torch_rng"].cpu())
        log, best, ref, ref_flights, it0 = ck["log"], ck["best"], ck["ref"], ck["ref_flights"], ck["it"]
        t0 -= ck["elapsed"]
        print(f"[ppo {seed}] resumed at it {it0} ({it0 * pc.scenes_per_iter} flights, best {best:.3f})", flush=True)

    def save_last(it):
        torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(), opt=opt.state_dict(),
                        log_std=log_std.detach(), ret_std=dict(ret_std.__dict__), rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(), log=log, best=best, ref=ref, ref_flights=ref_flights,
                        it=it, elapsed=time.time() - t0), out_dir / "last.pt")

    max_iters = math.ceil(pc.max_flights / pc.scenes_per_iter)
    it = it0
    for it in range(it0, max_iters + 1):
        flights = it * pc.scenes_per_iter
        if it % pc.val_every == 0 and not (it == it0 and it0 > 0):
            actor.eval()
            v = evaluate(actor, val, cfg, device)["mean"]
            actor.train()
            log["val"].append(dict(it=it, flights=flights, **v))
            if v["coverage"] > best:
                best = v["coverage"]
                torch.save(dict(state_dict=actor.state_dict(), it=it, flights=flights, val=v,
                                policy=vars(cfg.policy)), out_dir / "best.pt")
            if v["coverage"] > ref + pc.min_delta:
                ref, ref_flights = v["coverage"], flights
            print(f"[ppo {seed}] it {it:6d}  flights {flights:8d}  val coverage {v['coverage']:.3f}  "
                  f"err {v['final_error']:.3f} m  coll {v['collisions']:.1f}  formed {v['formed']:.2f}  "
                  f"best {best:.3f}  std {log_std.exp().mean().item():.3f}  ({time.time() - t0:.0f}s)", flush=True)
            (out_dir / "log.json").write_text(json.dumps(log))
            if flights - ref_flights >= pc.patience_flights:
                log["stopped_at"] = it
                print(f"[ppo {seed}] plateau: no gain of {pc.min_delta} in {pc.patience_flights} flights", flush=True)
                break
        if it % pc.ckpt_every == 0 and it > it0:
            save_last(it)
        if it == max_iters:
            break

        batch = train_batch(rng, cfg)
        if batch["start"].shape[0] != pc.scenes_per_iter:
            raise ValueError("ppo.scenes_per_iter must equal train.batch (train_batch draws train.batch scenes)")
        roll = collect(actor, log_std, critic, batch, cfg, device)
        raw = roll["reward"]
        ret_std.update(discounted(raw, pc.gamma))
        reward = raw / (ret_std.std + 1e-8)
        adv, target = gae(reward, roll["value"], pc.gamma, pc.gae_lambda)               # [T, B]
        T, B, N, D = roll["obs"].shape
        tfrac = (torch.arange(T, device=device, dtype=torch.float32) / T)[:, None].expand(T, B)
        flat = lambda x: x.reshape(T * B, *x.shape[2:])
        obs, u, logp_old = flat(roll["obs"]), flat(roll["u"]), flat(roll["logp"])
        adv_f, target_f, tf = flat(adv), flat(target), flat(tfrac)
        adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-8)
        stats = dict(pi=0.0, v=0.0, kl=0.0, clipfrac=0.0)
        n_upd = 0
        for _ in range(pc.epochs):
            perm = torch.randperm(T * B, device=device)
            for idx in perm.chunk(pc.minibatches):
                mean = actor.net(obs[idx])                                                 # [m, N, 2]
                dist = torch.distributions.Normal(mean, log_std.exp())
                logp = dist.log_prob(u[idx]).sum(-1)                                       # [m, N]
                ratio = (logp - logp_old[idx]).exp()
                a = adv_f[idx][:, None]
                pi_loss = -torch.min(ratio * a, ratio.clamp(1 - pc.clip, 1 + pc.clip) * a).mean()
                v_loss = ((critic(obs[idx], tf[idx]) - target_f[idx]) ** 2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = pi_loss + pc.vf_coef * v_loss - pc.ent_coef * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + [log_std] + list(critic.parameters()),
                                         pc.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    stats["pi"] += pi_loss.item(); stats["v"] += v_loss.item()
                    stats["kl"] += (logp_old[idx] - logp).mean().item()
                    stats["clipfrac"] += ((ratio - 1).abs() > pc.clip).float().mean().item()
                n_upd += 1
        stats = {k: x / n_upd for k, x in stats.items()}
        ep_return = raw.sum(0).mean().item()                                               # = -T * flight loss
        log["train"].append(dict(it=it, flights=flights + B, ret=ep_return, family=batch["family"][0], **stats))
        if it % log_every == 0:
            print(f"[ppo {seed}] it {it:6d}  return {ep_return:9.2f} (loss {-ep_return / T:.4f})  "
                  f"kl {stats['kl']:.4f}  clip {stats['clipfrac']:.2f}  v {stats['v']:.3f}  {batch['family'][0]}",
                  flush=True)

    save_last(it)
    torch.save(dict(state_dict=actor.state_dict(), it=it, flights=it * pc.scenes_per_iter, policy=vars(cfg.policy)),
               out_dir / "final.pt")
    log["best_val_coverage"] = best
    log["minutes"] = (time.time() - t0) / 60
    (out_dir / "log.json").write_text(json.dumps(log))
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true", help="continue from out/last.pt if present")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. ppo.device=cpu ppo.max_flights=6400")
    a = ap.parse_args()
    over = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)
    cfg = load_config(**over)
    train(cfg, a.seed, Path(a.out) if a.out else ROOT / "runs" / "phase3_ppo" / f"seed{a.seed}", resume=a.resume)
