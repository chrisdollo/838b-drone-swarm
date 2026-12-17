"""Compiled vs eager rollout9e on a GPU (E1 with a non-zero image branch, and E2): same flights, same loss, and
time per training iteration.  PYTHONPATH=. python scripts/check_compiled9e.py"""
import math, time, numpy as np, torch
from swarm import dataset9
from swarm.config import load_config
from swarm.phase9e import rollout9e
from swarm.train10 import loss10
from swarm.train9e import DEFAULTS, RUNS, make_policy, _gen

dev = torch.device("cuda")
print(torch.cuda.get_device_name(), flush=True)
for run in ["E1", "E2"]:
    cfg = load_config(**{**DEFAULTS, **RUNS[run]})
    torch.manual_seed(0)
    pol = make_policy(run, cfg).to(dev)
    if run == "E1":
        torch.nn.init.normal_(pol.img_fc.weight, std=1e-3)
    t = time.time(); sc, _ = _gen(np.random.default_rng(0).bit_generator.state, cfg); tg = time.time() - t
    sc = dataset9.to_device(sc, dev)
    decay = math.exp(-cfg.train.decay_alpha * cfg.sim.dt)
    out = {}
    for comp in [False, True]:
        ts = []
        for rep in range(4):
            pol.zero_grad(); torch.cuda.synchronize(); t = time.time()
            fl = rollout9e(pol, sc, cfg.sim, cfg.phase9, grad_decay=decay, noise=False, compiled=comp)
            loss, _ = loss10(fl, sc, cfg); loss.backward()
            torch.cuda.synchronize(); ts.append(time.time() - t)
        g = torch.cat([p.grad.flatten() for p in pol.parameters() if p.grad is not None])
        out[comp] = (fl.pos.detach(), loss.item(), g, np.mean(ts[1:]), ts[0])
    (pe, le, ge, te, _), (pc, lc, gc, tc, t0) = out[False], out[True]
    step1 = (pe[:, 1] - pc[:, 1]).abs().max().item()
    print(f"{run}: eager {te:.2f} s/it, compiled {tc:.2f} s/it (x{te / tc:.1f}; first compiled {t0:.0f} s); "
          f"scene generation {tg:.2f} s (hidden by the background process). "
          f"step-1 pos diff {step1:.1e}, final pos max diff {(pe - pc).abs().max().item():.1e} m, "
          f"loss {le:.5f} vs {lc:.5f}, grad cosine {torch.nn.functional.cosine_similarity(ge, gc, 0).item():.4f}",
          flush=True)
