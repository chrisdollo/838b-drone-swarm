"""Have a look at Crazyflow: 16 Crazyflies take off, form a circle, rotate it, and land.

    ~/.venvs/crazyflow/bin/python scripts/crazyflow_look.py
    (if no window opens on macOS: ~/.venvs/crazyflow/bin/mjpython scripts/crazyflow_look.py)

Close the window or press Ctrl+C to stop.
"""

import time

import numpy as np
from crazyflow import Control, Sim

N, HEIGHT, RADIUS = 16, 1.0, 1.2

sim = Sim(n_drones=N, control=Control.state)
sim.reset()
start = np.asarray(sim.data.states.pos)[0]        # default grid on the floor
steps = sim.freq // sim.control_freq                # physics steps per control step
dt = 1 / sim.control_freq


def target(t: float) -> np.ndarray:
    """Desired positions [N, 3] at time t (s)."""
    ang = 2 * np.pi * np.arange(N) / N
    if t < 3:                                       # take off above the grid
        return start + [0, 0, HEIGHT * min(t / 2, 1)]
    if t < 6:                                       # move into a circle
        circle = np.c_[RADIUS * np.cos(ang), RADIUS * np.sin(ang), np.full(N, HEIGHT)]
        a = min((t - 3) / 2, 1)
        return (1 - a) * (start + [0, 0, HEIGHT]) + a * circle
    if t < 14:                                      # rotate the circle
        a = ang + 0.4 * (t - 6)
        return np.c_[RADIUS * np.cos(a), RADIUS * np.sin(a), np.full(N, HEIGHT)]
    a = ang + 0.4 * 8                               # land where they are
    return np.c_[RADIUS * np.cos(a), RADIUS * np.sin(a), np.full(N, HEIGHT * max(1 - (t - 14) / 2, 0.02))]


cmd = np.zeros((1, N, 16))
cmd[..., 12] = 1.0                                  # level attitude (quaternion x, y, z, w)
t = 0.0
try:
    while t < 17:
        tic = time.perf_counter()
        cmd[0, :, :3] = target(t)
        sim.state_control(cmd)
        sim.step(steps)
        sim.render()
        t += dt
        time.sleep(max(0.0, dt - (time.perf_counter() - tic)))   # roughly real time
except KeyboardInterrupt:
    pass
sim.close()
