# Phase 8: Realistic dynamics (lag, drag, gravity, full quadrotor)

**Status:** done 2026-12-12.
**Question:** the policies were trained on ideal point masses: commands take effect at once, and there is no drag and no gravity. Do they still work when the drones respond like real quadrotors?

## Motivation

The training simulator leaves out three things a real drone has. Its thrust follows commands with a delay, air drag slows it down, and it has to hold itself up against gravity with limited thrust. Phase 4's done-criterion also asks for the chosen policy to be checked in Crazyflow. This phase tests the two demo policies (2D Phase 4 w10 full, 3D Phase 7 B) both ways: each effect switched on alone in our own simulator, to see which one matters, and end to end in Crazyflow's full quadrotor model. Nothing is retrained.

## Setup (decided 2026-12-12)

**Our simulator with effects** ([swarm/realsim.py](../swarm/realsim.py), evaluation only). Physics steps at 1/60 s; the policy acts every 0.05 s, as in training. Values come from *Back to Newton's Laws* (Zhang et al., Methods II-B and Appendix S1) where the paper gives them. The rest come from the Crazyflie (`cf2x_L250`) as calibrated in Crazyflow:

| Effect | Model | Values | Source |
| --- | --- | --- | --- |
| Lag | Fixed delay, then an exponential moving average on the desired thrust acceleration (impulse response λ·e^(−λ(t−τ)) for t ≥ τ) | τ = 1/15 s, λ = 12 /s | Paper (calibrated on their drone) |
| Drag | a_drag = −θ₁‖v‖v − θ₂v | θ₂ = 0.46 /s; θ₁ = 0, 0.05, 0.1 /m | Form from the paper; θ₂ from the Crazyflie (0.01495 N/(m/s) ÷ 0.0328 kg); the paper gives no values, so θ₁ is swept |
| Gravity | Thrust acceleration f = a_cmd + g ẑ (gravity compensated, drag not), capped at 1.49 g | g = 9.81 m/s² | Crazyflie thrust 4 × 0.12 N ÷ (0.0328 kg × 9.81) |

The world is 3D; the 2D policy flies in a horizontal plane.

**Crazyflow** ([scripts/crazyflow_eval.py](../scripts/crazyflow_eval.py)). Crazyflow models 16 Crazyflies with full dynamics (attitude, motors, gravity) and the Mellinger position controller from the firmware. One "world" per scene. 2D: take off from the start positions to 1 m, then the policy steers x and y. 3D: the start box [−2, 2]³ is lifted by 2.5 m and the drones start hovering. Every 0.05 s the policy sees each drone's measured position and velocity. The controller tracks a reference point mass driven by the policy's accelerations: reference position, velocity, and the acceleration as feed-forward.

*Adapter fix.* The Phase 2 adapter set the setpoint to the measured state plus one step of motion, every step. That switches the controller's position and velocity feedback off. In 2D the absolute height setpoint hid this. In 3D, Crazyflow's deliberately mis-set controller mass (0.029 vs 0.0328 kg, with a PWM rescale) then made every drone climb at about 2 m/s², and coverage was 0%. Tracking a reference trajectory fixes it and is how a setpoint is normally flown.

Both test sets: 2D 115 scenes, 3D 190 scenes, 10 s flights, N = 16.

## Results

**Each effect, our simulator** (test sets; contact = scenes where a pair gets closer than 10 cm; [figures/phase8/realistic.json](figures/phase8/realistic.json), [scripts/eval_realistic.py](../scripts/eval_realistic.py)):

| Setting | 2D w10: coverage | formed | time to form | contact | closest (median) | 3D B: coverage | formed | time to form | contact | closest (median) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Training simulator | 98.9% | 90% | 3.80 s | 0.9% | 20.2 cm | 98.1% | 89% | 5.45 s | 2.6% | 20.1 cm |
| Ideal, 1/60 s step | 98.7% | 90% | 3.75 s | 3.5% | 20.1 cm | 98.2% | 89% | 5.60 s | 3.2% | 19.4 cm |
| Lag (paper) | 99.0% | 92% | 4.12 s | **34.8%** | 13.7 cm | 97.8% | 86% | 6.20 s | **26.3%** | 14.1 cm |
| Drag θ₂ 0.46 | 98.5% | 90% | 4.30 s | 0% | 21.0 cm | 97.2% | 83% | 5.55 s | 0% | 21.5 cm |
| Drag θ₂ 0.46, θ₁ 0.05 | 98.3% | 87% | 4.30 s | 0% | 21.0 cm | 97.4% | 82% | 5.75 s | 0% | 21.6 cm |
| Drag θ₂ 0.46, θ₁ 0.10 | 98.4% | 89% | 4.38 s | 0% | 21.1 cm | 97.0% | 82% | 5.75 s | 0% | 21.7 cm |
| Gravity, thrust ≤ 1.49 g | 98.7% | 90% | 3.75 s | 3.5% | 20.1 cm | 98.2% | 89% | 5.60 s | 3.2% | 19.4 cm |
| All, θ₁ 0 | 98.3% | 88% | 4.55 s | 3.5% | 19.9 cm | 97.2% | 82% | 5.90 s | 2.1% | 18.9 cm |
| All, θ₁ 0.05 | 97.1% | 87% | 4.58 s | 2.6% | 19.9 cm | 97.3% | 83% | 5.93 s | 1.1% | 19.4 cm |
| All, θ₁ 0.10 | 98.0% | 89% | 4.70 s | 2.6% | 19.9 cm | 97.2% | 83% | 6.25 s | 0.5% | 19.8 cm |

**Crazyflow, full quadrotor** ([figures/phase8/](figures/phase8/)):

| Test set | Crazyflow: coverage | formed | contact | closest (median) | Training simulator: coverage | formed | contact |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2D w10 (115 scenes) | **99.1%** | 95% | 4.3% | 19.7 cm | 98.9% | 90% | 0.9% |
| 3D B (190 scenes) | **97.9%** | 87% | 4.2% | 19.3 cm | 98.1% | 89% | 2.6% |

All drones were still flying after 10 s in every scene.

**Findings.**
1. **Both policies transfer.** In every setting, coverage stays within 2 points of the training simulator. In Crazyflow it is 99.1% (2D) and 97.9% (3D), and no drone crashed. Phase 4's Crazyflow check is done.
2. **Lag is the effect that matters, and it hits safety, not coverage.** With the paper's 1/15 s delay and smoothing, the swarm still forms the shape (99.0% / 97.8%). But drones respond late when they are about to cross, and contact jumps to 35% (2D) and 26% (3D) of scenes, with the median closest pair falling from 20 cm to 14 cm. Phase 4's contact term was learned under instant response.
3. **Drag helps safety and costs speed.** Drag damps every motion, so contact drops to 0%. Shapes form up to 0.6 s later in 2D, and coverage falls by up to 1.2 points (more in 3D). The quadratic term changes little at the speeds these flights reach.
4. **Gravity changes nothing here.** The policy asks for at most 2 m/s², so the thrust needed (at most 1.2 g) is always under the Crazyflie's 1.49 g, and an exactly compensated point mass behaves as without gravity. It would matter with harder manoeuvres or a heavier drone.
5. **Together, drag cancels most of lag's effect on contact:** 2.6–3.5% contact in 2D and 0.5–2.1% in 3D. Formation is 0.5–0.9 s slower than in the training simulator, at 97–98% coverage. Crazyflow, whose position controller adds its own feedback and damping, lands in the same place: 4% contact.
6. **Contact counts are sensitive to small changes.** Only the integration step changes between the training simulator and the ideal 1/60 s step, and 2D contact still goes from 1 to 4 of 115 scenes. Differences of a few scenes are within this noise.

**What this suggests.** The paper's answer to lag is to train with it: their simulator includes the delay and filter, and randomizes drag. A short fine-tune with lag (and randomized drag) switched on in the differentiable simulator would likely bring contact under lag back down. It isn't done yet.
