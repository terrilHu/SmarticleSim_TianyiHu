# FAQ: questions a newcomer asks

Answers are taken from the code as of 2026-11-27 (branch `realtime_demo`). Items
marked **OPEN** cannot be answered from the code and need input from whoever ran
the hardware experiments.

---

## 1. What does the simulation simplify compared with the real robots?

### Geometry and dimension
- Top-down 2D. There is no gravity, floor contact, tipping, or out-of-plane
  motion. Robots can never stack or climb over each other.
- Each robot is three rigid rectangles: body 70 x 41 px, two arms 70 x 6 px,
  joined by `PivotJoint`s at the body ends (`smarticle.py:416-456`). The arms do
  not collide with their own body (`collide_bodies = False`).

### Floor friction is a velocity multiplier, not a contact force
Real robots slide on a floor. In 2D there is no floor, so before every physics
step the loop does (`simulation.py:722-730`):

    main_body.velocity         *= LIN_DAMP   # 0.8
    main_body.angular_velocity *= ANG_DAMP   # 0.8

- This is **viscous** drag (proportional to velocity), not Coulomb friction
  (constant magnitude, with a stick/slip threshold). A robot never "sticks";
  it only slows exponentially.
- It is **mass-independent**: heavy and light bodies decay at the same rate.
- It is **per step, so it depends on dt**: at `SIM_DT = 1/180 s` the time
  constant is `-dt / ln(0.8)` ≈ 25 ms, and a body keeps 0.8³ ≈ 51% of its
  velocity across one recorded frame. Changing `SIM_DT` without rescaling
  `LIN_DAMP` changes the physics.
- Only the **main body** is damped. Arms are slowed only through the joint.
- A movable ring gets the same damping (`RING_DAMPING_ENABLED`).
- The result is a strongly overdamped, nearly quasi-static system: motion comes
  from arm strokes pushing against neighbours and the wall, not from momentum.

### Contact
- Friction coefficients: body 10.0, arm 0.0, wall 0.9. pymunk **multiplies** the
  two coefficients of a contact pair, so body–body = 100, body–wall = 9, and
  **any contact involving an arm is frictionless**.
- Elasticity is 0 everywhere (perfectly inelastic).
- Rigid shapes, no compliance, no continuous collision detection.

### Actuation
- Each joint is a `SimpleMotor` (a velocity constraint) capped at
  `MAX_MOTOR_TORQUE_NOM = 3e7` (`smarticle.py:465-468`). It is not a DC-motor
  model: no gearbox, back-EMF, current limit, backlash or servo deadband.
- Commanded rate = feed-forward + `KP_NOM (60) * angle error`
  (`smarticle.py:586`), then soft-clamped with `8 * tanh(rate / 8)` rad/s
  (`RATE_LIM`, `simulation.py:719`). Joint limit ±95° (`RotaryLimitJoint`).
- The clamp affects every gait in the paper set. Peak commanded joint speed
  `A·2πf`:

  | gait | A | f | peak commanded | after tanh |
  |---|---|---|---|---|
  | x16 | π/12 | 3 Hz | 4.9 rad/s | 4.4 rad/s |
  | x34 | π/4 | 2 Hz | 9.9 rad/s | 6.8 rad/s |
  | x62 | π/2 | 1 Hz | 9.9 rad/s | 6.8 rad/s |

  The P term recovers part of the shortfall, so the delivered amplitude is
  measured, not calculated: in the `1014_sweep` pilot, 23 of 48 patterns
  reached less than 93% of the commanded amplitude and were dropped.
  `gait_probe.py` records the delivered amplitude.

### Things the real robots have and the sim does not
- Robot-to-robot spread in parameters. Everything is identical unless
  `ENABLE_PARAMETER_JITTER` or `ENABLE_HETEROGENEOUS_BODIES` is turned on.
  Both are off by default.
- Battery sag, wireless command latency, and dropped commands. A runtime gait
  switch takes effect at the robot's next zero phase (see `gait.py`).
- Tracking noise. The strategy layer (`strategy.py`) groups robots from exact
  positions every 0.25 s of sim time.
- **OPEN:** how the real side senses positions, and with what delay.

### Other sim-only ingredients
- A random initial impulse on every main body (`simulation.py:342`), and a 1 s
  warm-up ramp of the joint angles (`WARMUP_STEPS = 180`).
- Velocity caps: `V_MAX = 900 px/s`, `W_MAX = 35 rad/s`.

### Config parameters that are not used
`SPACE_DAMPING`, `SPACE_ITERATIONS` and `COLLISION_SLOP` in `config.py` are not
read by the simulation loop. `simulation.py:291-293` hard-codes
`iterations = 60` and `collision_slop = 0.06`, and takes `space.damping` from
`SPACE_DAMP` (1.0 = none). Editing the unused parameters changes nothing.

---

## 2. Units

| quantity | unit | notes |
|---|---|---|
| length | px (pymunk has no units) | body 70 x 41, arm 70 x 6. Half-span `L_s = (70 + 2·70)/2 = 105 px` |
| arena | px | inner radius 245 px at N=17, scaled by √(N/17) so the packing fraction stays ≈ 0.335 |
| time | s, matching the real robots | `SIM_DT = 1/180 s`. Gait frequencies are in Hz. Recorded at 60 fps (3 physics steps per frame) |
| recorded time | s | the POS_ALL axis starts after warm-up, so it runs 1 s behind sim time |
| angle | rad internally | gait tables in `naming.py` |
| mass, torque | arbitrary | only ratios matter: body:arm = 172.14 : 6.40 ≈ 27:1. Ring:swarm mass ≈ 0.34 when the ring is movable |
| grouping threshold | px | `max_dist = 65 px = 0.62 L_s` |

**Converting px to cm:** the code has no calibration. The natural conversion is
by body length, `cm/px = L_s(real) / 105`.
**OPEN:** the real robot's half-span `L_s`, and whether the 70 : 41 : 70 : 6
proportions match the hardware.

Hardware videos are grouped with their own threshold, in pixels of the
1920-wide video (`GROUP_MAX_DIST` in that run's config snapshot; see
`analysis/real_group_plots.py`). That threshold is unrelated to the sim's 65 px.
**OPEN:** whether the two thresholds correspond to the same fraction of `L_s`.

**Gait code reminder:** `±XYZ`. X is the phase slot, Y the amplitude slot, Z the
frequency slot. So 862 = phase 2π, A = π/2, f = 1 Hz. The comment at
`config.py:286` ("pi*5/4, ... 3Hz") is wrong.

---

## 3. Steady-state drift diagnostic

Full text: [GROUP_STATS_METHOD.md](GROUP_STATS_METHOD.md), "Steady-state window".

- Window: `t >= 400 s` of a 500 s trial.
- For each trial, fit a straight line to the largest-group series inside the
  window. Express the slope as **percent of the window mean per 100 s**.
- Across trials, take the mean drift and its SEM. Then
  `drift_sigma = |drift| / drift_sem`.
- `status`:
  - `lower_bound` if `drift_sigma >= 2`: still rising, so the reported value
    understates the steady state
  - `marginal` if `1 <= drift_sigma < 2`
  - `steady` otherwise
- `drift_sigma` is stored as a number, so a different cutoff can be applied
  without recomputing.
- Example: in `1014_sweep`, 15° / 0.5 Hz still drifts about +30% per 100 s
  inside the window, while 15° / 4 Hz is flat.
- Related point: the statistical sample is the trial, not the frame. The
  autocorrelation time is about 27 s at N=100, and treating frames as
  independent gave error bars 59x too small.

---

## 4. How much do initial conditions (ICs) matter?

Tested 2026-11-06: two-way ANOVA (condition + IC) on 30 catalyst conditions at
N=500 x ICs 11-15, 500 s (`1029_test_catalyst`, `1105_catalyst_amount_xend`).
The ICC is the share of variance due to the IC.

**IC effect on share of robots in groups ≥ 6:**

| window | ICC | p |
|---|---|---|
| 0-50 s | .18 | <.001 |
| 50-100 s | .07 | .014 |
| 200-300 s | 0 | .44 |
| last 100 s | 0 | .87 |

- Share in groups ≥ 3 keeps an IC effect through 200-300 s (ICC .09, p=.005),
  then none in the last 100 s (p=.79).
- Whole-run group lifetime, splits/min and merges/min show no IC effect
  (p = .45, .17, .23).
- By gait: gait 16 (small amplitude) remembers its IC longest. Its ≥ 6 ICC is
  .45 / .27 / .14 at 0-50 / 50-100 / 100-200 s. Gaits 34 and 62 have a weak
  effect after 50 s. No gait shows a significant effect in the last 100 s, but
  the upper bounds are wide (.38-.57).

**Consequences:**
- In the last 100 s, pairing conditions by IC gains nothing: the paired and
  unpaired SD of the difference are equal. For early-window comparisons, keep
  same-IC blocks.
- Power comes from the trial count. Residual SD of share ≥ 6 is about 3.1-3.6
  points. Approximate trials per arm for 80% power:

  | difference to detect | trials per arm |
  |---|---|
  | 2 points | ~40-50 |
  | 3 points | ~18-24 |
  | 5 points | ~7-10 |
  | 10 points | ~3-5 |

- A long trial cannot be split into independent replicates: adjacent 100 s
  windows correlate at r ≈ .70.
- Shortening trials to 300 s gives about the same signal-to-noise per CPU hour,
  with 4 of 24 effect signs flipped. It is not worth it.
- **Not yet separated:** the IC x condition interaction (only one run per cell),
  and spatial metrics.

Note: "same IC" repeats still differ, because `run_trial` never applies its
`seed` argument and nothing on the run path calls `random.seed`. The unseeded
draws are the initial impulse, random initial phases (X = 0), and the
`COMMAND_ARRAY` shuffle. With `random` seeded, a 10 s N=500 run was
byte-identical across processes (`verify_regression.py` seeds this way). The
seed therefore does not confound the analysis above.
