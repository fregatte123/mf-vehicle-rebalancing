# Paper vs. code: Jusup et al. (2026), TR-C 188:105705

Paper: *Scalable ride-sourcing vehicle rebalancing with service accessibility guarantee: A constrained mean-field reinforcement learning approach* (Shenzhen, 25×25 grid, T = 18 × 20 min, L = 18,000).
Code: this repository at commit `16a98a2` (branch `melbourne` created from `main`). The bugs marked 🔧 are fixed on `melbourne` (see §7); `main` keeps the as-published code.

Legend: ✅ matches · ⚠️ differs from the paper's text · 🐞 likely bug (verified where noted) · 🔧 fixed on `melbourne`

---

## 1. Model components

| Paper element | Code location | Status | Notes |
|---|---|---|---|
| State space S = [0,1]², 25×25 grid for measures (§5.1.2) | `envs/vehicle_repositioning_simultaneous.py` (`linspace_x/y`, `cell_centers`) | ✅ | Cell index = `x_idx * 25 + y_idx` (first coordinate is the major index). |
| Action a = (p, u), p ∈ [0,1], u ∈ [−1,1]², next state clamped to S (Eq. 4–5) | `models/policy.py` (`MFPolicy.forward`), `env.get_repositioned_states` | ✅ | Tanh output rescaled; p is the 3rd output. |
| Policy π(s, μ, δ, t): single net with time-step input (§5.2.2) | `MFPolicy`, `non_stationary: true` | ✅ | Input = 2 + 625 + 625 + 1. Time step fed as a raw integer (0–17), not normalised. |
| Hidden layers 512/256/256/64, Leaky-ReLU, Tanh, AdamW 5e-4 / wd 5e-4, grad-clip L2 = 1, 1,000 epochs, exploration decay 0.02 (Table 3) | `policy.py`, `gradient_descent.py`, configs | ✅ | |
| Post-activation batch norm "to prevent vanishing gradients" (§5.2.2) | `policy.py:128-130`, `gradient_descent.py:79-96` | ⚠️ (kept) | Rollouts always run with `policy.eval()`; `policy.train()` is only called before `backward()`. BatchNorm therefore never updates its running statistics and acts as a learnable affine layer. **Verified**: all four released checkpoints have `running_mean = 0`, `running_var = 1`, `num_batches_tracked = 0`. The comment says `track_running_stats=False` is set, but it isn't. **Not changed on `melbourne` (code left as published).** It is not a simple bug fix: every row of a policy batch shares the same μ, δ and t, so batch statistics would subtract their shared effect (in a numpy check, 35–55% of the change caused by a different μ or t was lost), and evaluation would differ from training. A per-row LayerNorm would be closer to the paper's intent, but that is a design change, not a fix. The misleading comment is also left as is. |
| Mean-field transition (Eq. 10–15): repositioned / matched / cruising split | `env.step` (train branch) | ✅ | Matched mass moves with the cell-level OD matrix (`mu_matched @ OD`). Repositioned and cruising mass is spread across cells with a Gaussian CDF (`_step_probabilistic`). |
| Available vehicles μᴬ = (1 − p) μ (Eq. 7) | `env.step` line ~287 | ✅ | |
| Noise ε_R, ε_C: truncated Gaussian σ = 0.0175 (≈ "within 500 m"), ε_M = 0 (§5.1.3) | train: `_step_probabilistic`; eval: `utils/transition.py:add_noise_to_states` | ⚠️ | **Training and evaluation use different noise models.** In the MF training model the Gaussian is untruncated (except at the map edge), so about 44% of a cell-centred mass leaves its cell each step. In evaluation the particle noise is truncated to the **current cell's bounds**, so a vehicle never leaves its cell because of noise. Cruising vehicles therefore diffuse during training but stay put during evaluation. Matched vehicles land uniformly inside the destination cell, not exactly on the destination point. |
| Reward r = ½(μᴹ(S) − D_JS(μ̄ᴬ‖δ̄) + 1) (Eq. 16–17) | `utils/reward.py` | ✅ / ⚠️ | Same structure. JS uses the natural log, so D_JS ∈ [0, ln 2], not [0, 1] as stated in the paper. |
| Accessibility h_w = −∫ w log(μ̄ᴬ + ε) (Eq. 18, 25) | `utils/entropy.py:18` | ⚠️ (paper typo) | The code uses the weighted Shannon entropy −Σ w·μ·log(μ + 1e-10), with h_max = log(#operational cells) = log 471. The paper's Appendix D values (x = 1.77 / 1.12 / −0.08 for p = 0.05 / 0.5 / 0.85) are reproduced exactly by `log(log 471 · (1 − p))`, so the code is what produced the paper's numbers. Eq. 18 as printed is missing the μ factor. |
| Constraint on μᴬ_{t+1} = (1 − p_{t+1}) μ_{t+1} (Eq. 20e/23a) | `reward.py` (`mu_matched_next + mu_cruising_next`), `alg/safe_mf_marl.py:274,300` | ⚠️ | The code evaluates the entropy on the vehicles that **did not reposition at t**, taken at t+1. It does not use the vehicles available at t+1 (which depend on π_{t+1}). Vehicles arriving from repositioning are excluded. The training constraint and the reported evaluation entropies/slacks (Fig. E.1) both use this proxy. |
| Log-barrier r + λ log(h − C), "guarantees h > C" (Eq. 23a, §4.3) | `reward.py:56-64` | ⚠️ | Implemented as `(r + λ·b) / 2`. Here `b = log(h − C) / log(h_max − C)` when it is positive, otherwise the raw log, and infeasible points (NaN) are set to −10. That makes it a **soft** penalty with zero gradient inside the infeasible region, so it is not a hard barrier. Table D.1's "log(h − C)" values appear to be this normalised quantity. |
| C = p · h_max, λ = 1, ε = 1e-10 | `safe_mf_marl.py:154-165` | ✅ | |
| Initial distribution μ₀ = αU + (1 − α)δ₀ (Eq. 24) | `env.__init__:66-71`, `bechmarks.py:265` | ⚠️ | Not computed in code. With `mu_init: demand`, μ₀ is read from the **last row** of `demand_matrix.npy` (α is baked into the data). The paper trains p = 0 with α = 1 and p > 0 with α = 0. All shipped configs use `demand`, and the released p = 0 checkpoints are tagged `_0u`. |
| Representative vehicles: 471 (one per operational zone) (Table 4) | `env.step:280` | ⚠️ | Policy optimisation uses all 625 cells, each with **one random point drawn once per episode** (not the midpoint described in App. A). Only the 471 operational cells feed the matching-classifier data (`valid_cells_mask`). |

## 2. Matching

| Paper element | Code location | Status | Notes |
|---|---|---|---|
| Simulator: bipartite assignment every minute, 20 rounds, 5-min max wait, ~850 m pickup radius (§5.1.4) | `models/matching_simulators.py` (`GlobalMatchingProcess`) | ✅ | Radius = 1.5 cells = 0.06 units ≈ 830 m on a 13.9 km side. Uses `scipy.optimize.linear_sum_assignment`; out-of-radius pairs are given cost 10 and then dropped. |
| Vehicles cruise during the 20 rounds | `matching_simulators.py:391, 676, 681` | 🐞🔧 | `scipy.stats.truncnorm(a, b, loc, scale)` expects **standardised** bounds, but absolute offsets are passed. **Verified**: the maximum step is about 8e-5 units (~1 m), so vehicles are effectively frozen during matching. The bounds should be `lower/scale` and `upper/scale`. |
| MFC: M̂ via optimal transport as min-cost flow, neighbours only, cruising cost 2 "≈ 40× the max neighbour distance" (§4.1, App. B) | `models/matching_models.py:OptimalTransport` | ⚠️🐞 | Two problems, both **verified on toy grids** (script below). |
| | `matching_models.py:148-153` | 🐞🔧 | **Matched share is computed relative to the flow entering the cell, not the cell's supply.** When supply exceeds demand (the usual case: 18k vehicles vs ~14k requests), the extra supply goes `source → dummy_sink` without being assigned to any cell. Every cell that matches anything then gets m = 1. Toy example: μᴬ = 0.5 and ρ = 0.05 in one cell gives m = 1.0, implying a matched mass of 0.5 (10× the demand). This affects **MFC only**: its internal model overstates matching. MFRL learns from the simulator instead. |
| | `matching_models.py:224, 238` | 🐞🔧 | Distances are in **cell-index units** (0, 1, √2), so a cruising cost of 2 is only 1.41× the diagonal, not ~35×. The solver can then prefer fewer matches. Toy example: supply at (1,1),(2,2) and demand at (2,2),(3,3) has a maximum matching of 0.2, but the code returns 0.1. Fix: use unit-square distances, or set the cruising cost above about (k+1)·√2 for the path lengths you care about. |
| | `matching_models.py` | ⚠️ | 1e15 × 1e6 integer scaling overflows int64 inside networkx's cost sum (runtime warning; the flow dict looked unaffected in the tests). OT is a numpy black box, so MF-BPTT gets **no gradient through m(μᴬ)** in MFC. The policy gradient only flows through (1 − p), μ and the JS term. |
| MFRL classifier: 5 layers 2056/1024/256/64/8, Leaky-ReLU, sigmoid, BCE, AdamW, wd 5e-4, buffer 10 episodes, 90/10 split, patience 30, min-improvement 1% (Table 2) | `models/statistical_model.py`, MFRL config | ✅ | Inputs = raw cell index (un-normalised) + μᴬ (625) + δ (625). Labels are Bernoulli(m_cell) drawn from the simulator's per-cell matched share ✅. |
| Learning rate 1e-4 | MFRL config `lr: 0.001` | ⚠️ | 10× larger than in the paper. |
| Batch size 8 → 16 → 32 | `statistical_model.py:356-367` | ⚠️ | The config starts at 16 and grows to 512 (one step per episode as the buffer fills). |
| (not in paper) | `statistical_model.py:384` | ⚠️ | Poisson bootstrap resampling of the training set. |

## 3. Learning protocol (Algorithm 1)

| Paper | Code | Status |
|---|---|---|
| N = 10 episodes | `n_episodes: 100` in MFRL config | ⚠️ |
| MFC = one execution of line 2 | `_run_mfc` trains once with the OT model | ✅ |
| Collect a sample per zone per step, train M̃ₙ, re-optimise π | `_run_mfrl` → `_evaluate(train_matching_model=True)` → `optimizer.train` | ✅ |
| (not in paper) | Policy and classifier weights are **re-initialised** for the first 10 episodes (`reset_weights_until_episode: 10`); "best" policy picked by simulated reward | ⚠️ |
| Early stopping: patience 1, 5% per 100 epochs | `gradient_descent.py:124` | ✅ |

## 4. Benchmarks and evaluation

| Paper | Code | Status |
|---|---|---|
| LP-static (Pavone et al.), uniform T_ij (App. C.1) | `models/lp_rebalancers.py:StaticRebalancer` | ✅ (solved with OSQP via cvxpy) |
| LP-dynamic, v_d = 80% of initial supply − incoming (App. C.2) | `RealTimeRebalancer`, `bechmarks.py:145` | ✅ (uses supply at t = 0 of the episode, not the current step) |
| Rebalanced vehicles arrive at their destinations | `bechmarks.py:169` | 🐞🔧 `mu_cnt_next = ra_repositioned_cnt + …` uses the **origin** counts (`sum(axis=1)`), not `ra_repositioned_next_cnt` (destinations). The next step's supply ignores the LP's own moves, so the LPs give up matches without ever redistributing vehicles. This may explain §5.4.2's finding that "neither static nor dynamic LP approaches can beat no rebalancing". |
| No-rebalancing benchmark | `DummyPolicy` (p = 0, u = 0) | ✅ |
| Train / test split | training and eval configs | ⚠️ No held-out days. Policies are trained and evaluated on the same historical demand pattern; evaluation differs only in using a finite fleet (`num_agents: 18000`) and 10 simulator runs. Out-of-sample tests are the three robustness patterns (§5.1.1). The MFRL classifier uses a random 90/10 sample split of its 10-episode buffer, used only for early stopping. |
| Metrics: accessibility, fulfillment (≥90%), utilisation, rebalancing rate, pickup distance, service rate (§5.3.2) | — | ❌ Not in the repo. Eval only dumps raw arrays (`requests*.npy`, `vehicles*.npy`, `pickup_distances*.npy`, `mus_*.npy`, `entropies*.npy`). |
| Robustness scenarios (Gaussian noise, permutation, demand shock) | — | ❌ Not in the repo; they would be separate data folders. |
| Released checkpoints | `checkpoints/` | ⚠️ MFC(0, 0.5, 0.85) and MFRL(0) only. No MFRL(0.5) or MFRL(0.85), although the MFRL eval config targets 50%. |

## 5. Engineering gaps

* **Missing dependencies**: `networkx`, `scipy`, `cvxpy` (+ `osqp`) are imported but not listed. `torch_geometric` is listed but unused.
* **No data pipeline**: the Shenzhen data is confidential. The code expects, per scenario folder:
  * `demand_matrix.npy` with shape **(T+1, 625)**. Rows 0..T−1 hold requests per cell divided by the fleet size L (so `sum(row) * L` = request count). Row T holds μ₀ (sums to 1).
  * `origin_destination_matrix.npy` with shape **(T, 625, 625)**, row-stochastic. Empty rows are set to a self-loop.
  * `weight_matrix.npy` with shape **(625,)**, 0/1.
  * Eval requires the folder path to look like `<scenario>/<…Npct-u…>/`, which is parsed by regex.
* `main.py:23,26` keeps only the last path component of `logdir`/`eval_logdir`, so `~/mfc_training` becomes `./mfc_training`.
* Eval checkpoint discovery (`safe_mf_marl.py:103-112`) matches run folders by the `_{α}u` and `_{p}pct` substrings. For p = 0 it looks for `_100u`, but the released p = 0 runs are named `_0u`.
* The grid is assumed square (`num_intervals = sqrt(num_cells)`), and OT builds a networkx graph over all 625 cells at every step (the MFC bottleneck the paper notes).

## 6. What matters for Melbourne

1. **Square region in metres, not degrees.** The code uses Euclidean distance in the unit square. Shenzhen's 0.125° × 0.125° box is 12.9 × 13.9 km (8% skew). At Melbourne's latitude (−37.8°) the same box is 11.0 × 13.9 km (26% skew). Choose Δlon = Δlat / cos(37.8°) ≈ 1.27 Δlat.
2. **Unit-square constants carry physical meaning.** For a ~13.9 km side: cell ≈ 550 m, `control_std` 0.0175 ≈ 240 m, matching radius 1.5 cells ≈ 830 m. If the Melbourne box is a different size, rescale `control_std` and `num_matching_cell_neighbors` (or the grid) to keep the same physical values.
3. **Weight matrix**: zero out Port Phillip Bay, the Yarra and Maribyrnong, and large parks (Royal Park, Albert Park, Kings Domain/Botanic Gardens, Yarra Bend). h_max = log(#operational cells) follows automatically.
4. **Fleet size L** appears twice: in the data normalisation (δ = requests / L) and in `real_world_matching_cfg.num_vehicles` / `num_agents`. Keep them consistent.
5. **Data preparation and request simulator** (two files in `adapters/`). `mel_dataset.py` builds the dataset from the fair-feeder-av feeder demand (`step2_whole_daily_city/train` and `/test`: the whole city's trips on every date, so the two splits hold the same 17,866 kept trip records and differ only in their dates' weights; usage in its docstring). It writes `days.npz`, each record's expected requests on each date (weight × share) with its step, minute, FM/LM, decile, origin and home points, and the model's input files from the mean over the dates: demand, OD, weights and α-mixed μ₀. The default is a 06:00–20:00 window (T = 42 steps, covering both the AM and PM peaks), a 0.10 AV share, the 13.9 km square on the CBD and a fleet of 1.29 × the peak-step requests. On the training split it gives L = 3,900 (peak step 3,000 requests), 520 operational cells and keeps 59% of the window's requests. For the test split, pass the training `--fleet_size` and `--weight_matrix`. `mel_simulator.py` holds `MelRequestSimulator`, a `GlobalRequestSimulator` that replaces only `init_requests`, and runs a training or evaluation config with it swapped in by name, so `safe_mf/models/matching_simulators.py` itself is unchanged. The environment creates one request simulator per simulated step, so the n-th is step n mod T of day ⌊n / T⌋. Each day takes the next date (a seeded random order, or `--dates`) and every record makes Poisson(weight × share) requests; the requests of a step are its records, each repeated by its count, at the record's origin point (FM: the home; LM: the station) and at the minute of its start time, so only the counts are random and LM requests arrive in bursts at train arrivals. Everything else is the paper's: the mean-field model, the policy's input (the average demand ρ_t, its forecast of a real day) and the matched vehicles' destinations (the average OD matrix) all use the average files. Training replays training dates in its request-level matching, evaluation replays test dates. A busy date has more requests in a step than the average day's busiest step (up to 3,522 expected vs 3,060 on the test split), so `safe_mf/alg/safe_mf_marl.py` has an optional `REQUEST_ROWS` (unset by default) for the number of padded request rows. An evaluation also writes `request_records<k>.npz` next to `requests<k>.npy`: the `days.npz` record of each request row (checked against the saved request points) and the date of each run. Metrics and figures: `notebooks/paper_metrics.ipynb` computes the six §5.3.2 metrics and draws Figs 3–5, 7–12, E.1, F.1 and Tables 5, D.1 from the run outputs (`configs/evaluation/mel_…_dummy.yaml` gives the no-rebalancing baseline). Its part 14, not in the paper, reports the service rate of each fairness group (IRSD decile 1–10 of the SA1 at the trip's non-station end, usually the home, plus "no decile"), the replayed dates and the FM / LM service rates; the record's decile agrees with an ABS 2016 SA1 lookup of its home point. Parts 15 and 16 give the car utilization and the cars per request in each decile area over time: each car is placed in an SA1 from its saved position at each step, and each request in its record's decile area. Still to build: the robustness scenarios (noise, permutation, shock).
6. **The 🔧 fixes change results** compared with the paper (especially MFC and the LP baselines). Use `main` for a like-for-like replication of the paper and `melbourne` for new work. The released MFC checkpoints were trained with the old OT model, so retrain before comparing.

---

## 7. Fixes on the `melbourne` branch

| Bug | Change | Toy check: before → after |
|---|---|---|
| OT matched share | `_compute_matched_proportions_from_flowdict` divides the matched flow by the zone's full supply (the `source → mu` edge capacity), not by the flow routed through the zone. | μᴬ = 0.5, ρ = 0.05 in one zone: m = 1.00 → **0.10**. Two surplus zones: matched mass 0.60 → **0.15** (= total demand). |
| OT cruising cost | Distances are between zone centres in unit-square coordinates (`centers_x/y` from `linspace_x/y`), as in App. B. Cruising cost 2 is now ~35× the largest neighbour distance. | Two chained diagonal matches: matched mass 0.10 → **0.20** (the maximum). |
| LP next-step supply | `mu_cnt_next` uses `ra_repositioned_next_cnt` (destinations). | Move 4 of 10 vehicles from zone 0 to zone 1: next counts [10, 0, 0] → **[6, 4, 0]**. |
| Simulator cruising noise | Bounds divided by `self.cruising_std` at all three `truncnorm` call sites. | Mean move per 1-min round on a 13.9 km grid: 1.1 m → **64.8 m**; all vehicles stay in their zone, as intended. |
| Policy BatchNorm | No code change (see §1). | — |

Only the lines needed for these fixes were changed (3 files: `matching_models.py`, `matching_simulators.py`, `bechmarks.py`); there are no refactors or new options. Each changed spot has a `# Xun Li let Claude modify (2026-12-12): …` comment.

Still open: the int64 overflow warning in networkx's cost sum (§2), and the ⚠️ items, which are design differences rather than bugs.

### How the 🐞 items were verified
* BatchNorm: parsed the four `policy_final.pt` zips with a stub unpickler (torch not installed) and read the buffer tensors.
* OT, simulator noise and LP bookkeeping: a toy-test script ran the code at `HEAD` and the fixed code (torch stubbed out; networkx 3.6, numpy 2.4, scipy 1.17). It found 8 failures on `HEAD` and 0 after the fixes (14 checks).
* Noise mismatch and constraint proxy: established by reading the code, not executed.
