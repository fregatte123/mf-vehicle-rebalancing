<!-- Xun Li let Claude modify (2027-01-01): new file, an idea for later: the gradient of the matching. Moved out of in_turn_design.md, where it was change 5. -->

# The gradient of the matching: idea for later

**Status (2027-01-01): not checked, no code.** It is a separate topic from deciding in turn (Xun Li: "this is a gradient decent, there is no relationship with our in turn").
First train with in turn alone. Then this can be a second test.

- The formulas keep their numbers 5.1 to 5.7. "Change 1" and "change 3" are in `docs/in_turn_design.md` (change 3 is called 3,4 there), "line 24" is in `docs/pooling_design.md`.
- It was problem 3 of the report: the training learns the average riders per vehicle, not what one more vehicle brings.

## 1. The change · ⬜ NOT CHECKED

**The change is only this:** how the training learns from the matching. The matching, the score (SR) and the mass flow stay as they are.

| No. | What | Formula |
|---|---|---|
| 5.1 | `worth^k_i`, what the training learns about one more vehicle of type k in cell i: how many riders more are served | `sum over h, c, j, s of n^h_js * dx^h_cjs / dF^k_i`, `h` = a type, `c` = a cell, `dx / dF` = how much x changes when F changes a little |
| 5.2 | **Old** | `x^k_ijs = F^k_i * matched^k_i * q^k_ijs` (lines 28 and 29), with `matched` and `q` as fixed numbers. So `dx^k_ijs / dF^k_i = x^k_ijs / F^k_i`, and 0 for all other cells and types. `worth^k_i` = riders served by type k from cell i / free vehicles there, the **average** |
| 5.3 | **New** | the limits that are reached stay reached: `A^k_RP * dx^k_P = db^k_R`, so `dx^k_P / db^k_R = inverse(A^k_RP)`. All other `dx` are 0 |
| 5.4 | `b^k`, the right sides of the limits for type k | `(F^k, delta^k, z)`, lines 24, 25 and 26. z only for the shuttle |
| 5.5 | `A^k`, the left sides of the same limits | for each trip (i, j, s): 1 vehicle of cell i, the riders `a^k_jrs`, 1 shuttle group |
| 5.6 | `P`, `R` | P = the trips that have vehicles, `x > 0`. R = the limits that are reached, left side = right side. `A^k_RP` = only the rows R and the columns P |
| 5.7 | `db^h` for the types after k | line 25b: when type k serves more riders, `delta^h` has fewer riders for the later types. So a shuttle also learns that it takes riders from the cars |

- Example of a limit that is reached: all riders at B are served. Then one more car at B serves nobody, and its worth is 0.
- Line 28 keeps `matched <= 0.95`. A cell that reaches it learns with 0.95 of its vehicles, as today.
- The same `dx` is used for everything that depends on x: SR, SR of the areas (line 43), km, and where the vehicles are after their trip (line 48).
- R and P must have the same size, else the inverse does not exist. We add a tiny random number (less than 0.000001 vehicles or riders) to the right sides, so that two limits
  are not reached at exactly the same moment. This is an addition of Claude. When the sizes still differ (it happened for the e-scooter), we take the least squares solution, as an addition of Claude too.
- No prior is added.

**Change of each step** (training)

| Step | Old | New |
|---|---|---|
| 1 | Match the types in turn (change 1) | No change. Also keep which limits are reached (R) and which trips have vehicles (P) |
| 2 | The cells decide in turn (change 3,4), next map | No change |
| 3 | After 12 steps: the score | No change |
| 4 | Learn, from the last step back to the first: each vehicle gets the average of its cell | Each vehicle gets its worth 5.3: one system of linear equations per type, e-scooter first, then car, then shuttle |
| 5 | Update the policy | No change |

**Example:** 10 e-scooters stand at B and 10 riders ask there. Old: the average is 10 / 10 = 1 rider, so the training wants more e-scooters at B. New: all riders are served, so one
more e-scooter brings 0.

**Check** (training model, one morning, 580 vehicles, trained policy, matching of change 1; 4 steps: 6:40, 7:20, 8:00 and 8:40; 560 places, mostly random). True = put one more vehicle there and match again.
Mean difference from true, in riders per vehicle:

| Type | Old (average) | New (5.3) |
|---|---|---|
| Shuttle | 3.83 | 1.27 |
| Car | 1.25 | 0.28 |
| E-scooter | 0.37 | 0.14 |

| Places | True | Old | New |
|---|---|---|---|
| One more vehicle brings less than 0.1 riders (277 places) | about 0 | 1.87 | 0.10 |
| One more vehicle brings more than 1 rider (136 places) | 3.12 | 3.98 | 3.86 |

- Real place: 8:40, cell 614, 5.2 free e-scooters. Old 0.73, new 0.00, true 0.00.
- The new number is exact only for a small part of a vehicle. A whole vehicle can reach the next limit, so its real worth can be lower, most of all for a shuttle with up to 15 riders.
- Time: matching of one step 0.20 s, with the new learning 0.21 s (8:40).
- Not measured: how much better the trained policy gets. This needs the code and a new training.

**Papers:** [1] gives the derivative of a matching like ours (an optimization with limits) through the limits that are reached: Section 3, equations 6 to 8. Its proof is for a goal with a
quadratic part, ours is linear. [2] shows for ride-hailing drivers that the best result for the whole system needs a cooperative reward, not the personal reward. [3] uses the worth of one more
driver from the matching (the dual values) for a fleet of trucks; we read only its summary and how another paper describes it.

## 2. Papers

| No. | Paper |
|---|---|
| [1] | Brandon Amos and J. Zico Kolter, 2017, [OptNet: Differentiable Optimization as a Layer in Neural Networks](https://consensus.app/papers/details/w:a33925a9-65ce-44aa-8628-85b0661b9c1c/?utm_source=claude_desktop), International Conference on Machine Learning |
| [2] | Kenan Zhang et al., 2023, [RIde-hail VEhicle Routing (RIVER) As a Congestion Game](https://consensus.app/papers/details/w:25fa3445-8026-4baf-8e10-d63b71f9e014/?utm_source=claude_desktop), Transportation Research Part B. We read the summary |
| [3] | Hugo Simão et al., 2008, [An Approximate Dynamic Programming Algorithm for Large-Scale Fleet Management: A Case Application](https://consensus.app/papers/details/w:4ccf982b-335e-49e4-8da1-99ee941d4584/?utm_source=claude_desktop), Transportation Science |
