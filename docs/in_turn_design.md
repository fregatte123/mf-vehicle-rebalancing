<!-- Xun Li let Claude modify (2027-01-01): new file, the design of deciding in turn: types in turn, and cells of one type in turn. -->

# Deciding in turn: design

**Status (2027-01-01): changes 1, 2 and 3,4 (training) and changes 6 and 7 (test) are agreed. No code.**

Topic: first mile, 06:00-10:00, three vehicle types (shuttle, car, e-scooter), steps of 20 minutes.

**How to read this file**

| Tag | Meaning |
|---|---|
| ✅ AGREED | Xun Li checked this change and agreed. |
| ⬜ NOT CHECKED | Written by Claude. Xun Li has not agreed yet. |
| ➖ NOT WRITTEN | Only the idea. The formula comes later. |

- For each change: first the old and the new formula, then the change of each step. Xun Li confirms one by one. (Xun Li, 2027-01-01)
- Change 3,4 was two changes (3 and 4). They are one change now (Xun Li, 2027-01-01: "you should rename change3 to change3,4"). The formulas keep the numbers 3.0 to 3.15.
- There is no change 5 here: it is about the gradient, not about deciding in turn (Xun Li, 2027-01-01). It is in `docs/matching_gradient_design.md`.
- The training method (gradient descent) stays as it is. For the gradient, `matched` and `q` of the matching are fixed numbers, as in the previous design.
- A confirmed change is never changed without asking. Claude shows the old and the new text first.
- `docs/pooling_design.md` stays as it is. It holds today's formulas, and "line 23" means line 23 of that file. A line that is ✅ here replaces it
  when deciding in turn is used.
- The code is written only when Xun Li says so.

## 1. List of changes

| No. | Stage | Change | Replaces | Status |
|---|---|---|---|---|
| 1 | Training | The types are matched in turn: shuttle, car, e-scooter | lines 23 and 25, new line 25b | ✅ AGREED |
| 2 | Training | The policy decides type by type | policy input of point 31 | ✅ AGREED |
| 3,4 | Training | Inside one type, the cells decide in turn. Each group sees the newest map (3) and the demand that is left: demand of the next step minus the riders that the vehicles already there can take (4) | the own map of the type and `d_t` in change 2 | ✅ AGREED |
| 6 | Test | In every minute the types are matched in turn: shuttle, car, e-scooter | lines 32, 39 and 41 | ✅ AGREED |
| 7 | Test | The policy decides in turn: type by type, and inside one type group by group, with the demand that is left | policy inputs of the test | ✅ AGREED |

## 2. Symbols

**Words.** The actions of a step are: matched, go charge/swap, reposition, idle. Only `share_...` (share of the vehicles with this action) and
`score_...` (how good the policy finds this action) have an action name. All other symbols have another word:
`trip_finished`, `battery_refilled`, `remaining`, `leave`, `enter`.

"/ vehicles" means: divided by the number of all vehicles of the fleet.

| Symbol | Meaning |
|---|---|
| `k` | vehicle type: shuttle, car, scooter |
| `t`, `t+1` | this step, the next step |
| `i`, `j`, `N(i)` | cell of the vehicle, cell of the first pickup, cell i and the 8 cells around it |
| `r`, `s` | start cell of a rider, station |
| `x^k_ijs` | vehicles of type k from cell i that start a trip with first pickup in cell j to station s, / vehicles |
| `n^k_js`, `a^k_jrs` | riders of one trip: all, and those who start in cell r (lines 20 and 21) |
| `d_ij` | distance between the two cell centres, side of the map = 1 |
| `F^k_i` | free vehicles of type k in cell i, / vehicles (line 18) |
| `matched^k_i` | share of these vehicles that get riders, at most 0.95 (line 28) |
| `q^k_ijs` | share of the matched vehicles that make the trip from j to s (line 29) |
| `delta_rs` | riders who ask in cell r for station s in this step, / vehicles (line 19) |
| `delta^k_rs` | riders who are still there when it is the turn of type k, / vehicles |
| `served^k_rs` | riders from cell r to station s who get a vehicle of type k, / vehicles |
| `pi` | policy |
| `a^k_t` | decision of the policy for type k in every cell: idle or reposition, and where to (x, y) |
| `mu^k_t`, `mu^k_(t+1)` | where the free vehicles of type k stand now, and at the start of the next step |
| `d_t` | average riders who ask, per cell |
| `c`, `g`, `G` | cell, group of cells, number of groups |
| `a^k_c` | decision of the policy for type k in cell c |
| `m^k_g`, `m^k_g(c)` | newest map: where type k will stand in the next step, after the groups 1 to g. It has one number for **every cell**; `m^k_g(c)` is the number of cell c. g only says after which group |
| `trip_finished^k` | not an action: vehicles whose trip is finished before the next step. They stand at their station. They were matched in this step or in an earlier step |
| `leave^k_g`, `enter^k_g` | group g = 1 ... G: the vehicles of group g with the action reposition. They leave their old cell and enter their new cell |
| `battery_refilled^k` | not an action: shuttles and cars at their charging place at the next step start, after refilling for the rest of the step (they reach it in every step); e-scooters with a new battery |
| `remaining^k` | not an action: vehicles that are not matched and do not go charge/swap. They do reposition or idle |
| `leave^k_0`, `enter^k_0` | before group 1. Leave their cell: vehicles with the action matched or go charge/swap in this step. Enter a cell: `trip_finished^k + battery_refilled^k` |
| `idle^k` | action: vehicles that are not matched, do not go charge/swap and do not reposition |
| `n` | number of cells of the map, 25 x 25 = 625 |
| `b`, `b2` | battery band; in a sum, `b2` is the band before the drive or the charge |
| `c2` | in a sum: the cell where the vehicles start |
| `w^k` | share of type k in the fleet: 59, 744, 357 of 1,160 |
| `land^k_(s,b,t)(0)` | matched vehicles with band b that reach station s before the next step, / vehicles (line 48) |
| `x^k_cjs`, `F^k_c` | the same as `x^k_ijs` and `F^k_i`, with c as the cell of the vehicle |
| `limit^k_t`, `width` | learned battery limit for go charge/swap, and how sharp it is (`threshold_width` = 0.03) |
| all other symbols | see the formulas 3.0 to 3.15 of change 3,4 |

## 3. Change 1 (training): the types are matched in turn · ✅ AGREED

Xun Li: "Confirm change 1" (2027-01-01), with the order shuttle, car, e-scooter.

**Formula**

| Line | Old | New |
|---|---|---|
| 23 | choose `x` to maximize `sum over k, i, j in N(i), s of (2 * n^k_js - d_ij) * x^k_ijs` | for k = shuttle, then car, then scooter: choose `x^k` to maximize `sum over i, j in N(i), s of (2 * n^k_js - d_ij) * x^k_ijs` |
| 25 | `sum over k, i, j in N(i) of a^k_jrs * x^k_ijs <= delta_rs` for all r, s | `sum over i, j in N(i) of a^k_jrs * x^k_ijs <= delta^k_rs` for all r, s, in the turn of type k |
| 25b | - | `delta^shuttle_rs = delta_rs` |
| | - | `delta^car_rs = delta^shuttle_rs - served^shuttle_rs` |
| | - | `delta^scooter_rs = delta^car_rs - served^car_rs` |
| | - | `served^k_rs = sum over i, j in N(i) of F^k_i * matched^k_i * q^k_ijs * a^k_jrs` |

No change: lines 24, 26, 27, 28, 29 and 30. They hold for each type, as before.

`served` uses `matched` (at most 0.95), not `x`. So a rider who is not really served stays for the next type.

**Change of each step**

| Step | Old | New |
|---|---|---|
| 1 | Count the free vehicles | No change |
| 2 | Match all three types together | Match only the shuttles, with all riders |
| 3 | - | Take away the riders the shuttles serve |
| 4 | - | Match the cars with the riders who are left |
| 5 | - | Take away the riders the cars serve |
| 6 | - | Match the e-scooters with the riders who are left |
| 7 | Count the served riders | No change |

**Example:** 12 riders ask in one cell. The shuttle takes 7, so 5 are left. A car takes 3, so 2 are left for the e-scooters.

**Check** (one morning in the training model, 580 vehicles, policy of before, no new training):

| Matching | Riders served, % of all riders |
|---|---|
| Old: all types together | 80.9 |
| **New: shuttle, car, e-scooter** | **81.3** |
| Car, shuttle, e-scooter (here `x` is taken away, not `served`) | 75.1 |
| Shuttle, e-scooter, car (here `x` is taken away, not `served`) | 54.4 |
| Shuttle, car, e-scooter, when `x` is taken away | 80.2 |

- The difference between 80.9 and 81.3 is very small. It does not prove that matching in turn is better.
- If e-scooters go first, they take single riders out of the car groups. In the training a car can only take the average group, so many car trips
  are lost.
- Time of the matching for one morning: 1.2 s, before 5.5 s.

**Paper:** [1] studies players who choose one after another: each takes its best choice after the players before it, and the order decides how good
the total is. We found no paper with exactly lines 23, 25 and 25b for shuttles, cars and e-scooters.

## 4. Change 2 (training): the policy decides type by type · ✅ AGREED

Xun Li: "Confirm change 2" (2027-01-01), with one shared policy for all types.

**Formula**

| Turn | Old | New |
|---|---|---|
| 1, shuttle | `(a^shuttle_t, a^car_t, a^scooter_t) = pi(mu^shuttle_t, mu^car_t, mu^scooter_t, d_t)`, all types at once | `a^shuttle_t = pi(shuttle, mu^shuttle_t, mu^car_t, mu^scooter_t, d_t)` |
| 2, car | - | `a^car_t = pi(car, mu^shuttle_(t+1), mu^car_t, mu^scooter_t, d_t)` |
| 3, e-scooter | - | `a^scooter_t = pi(scooter, mu^shuttle_(t+1), mu^car_(t+1), mu^scooter_t, d_t)` |

No change: the mass flow (line 49). It is now calculated at the end of the turn of each
type. This is possible because of change 1: the matching of a type does not depend on the types after it.

**Change of each step**

| Step | Old | New |
|---|---|---|
| 1 | The policy decides for all three types | Shuttles: charge, then match (change 1) |
| 2 | All types: charge, then match | The policy decides for the shuttles that are not matched |
| 3 | All types: reposition or idle | Shuttles: reposition or idle, and their new map `mu^shuttle_(t+1)` is calculated |
| 4 | - | Cars: the same three parts. The policy sees the new shuttle map |
| 5 | - | E-scooters: the same. The policy sees the new shuttle and car maps |

Every vehicle still decides once per step. Which vehicles go charge is decided before the matching, by the learned battery limit, as today.

**Example:** a shuttle will go to B. Today the cars still see it at A, so they may also go to B. With change 2 the cars see it at B and can choose
another place.

**Check** (one morning in the training model with change 1, 580 vehicles):

- At the start of the next step, 45% of the free shuttles, 30% of the free cars and 35% of the free e-scooters stand in a cell where they did not
  stand before.
- Three decisions need 9 ms, one decision for all types needs 6 ms (without the learning step).
- The effect on the riders served is not known. It needs a new training.

**Paper:** Lemma 4 of [2]: if each player, knowing the choices before it, makes a choice that improves the result, the whole team improves. The lemma is
for single players, not for a mass flow like ours. It supports the idea, it does not prove it for our model.

**Decided: one shared policy** that knows the type. One policy per type can be tested later, as its own test.

| Choice | For | Against |
|---|---|---|
| One shared policy that knows the type, as today | Only the turns change, so we can see the effect of the turns alone | [2] says that sharing one policy can make the training unstable when the players are different |
| One policy per type | [2] does this for players who are different | Two things change at the same time. Three networks in place of one |

## 5. Change 3,4 (training): inside one type, the cells decide in turn · ✅ AGREED

Xun Li, 2027-01-01: "Confirm change 3" (question: "Do you confirm change 3 with the demand left and 20 groups of cells?").

**Formula**, for type k in its turn, after go charge/swap and matched. Old (change 2): `a^k_c = pi(k, c, mu^k_t, O^k_t, d_t)` for all cells c at the same moment.

Every formula holds for each battery band b. Everything is inside one step t, so `m`, `leave`, `enter`, `share`, `score` and the decision have no `t`, to keep them short. `k`, `t` and the sums over all cells of the map are as in `docs/pooling_design.md`.

**The change is only this:** groups of cells (3.1), a newest map (3.3, 3.11, 3.12), the demand that is left (3.13 to 3.15), and the policy sees this map and this demand (3.4). All other lines are as today, they are
here only so that every symbol has a formula.

Not new, used here:

| Line | Symbol | Formula | From |
|---|---|---|---|
| 3.a | `share_go_charge^k_(b,c)`, share with the action go charge/swap (`pgo` in line 18) | `1 / (1 + exp(-(limit^k_t - level_b) / width))`, `limit` = learned battery limit, `level_b` = battery of the band, both as a share of the range | as today |
| 3.b | `share_matched^k_c`, share that is matched (`matched` in line 28) | `min(0.95, sum over j, s of x^k_cjs / F^k_c)` | line 28, with the matching of change 1 |
| 3.c | `trip_finished^k_b(c)`, vehicles whose trip is finished | `(1 / w^k) * sum over the stations s in cell c of land^k_(s,b,t)(0)` | lines 48 and 49 |
| 3.d | `battery_refilled^k_b(c)`, vehicles with more battery that are on the map again | shuttle and car: `sum over b2, c2 of share_go_charge^k_(b2,c2) * mu^k_(b2,t)(c2) * up^k_c2(b2, b) * site^k(c2, c)`; e-scooter: the vehicles whose battery swap ends before the next step | line 49, as today |
| 3.e | `O^k_t`, maps of the other types | shuttle: `(mu^car_t, mu^scooter_t)`; car: `(mu^shuttle_(t+1), mu^scooter_t)`; e-scooter: `(mu^shuttle_(t+1), mu^car_(t+1))` | change 2 |

`up^k_c2(b2, b)` = share of band b2 that is in band b after one step of driving to the charging place and charging. `site^k(c2, c)` = 1 for the cell c that
a vehicle from c2 reaches in this step on its way to the nearest charging place, else 0. So a shuttle or car with the action go charge is in the next map again.

New:

| Line | Symbol | Formula |
|---|---|---|
| 3.0 | `start_c`, point where the vehicles of cell c stand | cell c has a station: the station point. Else: `((col_c + u1) / 25, (row_c + u2) / 25)`, `col_c`, `row_c` = column and row of cell c (0 to 24), `u1`, `u2` = random numbers, uniform between 0 and 1, new for every cell in every training round. As today: Jusup's `perturb_cell_centers`, and the station since 2026-12-26 |
| 3.1 | `C_g`, cells of group g | Two candidates. **A, fixed pattern (first choice), `G` = 25:** `C_g = {c : 5 * (row_c mod 5) + (col_c mod 5) + 1 = o(g)}`, `o` = the 25 groups in a random order, new in every step. Each group has 25 cells, and two cells of one group are at least 5 cells (2.8 km) apart. **B, random, `G` = 20:** `{c : (g - 1) * n / G < place_c <= g * n / G}`, `place_c` = place of cell c in a random order of all n cells (1 to n), new in every step; 31 or 32 cells. Every cell is in exactly one group |
| 3.2 | `remaining^k_b(c)`, vehicles that are not matched and do not go charge/swap | `(1 - share_matched^k_c) * (1 - share_go_charge^k_(b,c)) * mu^k_(b,t)(c)` |
| 3.3 | `m^k_(0,b)(c)`, map before group 1 | `sum over all cells c2 of remaining^k_b(c2) * spread(start_c2, c) + trip_finished^k_b(c) + battery_refilled^k_b(c)` |
| 3.4 | `a^k_(b,c) = (east, north, score_idle, score_reposition)`, decision for c in `C_g` | `pi(k, c, b, m^k_(g-1), O^k_t, d^k_(g-1))`; `east`, `north` = how far to the east and north, from -1 to 1 (the x, y of the policy); `score_idle`, `score_reposition` = how good is idle, how good is reposition |
| 3.5 | `share_reposition^k_(b,c)`, share of them that reposition; the rest is idle | `1 / (1 + exp(score_idle - score_reposition))` |
| 3.6 | `R^k`, farthest drive in one step, share of the map side | `speed^k * 20 minutes / map_side`, `speed^k` = 24, 25, 15 km/h (shuttle, car, e-scooter), `map_side` = 13.9 km |
| 3.7 | `drive^k_(b,c)`, `target^k_(b,c)`, target point | `drive = (east, north) / max(1, sqrt(east^2 + north^2))`, so it is at most 1 long; `target = min(1, max(0, start_c + R^k * drive))`, so it is on the map |
| 3.8 | `spread(p, c)`, share of the vehicles around point p that is in cell c; p is `start` or `target` | `integral over cell c of f(z) dz / integral over the map of f(z) dz`, `f(z) = exp(-abs(z - p)^2 / (2 * sigma^2))`, `z` = any point of the map, `sigma` = 0.0175 of the map side (0.24 km) |
| 3.9 | `leave^k_(g,b)(c)` | `sum over c2 in C_g of share_reposition^k_(b,c2) * remaining^k_b(c2) * spread(start_c2, c)` |
| 3.10 | `enter^k_(g,b)(c)` | `sum over c2 in C_g and bands b2 of share_reposition^k_(b2,c2) * remaining^k_b2(c2) * drop^k_c2(b2, b) * spread(target^k_(b2,c2), c)` |
| 3.11 | `m^k_(g,b)(c)`, map after group g | `m^k_(g-1,b)(c) - leave^k_(g,b)(c) + enter^k_(g,b)(c)` |
| 3.12 | `mu^k_(b,t+1)(c)` | `m^k_(G,b)(c)` |
| 3.13 | `load^k`, average riders of one trip of type k in this step | `sum over r, s of served^k_rs / sum over i of F^k_i * share_matched^k_i`, from the matching of this step (change 1). No trips in this step: the value of the step before; no trips since 06:00: 1. Not from past days |
| 3.14 | `cover^k_g(c)`, riders that the vehicles in cell c can take in the next step | `load^k * w^k * m^k_g(c) + sum over the types h before k of load^h * w^h * mu^h_(t+1)(c)`, `m^k_g(c)` = all battery bands together. Types after k are not counted: they did not decide yet |
| 3.15 | `d^k_g(c)`, demand that is left after group g | `max(0, sum over the cells j in N(c) of (d_(t+1)(j) - cover^k_g(j)))`, `d_(t+1)` = average riders who ask in the next step, / vehicles. In the last step of the morning it is 0. `N(c)` = cell c and the 8 cells around it: a vehicle in c can be matched there (line 23) |

`drop^k_c2(b2, b)` = rule of line 47 with the km of the repositioning, `droprep` in line 49. `spread(start_c2, c)` is `noise` and `spread(target_c2, c)` is `noiserep` of line 49.

- **Where 3.5 comes from:** not new, it is in the code since 2026-12-23 (`action_shares`).
  - Jusup et al.: the policy also gives a share p that repositions, in the code `p = (1 + tanh(z)) / 2` with one network output z. This is `1 / (1 + exp(-2 z))`, the same curve.
  - Ours: two outputs, one for each action, so it is the softmax of two actions (paper [3], Section 3): `exp(score_reposition) / (exp(score_idle) + exp(score_reposition))`.
    Top and bottom divided by `exp(score_reposition)` gives 3.5.
- **Checked against the code** (one morning, 11 steps, 20 random groups, decisions of the trained policy): `m^k_G` of these formulas is the next map of the code, biggest
  difference 0.000004 vehicles. In every step the sum of all `leave` is the sum of all `enter`.
- **Where each action changes the map.** Before group 1: matched and go charge/swap, `m^k_0 = mu^k_t - leave^k_0 + enter^k_0`. Group by group: reposition,
  `m^k_g = m^k_(g-1) - leave^k_g + enter^k_g`. Idle does not change it. `leave^k_0 = (share_go_charge + share_matched * (1 - share_go_charge)) * mu^k_t`, so
  `remaining^k = mu^k_t - leave^k_0`, and these vehicles are spread by `spread`, as today.
- **Demand left** (idea of Xun Li, 2027-01-01: "the real demand is changed if make decision in turn", "change 3 should use dkg-1"). The policy gets `d^k_(g-1)` in the place of `d_t`,
  so it has the same number of inputs. The prior is the same as before (average demand), no new one. We found no paper with this formula.
  Check with the hand rule "go to the place in reach with the most demand" (one morning, 580 vehicles, % of 6,520 riders, 20 groups, mean of 3 random orders; full average: 1 run):

  | What the rule sees | Riders served |
  |---|---|
  | The full average, no vehicles taken off | 62.5 |
  | **Demand left, 3.15** | **79.0** |
  | Demand left, but all cells at once (1 group, 1 run) | 70.3 |
  | Demand left, also minus the types after k (map of now) | 78.9 |
  | Demand left with `d_t` and not `d_(t+1)` | 78.5 |
  | Demand left of cell c only, without the 8 cells around it | 78.2 |

  The trained policy sees the maps too, so its gain can be smaller. It is not measured.
- The policy reads the whole map `m^k_(g-1)`, all cells. `leave` is from cells of group g, `enter` can be in every cell.
- `spread` also holds for idle vehicles: a few of them stand in the next cell, as today. So `leave` uses `spread(start_c2, c)` too.
- The matched vehicles are not in `remaining^k`. They are in `trip_finished^k`, at their station, when their trip is finished before the next step, also when the
  trip began in an earlier step. A vehicle that is still on a trip is not in the map.
- This changes one thing in change 2: the type sees its own newest map `m^k`, not its map of now `mu^k_t`. The maps of the other types stay as in change 2.
- `G = 1`: all cells at once. `G` = number of cells: one cell after the other (the idea of Xun Li). The groups are an addition of Claude, to save time.
- In every step there is a new random order: of the groups (A) or of the cells (B). Paper [2] also uses a random order of its players.
- Every vehicle decides once: a vehicle that repositions to a cell does not decide again in this step. All battery groups of a cell decide together.
- The mass flow is kept: `remaining` without all `leave^k_1 ... leave^k_G` are the idle vehicles. So `mu^k_(t+1)` has the idle vehicles, `enter^k_0` and all `enter^k_1 ... enter^k_G`, exactly line 49.

**Change of each step** (inside the turn of one type)

| Step | Old | New |
|---|---|---|
| 1 | Charge, then match | No change |
| 2 | - | Make the start map `m^k_0`: no vehicle has repositioned yet |
| 3 | The policy decides for all cells at once | The policy decides for the cells of group 1 |
| 4 | All cells: reposition or idle | Group 1: reposition or idle, and the map changes |
| 5 | - | Group 2 decides with the changed map, and so on until group G |
| 6 | The next type starts | No change |

**Example:** 10 riders will ask at B. Cars stand in cells 1, 2 and 3, and each cell has 2 remaining cars. Old: all three cells see 10 riders and no car at
B, so 6 cars go there. New: cell 1 sends 2 cars, cell 2 sends 2 cars, and cell 3 sees that B has enough seats and chooses another place.

**Check** (one morning in the training model, changes 1 and 2, 580 vehicles). In place of the trained policy all runs use the same simple hand rule: a cell sends
its vehicles to the place in reach with the most riders of the next step who have no seat yet. Only the turns differ. Mean of 3 random orders:

| Cells decide | Riders served, % of all riders |
|---|---|
| All vehicles that are not matched are idle | 57.7 |
| All at once (G = 1) | 73.7 |
| 2 groups | 76.1 |
| 5 groups | 77.6 |
| 10 groups | 78.9 |
| **20 groups** | **79.3** |
| 50 groups | 79.4 |
| One after the other | 79.5 |

- With the same rule, deciding in turn serves 5.6 to 5.8 points more. 20 groups are almost as good as one after the other.
- This is a hand rule, not our policy. The trained policy reaches 81.4 with all cells at once, so it has already learned to spread the vehicles in part. How
  much it gains from the turns is not known. It needs a new training.
- Time of one training round, estimate of Claude: now 17 s, with 20 groups about 20 s, one after the other 25-50 s.

**Paper:** [2], as for change 2. It is made for single players who choose one after another, not for cells with a mass of vehicles.

**Decided: two candidates for the groups** (Xun Li, 2027-01-01: "yes, it is almost independent, fix pattern and random group can be as two candidates. the evidence is good, record it").
This replaces the 20 random groups confirmed before on the same day. The same candidate is used in the training and in the test. G is a hyperparameter.

- **The idea (Xun Li):** cells that do not affect each other can decide at the same moment. A decision affects the neighbours, so neighbours go to different groups.
- **Almost independent, not fully:** a vehicle can reposition 8.0 km (shuttle), 8.3 km (car) or 5.0 km (e-scooter), and the map is 13.9 km wide. So almost 100% of all pairs of cells (shuttle, car)
  and 76% (e-scooter) can reach the same place.
- **Evidence** (hand rule with the demand left, one morning, 580 vehicles, mean of 3 runs):

  | Groups | Vehicles that go to the same place (or next to it) as another cell of their group, % of the vehicles that reposition | Riders served, % of 6,520 |
  |---|---|---|
  | Neighbours together, 25 blocks of 5 x 5 cells (only to compare) | 73 | 77.0 |
  | Random, 9 groups | 48 | 78.5 |
  | **B: random, 20 groups** | 37 | 78.9 |
  | Random, 25 groups | 30 | 78.5 |
  | Neighbours apart, 9 groups | 44 | 78.7 |
  | Neighbours apart, 20 groups | 28 | 78.7 |
  | **A: neighbours apart, 25 groups** | **24** | 78.7 |

  Neighbours together is clearly the worst. A has the fewest conflicts. The riders served are the same for A and B: the small differences are chance. Which one is better for a trained
  policy is not known. It needs a training with each.
- **Paper:** [4] uses graph colouring in the same way: variables that affect each other get different colours, and all variables of one colour are updated at the same moment.
  It is for random sampling, and there the variables of one colour are really independent.

## 6. Change 6 (test): the types are matched in turn · ✅ AGREED

Xun Li, 2027-01-01: "Confirm change 6" (question: "Do you confirm change 6?").

**The change is only this:** change 1, now in the test. Today the test matches all three types together in every minute. All other lines of the test stay as they are.

| No. | What | Old | New |
|---|---|---|---|
| 6.1 | Riders without a vehicle when it is the turn of type k | `W_m` for all types (line 32) | `W^shuttle_m = W_m`, `W^car_m = W^shuttle_m without the riders who get a shuttle in minute m`, `W^scooter_m = W^car_m without the riders who get a car in minute m` |
| 6.2 | Possible trips of type k, `H^k_m` | from `Groups^k(W_m)` (line 32) | from `Groups^k(W^k_m)`, the same rules for the groups |
| 6.3 | Matching | one time for all types: `max over x of sum over (v,h) in P_m of (n_h - 0.0001 * tau_vh) * x_vh` (line 39) | one time per type, in the order shuttle, car, e-scooter: `max over x of sum over (v,h) in P^k_m of (n_h - 0.0001 * tau_vh) * x_vh`, `P^k_m` = the allowed pairs of type k (lines 36 to 38) |
| 6.4 | Limits | every vehicle at most one trip, every rider at most one vehicle (lines 40 and 41) | the same for each type. No rider gets two vehicles, because of 6.1 |

`m` = minute of the step, `v` = vehicle, `h` = possible trip, `n_h` = its riders, `tau_vh` = its minutes, `x_vh` = 1 when vehicle v takes trip h, else 0.

**Change of each step** (every minute of the test)

| Step | Old | New |
|---|---|---|
| 1 | Waiting riders join vehicles that already drive to the same station (line 51) | No change |
| 2 | Make the groups of all types from all waiting riders | Make the shuttle groups from all waiting riders |
| 3 | Match all types together | Match the shuttles. Their riders do not wait any more |
| 4 | - | Make the car groups from the riders who are left, match the cars |
| 5 | - | The e-scooters are matched with the riders who are left then |

**Example:** 5 riders wait at B. One shuttle and two cars are near. New: the shuttle takes the 5 riders first, and the cars stay free for other places.

**Check** (15 test dates, 5 repeats, 580 vehicles, the trained policy of today, with the rule "reposition right after a trip"):

| Matching | Riders served, % of all riders | Lowest area, % of its riders | Gap between areas, points | Riders in shuttles per date |
|---|---|---|---|---|
| Together (today), run 1 | 85.3 | 79.5 | 14.8 | 457 |
| Together (today), run 2 | 85.0 | 79.2 | 14.7 | 451 |
| **In turn** | **85.4** | **79.8** | **14.5** | 488 |

- In turn is as good as together. The difference is about as large as the difference between two runs of today. Only the shuttles clearly get more riders.
- Time: both about 0.01 s per minute of the clock.
- The policy was trained with the matching together. A policy trained with change 1 is not tested yet.
- It does not solve problem 5 of the report: cars can still take riders in an early minute, before a shuttle group of 4 is there.

**Paper:** [1], as for change 1.

## 7. Change 7 (test): the policy decides in turn · ✅ AGREED

Xun Li, 2027-01-01: "yes if the decisions happen in the same time, follow the order, otherwise use time order" (question: "Do you confirm change 7?").

**The change is only this:** changes 2 and 3,4, now in the test. In the training we calculate with shares of vehicles. In the test we have real vehicles, so the maps and the riders of one trip are
counted. Go charge/swap, the matching (change 6) and the rule after a trip (line 54 of `docs/pooling_design.md`) stay as they are.

| No. | What | Old | New |
|---|---|---|---|
| 7.1 | Decision of vehicle v: idle or reposition, and where to | `pi(k, y_v, mu^k_t, mu_t of the other types, d_t)`, `y_v` = place and battery of v | `pi(k, y_v, m^k, O^k_t, d^k)` |
| 7.2 | `m^k(c)`, newest map of type k | - | `1 / L^k * sum over the vehicles v of type k of in_v(c)`; `in_v(c)` = 1 when v will be free and in cell c at the start of the next step, as known at this moment, else 0; `L^k` = vehicles of type k |
| 7.3 | `O^k_t`, maps of the other types | `mu_t` of the other types | types before k: `m^h`; types after k: `mu^h_t`, as in change 2 |
| 7.4 | `d^k(c)`, demand that is left | - | formulas 3.14 and 3.15 with the counted maps: `max(0, sum over the cells j in N(c) of (d_(t+1)(j) - cover^k(j)))`, `cover^k = load^k * w^k * m^k + sum over the types h before k of load^h * w^h * m^h` |
| 7.5 | `load^k`, average riders of one trip | - | `riders who got a vehicle of type k in this step / trips of type k in this step`, counted until this moment. No trips yet: the value of the step before; at the start 1 |
| 7.6 | When | all vehicles at the same moment, with the maps of the step start | 1. A vehicle that finishes its trip: at once, alone, in that minute. 2. Vehicles without a trip: at the end of the step, shuttle, car, e-scooter; inside one type group 1 to G (`C_g` of 3.1) |
| 7.7 | Order of the turns | - | Time order: the earlier decision comes first. At the same time: shuttle, car, e-scooter. Same time and same type: after a trip one vehicle after the other, at the end of the step group by group |
| 7.8 | After every turn | - | the map `m^k` is counted again: the vehicles that reposition leave their old cell and enter their new cell |

**Change of each step** (one step of the test, for example 08:00 to 08:20)

| Time | Old | New |
|---|---|---|
| 08:00 | The policy decides for all vehicles: go charge/swap, and reposition or idle | Only go charge/swap is decided, by the learned battery limit, as in the training |
| 08:00 to 08:19 | Matching in every minute (change 6) | No change |
| 08:12, a trip ends | This vehicle decides with the maps of 08:00 and the average demand | This vehicle decides with the newest map of 08:12 and the demand that is left. The map changes |
| 08:20, end of the step | The vehicles without a trip follow their decision of 08:00 | The shuttles without a trip decide group by group, then the cars, then the e-scooters. The map changes after every group |

- **Nobody sees the future:** a vehicle that finishes its trip at 08:12 only knows the trips that started until 08:12.
- A vehicle still decides once per step: after its trip, or at the end of the step.
- A trip that ends in a later step: the vehicle decides in the minute when the trip really ends. In the code of today it decides already in the step when the trip starts.
- The training has no decision after a trip (decided 2027-01-01, line 54 is only in the test).

**Example:** two cars finish their trips at 08:12 and 08:13, and 4 riders will ask at B. Old: both see the maps of 08:00, so both can go to B. New: the car of 08:12 goes to B, and the car of 08:13
sees that B has enough seats and chooses another place.

**Check** (test simulator, 580 vehicles, matching in turn as change 6, with the rule "reposition right after a trip")

1. The same hand rule in all rows ("go to the place in reach with the most demand left"). Only the turns differ. 5 test dates, 2 repeats:

| Who decides when | Riders served, % of all riders |
|---|---|
| All at once | 63.2 |
| Type by type, all cells of one type at once | 70.7 |
| **Type by type and group by group, A: fixed pattern, 25 groups** | **88.0** |
| Type by type and group by group, B: random, 20 groups | 88.0 |

2. All 15 test dates, 2 repeats:

| Who decides | Riders served, % of all riders | Lowest area, % of its riders | Gap between areas, points |
|---|---|---|---|
| Trained policy of today, as today (only change 6) | 85.5 | 79.5 | 15.3 |
| Trained policy of today, in turn with the newest maps | 84.8 | 79.1 | 14.0 |
| Hand rule in turn, A | 87.7 | 78.4 | 20.4 |
| Hand rule in turn, B | 87.6 | 78.4 | 20.4 |

- With the same rule, the turns serve many more riders. A and B are the same.
- The policy of today gets no gain from the turns. It was trained with other maps, so it needs a new training with changes 1, 2 and 3,4. In this check it got the newest maps, but still the average
  demand `d_t`, because it does not know the demand that is left.
- The hand rule serves more riders than the policy of today, but it is less fair: its lowest area is lower and its gap is larger. The policy of today was trained for riders and fairness (lambda 0.8), the hand rule only looks at riders.
- The counted map was right for 99.9% of the vehicles (compared with the real next step).
- In this check a matching plan at most 0.1% below the best one was accepted, to save time. For "all at once" and "type by type" the other 10 dates are missing: many vehicles stand at the same place,
  and the matching found no plan in 3 seconds.
- A small part of the future is in the check: riders who join a trip later are already counted in its riders and its end. The code must use what is known in that minute.

**Papers:** [2] and [4], as for changes 2 and 3,4.

Later, not in this list: several destinations per cell with shares (section 12.12 of `docs/heterogeneous_fleet_design.html`).

## 8. Papers

| No. | Paper |
|---|---|
| [1] | Ioannis Caragiannis and Nidhi Rathi, 2024, [Optimizing Over Serial Dictatorships](https://doi.org/10.1007/s00224-024-10196-6), Theory of Computing Systems |
| [2] | Yifan Zhong et al., 2024, [Heterogeneous-Agent Reinforcement Learning](https://consensus.app/papers/details/w:21ebf41e-622d-44ac-a1f1-a7dcc36c7c52/), Journal of Machine Learning Research |
| [3] | Richard S. Sutton, David McAllester, Satinder Singh and Yishay Mansour, 1999, [Policy Gradient Methods for Reinforcement Learning with Function Approximation](https://proceedings.neurips.cc/paper_files/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf), NeurIPS 12. The softmax policy is in Section 3 (page 1060) |
| [4] | Joseph E. Gonzalez et al., 2011, [Parallel Gibbs Sampling: From Colored Fields to Thin Junction Trees](https://consensus.app/papers/details/w:7b5bda8a-8639-4449-bea4-d15a9fa1b384/?utm_source=claude_desktop), International Conference on Artificial Intelligence and Statistics. We read the summary |
