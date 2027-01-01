<!-- Xun Li let Claude modify (2027-01-01): new file, the plan for the code of deciding in turn. -->

# Deciding in turn: code plan

**Status (2027-01-01): step 1 is done. Step 2 is coded, checked, trained and tested. Four orders of the types are trained and tested: the best one (shuttle and car random, e-scooter last) is about as good as the types together, none is better. To discuss (see the end of this file).** Step 1: Xun Li: "ok the step 1 should not change the logic of the current version, just refactor to change the structure for the next
step". The formulas are in `docs/in_turn_design.md`. This file says only how the code changes, and in which order.

**Decision (Xun Li, 2027-01-02):** the types in turn stay in the code, because they are good for the collaboration of the types. Steps 3, 4 and 5 wait until the best job of every vehicle type is determined (`docs/av_type_jobs.md`).

## Order (Xun Li, 2027-01-01)

| Step | What | Changes of the design | Then |
|---|---|---|---|
| 1 | Refactor: decision, reward and constraint of one vehicle type become functions | none, the results stay as today | train, test, discuss |
| 2 | Types in turn, training | 1 and 2 | train, test, discuss |
| 3 | Types in turn, test | 6, and the types part of 7 | test, discuss |
| 4 | Cells in turn, training | 3,4 | train, test, discuss |
| 5 | Cells in turn, test | the groups part of 7 | test, discuss |

Note of Claude: the policy of step 4 learns with the demand that is left, but the test before step 5 gives it the average demand. So the test after step 4 does not show how good it is. Step 5 shows it.
The same holds for steps 2 and 3, but less: there only the maps differ.

## Parameters

Xun Li, 2027-01-01: cells in turn, types in turn and the matching "can be controlled by parameters"; "parameter for share model or seperate model"; "yes I agree the 3 params, order should be configured"; "the configuration name is not clear" (new, longer names, 2027-01-01).

Example, the full design of `docs/in_turn_design.md`:

```yaml
random_seed: 1                                    # the same random numbers in every run
fleet:
  policy_model: shared                            # shared: one model for all types | separate: one model per type
  in_turn:
    vehicle_type_order: [shuttle, car, scooter]   # which type comes first
    matching_of_types: conditional                # joint: all types together | conditional: type by type, with the riders who are left
    types_decide_in_turn: true                    # a later type sees where the earlier types reposition to
    cells_decide_in_turn: true                    # the cells of one type decide group by group
    cell_groups: fixed_pattern                    # fixed_pattern: 25 groups, neighbours apart | random: 20 random groups
    demand_for_policy: demand_left                # average: average riders who ask | demand_left: riders not yet covered by a vehicle
```

In the config file, section `fleet`:

| Parameter | Values | Default (today) | New |
|---|---|---|---|
| `in_turn.vehicle_type_order` | list of all types | `[shuttle, car, scooter]` | any other order. Used by the conditional matching, by types in turn, and in the test for decisions at the same time |
| `in_turn.matching_of_types` | `joint`, `conditional` | all types matched together | type by type in this order, each with the riders who are left (changes 1 and 6) |
| `in_turn.types_decide_in_turn` | `false`, `true` | every type sees the maps of the step start | a later type sees the new maps of the types before it (changes 2 and 7) |
| `in_turn.cells_decide_in_turn` | `false`, `true` | all cells of a type decide at the same moment | group by group, each group sees the newest map of its type (changes 3,4 and 7) |
| `in_turn.cell_groups` | `fixed_pattern`, `random` | not used | the two candidates for the groups of cells of one type. `fixed_pattern` = A: 25 groups, neighbours in different groups. `random` = B: 20 random groups. Only with `cells_decide_in_turn: true` |
| `in_turn.demand_for_policy` | `average`, `demand_left` | average riders who ask in this step | demand that is left for the next step (changes 3,4 and 7, formulas 3.13 to 3.15) |
| `policy_model` | `shared`, `separate` | one model for all types, it knows the type (input) | one model for each type, with its own weights |

For the whole run, at the top of the config file:

| Parameter | Values | Default (today) | New |
|---|---|---|---|
| `random_seed` | a number | empty: every run has other random numbers | the same seed gives the same random numbers, in the training and in the test |

- Without `in_turn`, `policy_model` and `random_seed` in the config file, the results are exactly today's.
- Two different turns (Xun Li, 2027-01-01: "order is type av type in turn order / we also have cell in turn group which are two candidate"): `vehicle_type_order` says which **type** comes first, `cell_groups` says
  which **cells** of this type decide together. The turn of a type contains all groups of its cells.
- The parameters do not depend on each other, only `cell_groups` needs `cells_decide_in_turn: true`.
- `vehicle_type_order` must have every type exactly one time, else the program stops with a message. With `matching_of_types: joint` and `types_decide_in_turn: false` it has no effect in the training.
- `demand_for_policy: demand_left` and `types_decide_in_turn: false`: no type comes before another one, so only the vehicles of the own type are taken off. `demand_for_policy: demand_left` and `cells_decide_in_turn: false`: the demand that is left is calculated one time per type,
  from the map after the matching.
- The design in `docs/in_turn_design.md` is: `matching_of_types: conditional`, `types_decide_in_turn: true`, `cells_decide_in_turn: true`, `demand_for_policy: demand_left`, `policy_model: shared`.
- The training and the test read the same parameters. A policy must be tested with the values that it was trained with.
- They need pooling on. With pooling off and one of them on, the program stops with a message.

Structure of one training step with the parameters:

```
for each type k:
    free[k] = go_charge(model[k], k, maps)

# 1. matching
if matching_of_types is joint:
    matched = match(all types, free, all riders)
else:
    riders_left = all riders
    for k in vehicle_type_order:
        matched[k]  = match(k, free[k], riders_left)
        riders_left = riders_left - riders served by type k

# 2. decisions
seen = maps of the step start
for k in vehicle_type_order:
    new[k] = after_matching(k, matched[k])
    for g in (cell_groups if cells_decide_in_turn, else one group with all cells):
        own      = new[k] if cells_decide_in_turn, else seen[k]
        riders   = demand_left(k, new[k], seen) if demand_for_policy is demand_left, else average demand
        decision = decide(model[k], k, own, seen, riders, cells of g)
        new[k]   = map_after_reposition(k, new[k], decision, cells of g)
    if types_decide_in_turn:
        seen[k] = new[k]
    reward[k], phi[k] = reward_of_type(k, matched[k]), constraint_of_type(k)

total_reward(reward, phi, fairness)
```

All matching comes first, then all decisions. This gives the same result as "match the shuttles, shuttles decide, match the cars, ..." of changes 1 and 2: the matching of the cars needs the riders that the
shuttles took, but not where the shuttles reposition to, because they are only there in the next step.

Each step of the order turns on more: step 1 nothing, step 2 `matching_of_types: conditional` and `types_decide_in_turn` in the training, step 3 the same in the test, step 4 `cells_decide_in_turn` and `demand_for_policy: demand_left` in the training, step 5 the same in the test.

## Step 1: functions

Today `train_step` in `adapters/mel_simulator.py` is one function of about 285 lines for all types. It becomes a short function that calls these:

| Function | Input | Output | Today in `train_step` |
|---|---|---|---|
| `start_day` | environment | start maps, empty counters | first block, `if step == 0` |
| `go_charge` | model, type k, maps | who goes charge/swap, who is free for the matching (line 18) | loop over the battery bands, first half |
| `decide` | model, type k, place and battery, maps, demand, step | where to (x, y), score idle, score reposition | the block that calls `policy` |
| `match` (today `match_trips`) | the types to match, their free vehicles, riders left | share matched, trips (lines 23 to 29) | the same matching; step 1 calls it one time with all types |
| `demand_left` (new, step 4) | type k, newest map of k, maps that the policy sees, average demand, riders per trip of this step | demand that is left for the next step (formulas 3.13 to 3.15) | does not exist today |
| `after_matching` | type k, share matched, trips, charging | map before the reposition: trip finished, battery refilled, remaining | loop over the battery bands, second half |
| `map_after_reposition` | type k, this map, decision | next map of type k | the same loop |
| `reward_of_type` | type k, share matched, trips | riders served by type k: total (line 30) and per area (line 43) | the reward block |
| `constraint_of_type` | type k | `phi^k`, stranded vehicles of type k / all vehicles of the fleet | the reward block |
| `total_reward` | reward and `phi` of all types | the number for the training | the reward block, fairness unchanged |

- **Earlier information:** `decide` gets the maps and the demand from outside. In step 1 these are the maps of the step start. In step 2 the types that had their turn have a newer map. In step 4 the
  demand is the demand that is left. The function itself does not change.
- **Shared or separate model** (Xun Li, 2027-01-01: "parameter for share model or seperate model"). `decide` gets the model from outside, from `policy.of_type(k)`:
  - `shared`: `of_type(k)` gives the same model for every type, as today. Every type teaches this one model.
  - `separate`: the policy holds three models with the same layers, and `of_type(k)` gives the model of type k. A model learns only from the decisions of its own type. All three are trained together for the same goal
    (reward of all types, constraint, fairness), with the same training method. They are saved in one file.
  - The learned battery limit for go charge/swap is already separate for each type today.
  - Step 1 has only `shared`, the function for `separate` is empty. `separate` gets its own run, when the turns are finished, so that we see its effect alone.
- **Joint and conditional match** (Xun Li, 2027-01-01: "for the match, later we need to use a new conditional match, this matching is a joint prob"). One function for both:
  - Step 1, joint: `match(all types, free vehicles of all types, all riders)`, called one time. All types are matched together, as today.
  - Step 2, conditional: `match(k, free vehicles of k, riders left)`, called three times. The riders left depend on the types matched before: shuttle; car given shuttle; e-scooter given shuttle and car
    (change 1, lines 23, 25 and 25b).
- **The test uses the same `decide`.** Today the input of the policy is built in three places: in the training, in the test at the step start, and in the test after a trip.
- Jusup's files in `safe_mf/` stay as they are. Everything stays in `adapters/mel_simulator.py`.

**Where it is in the code** (Xun Li, 2027-01-01: "try extract them to function. if the logic is not exist , please use a empty function, we will implement it later"). An empty function stops the program with a message. So a
config with a new value cannot run with the old logic by mistake.

| Parameter | Function that works today | Empty function, comes later |
|---|---|---|
| all of `in_turn`, `policy_model` | `read_turn_settings` | |
| `matching_of_types` | `match_types`, `match_joint` | `match_conditional` (step 2) |
| `types_decide_in_turn` | `maps_seen_by_next_type` | `maps_after_turn` (step 2) |
| `cells_decide_in_turn` | `decide_cells`, all cells at once | `cells_decide_in_turn` (step 4) |
| `cell_groups` | | `groups_fixed_pattern`, `groups_random` (step 4) |
| `demand_for_policy` | `demand_seen_by_policy` | `demand_left` (step 4) |
| `policy_model` | `MelFleetPolicy.of_type` | `separate_model` (after step 5) |
| `random_seed` | | `set_random_seed` (later) |

`after_matching` uses two more functions: `finish_trips` and `refill_batteries`. The test asks the policy in `decide_vehicles`, which calls `decide` for each type.

## Reward and constraint

- `reward_t = reward^shuttle_t + reward^car_t + reward^scooter_t`, `reward^k_t` = riders served by type k in step t / all riders who ask in the morning. This is exactly line 30.
- `phi_t = phi^shuttle_t + phi^car_t + phi^scooter_t`, `constraint_t = log(1 - phi_t / epsilon)`, `epsilon` = 1% of the whole fleet. This is exactly the constraint of today.
- Not `log(1 - phi^shuttle / epsilon) + log(1 - phi^car / epsilon) + log(1 - phi^scooter / epsilon)`: the log of a sum is not the sum of the logs. With three logs each type could have almost 1% stranded, together
  almost 3%. This would be a new formula.
- Fairness: unchanged. It needs the riders served per area of all types together.

## Check of step 1

**Done (2027-01-01), old against new code with the same random numbers:**

- Test, 1 date, two settings (the policy decides about charging, or the rule): all 43 saved tables are equal, in both settings.
- Training without pooling, three settings, 3 rounds: reward and maps equal apart from rounding (biggest difference of a map 0.0000011).
- Training with pooling, 3 rounds: riders served 80.557, 66.354, 66.443% with the old code and 80.557, 66.354, 66.456% with the new code. The small difference in round 3 is rounding: the old code with start weights
  changed by 0.00001% gives 80.553, 66.382, 66.483%.

- One training each, 580 vehicles, other random numbers. Training: riders served 81.0% before and 82.5% after step 1, lowest area 78.1 and 78.8%. Test on the 15 dates: 85.3 and 85.2%, lowest area 79.5 and 80.5%, gap 14.8 and
  13.9 points.

**Faster training** (Xun Li, 2027-01-01: "yes and can we use matrix to speed it up"): one round needs 8.3 s instead of 16.9 s (580 vehicles). `map_after_reposition` calculated for each battery level again where the vehicles
land. Now `landing_matrix` is calculated once per target point, and one matrix product moves all battery levels that share it to the next map. The formula is the same. On the same input, the results and the gradients are equal apart
from rounding (72 calls compared).

**Faster matching in the training** (Xun Li, 2027-01-01: "Yes, build it in"): `solve_from_last_solution` in `mel_matching.py`. From round to round only the free vehicles per cell change. So the solver keeps its solution of each step
and repairs it in the next round, instead of starting from zero: about 0.8 s per round instead of 4.3 s. The formulas (23)-(27) are the same, and the solutions are equally good (60 problems compared, biggest relative difference
0.0000000002). Where several matchings are equally good, the solver may choose another one: about 6% of the matched vehicles come from another cell, for the same riders and the same distance.

One training with the faster matching, 580 vehicles: 100 rounds in 8 minutes. Training: riders served 82.7%, lowest area 78.6%. Test on the 15 dates: 84.4%, lowest area 79.2%, gap 15.6 points. In the test this is 0.8 points of
all riders less than with the old matching (85.2%). A second training with other random numbers: training 81.5%, lowest area 79.4%; test 84.0%, lowest area 80.1%, gap 12.2 points. So both trainings with the faster matching are below
both with the old matching (85.3 and 85.2%), by about 1 point of all riders.

Why (checked 2027-01-01): a third training with the old matching (and the matrix) gives 84.8% in the test, lowest area 79.0%. So the old matching gives 84.8 to 85.3% (mean 85.1), the faster one 84.0 and 84.4% (mean 84.2).
Trainings differ by chance by about 0.3 points (standard deviation), so chance explains only a part of the 0.9 points. What is different: the policy learns from matched^k_i, and when several matchings are equally good, the solver decides which
cells get it. The distance to the mean of 12 random equally good choices is the same for both in one round (0.02 to 0.04), but over 5 rounds 92 to 94% of it stays with the faster matching and 69 to 76% with the old one. So the faster matching
pulls the policy to the same side again and again. Not the reason: the solutions (equally good), the vehicle types (same riders per type on the same input), the shuttles (a test with the old shuttle decisions stays at 84.4%), and fixed places
(the two policies lose riders in different cells). That this pull costs the 0.9 points is likely, not proven.

Decided by Xun Li (2027-01-01): "if it is right, we can use it". Checked: 100 rounds in a row for all 12 steps, 132 of the 1,200 matchings also solved with the old call from zero: same quality (biggest relative difference 0.0000000002), no
limit broken. So the faster matching stays. New trainings are compared with trainings that also used it (84.4 and 84.0% in the test), not with the older ones (84.8 to 85.3%).

Jusup's training with the same faster matching (Xun Li: "if I use faster version, I also need jusup use faster version"), 580 vehicles, p = 0.2, two trainings, test on the same 15 dates with the same rules: 67.9 and 65.8% of all riders (mean
66.9%), lowest area 56.1%, gap 23.9 points. With his own solver, from zero: 68.4 and 67.1% (mean 67.7%), lowest area 55.8%. Ours is 17.3 points of all riders better with the faster matching and 17.4 points with the old one. Jusup's
training with the faster matching is a separate script, not in the project code.

The plan was:


1. Save the numbers of today first: 3 rounds of training and one test, with a fixed seed.
2. After the refactor, the same runs must give the same numbers, apart from rounding. The policy is asked three times and not once, so the last digits can differ.
3. Then one training with 580 vehicles and the test on the 15 dates, as the numbers to compare with in steps 2 to 5.

## Step 2: types in turn, in the training

Xun Li, 2027-01-01: "Start step 2". Changes 1 and 2 of `docs/in_turn_design.md`. They work only with these parameters in `fleet:`, without them everything is as before:

```yaml
in_turn:
  vehicle_type_order: [shuttle, car, scooter]
  matching_of_types: conditional      # or joint
  types_decide_in_turn: true          # or false
```

| Function | What it does now |
|---|---|
| `match_conditional` | Matches type by type. Each type gets the riders who are left, lines (23), (25), (25b) |
| `maps_after_turn` | The next type sees the new map of the types before it |
| `match_trips` | Can match one type alone, with the riders who are left. Every type and step keeps its own solver |
| `read_turn_settings` | Accepts the two new values and any order of the types. Stops at values that are not coded yet |
| `vehicles_on_trips` | The last lines of `match_joint`, now used by both matchings |

The test stops with a message when these parameters are set, because the types in turn in the test are step 3. So the policy of step 2 is tested with the test rules of before.

**Checks (2027-01-01):**

- Parameters not set: 3 rounds of training with the same random numbers give exactly the same rewards, maps, gradients and weights as before step 2 (difference 0).
- 48 matchings of one type were also solved by a separate program, written only for this check: same quality (biggest relative difference 0.000001). No rider is served twice, at most 95% of the free vehicles of a cell are matched, no shuttle group is used more
  often than it exists.
- In every step, each type gets the new maps of the types before it and the old maps of itself and of the types after it.
- The same finished policies in the training model, one morning, riders served of all who ask: 80.9% with the joint matching, 81.4% type by type, 81.4% when the types also see the new maps. For the policy of the faster matching: 82.7, 83.1 and 83.4%. Shuttles serve
  more riders (about 1,010 to 1,030 instead of 820 to 860), cars and e-scooters fewer.

**Training and test (2027-01-01), 580 vehicles, one training of 100 rounds (9 minutes), 15 test dates, 5 repeats.** In % of the riders who ask:

| Policy | Training: all | Training: lowest area | Test: all | Test: lowest area | Test: gap |
|---|---|---|---|---|---|
| Types together, first training | 82.7 | 78.6 | 84.4 | 79.2 | 15.6 |
| Types together, second training | 81.5 | 79.4 | 84.0 | 80.1 | 12.2 |
| Types in turn, step 2 | 81.2 | 79.6 | 79.2 | 76.4 | 9.7 |

In the test, step 2 is worse by about 5 points of all riders. Trainings differ by chance by up to 0.5 points, so this is not chance.

Most likely reason: the training gives the shuttles too many riders. Only a new training can prove it. Checked with test scripts, 1 repeat each, the project code is not changed:

- Shuttle riders: 999 per morning in the training model, 142 in the test. Before step 2 it was 818 and 374. A shuttle needs a group of 4 or more riders. In the training, the shuttles choose first among all riders of 20 minutes.
  In the test, even with the types in turn, they choose first only among the riders who wait in the same minute.
- Types in turn also in the test: 79.8% with the matching (change 6), 80.0% with matching and decision (changes 6 and 7), instead of 79.1%. So step 3 alone does not repair it.
- Only the shuttles use the new policy, the other types the one of before: 82.8% instead of 84.3%. Only the cars and e-scooters use the new policy: 81.6%. So the decisions of all types are worse, not only those of the shuttles.
- The order of the types in the training model, with finished policies and no new training. With the cars first, the training model is closer to the test:

| Riders per morning by shuttle, car, e-scooter | First policy, types together | Policy of step 2 |
|---|---|---|
| Training, order shuttle, car, e-scooter | 1,011 / 3,973 / 455 | 999 / 3,862 / 434 |
| Training, order car, shuttle, e-scooter | 224 / 4,453 / 468 | 162 / 4,303 / 430 |
| Test | 374 / 4,785 / 493 | 142 / 4,749 / 413 |

  With the cars first, the training model also shows that the policy of step 2 is worse: 75.1% against 78.9% of all riders (test: 79.2% against 84.4%). With the shuttles first, the difference is smaller: 81.2% against 83.4%.

**Random order of the types (Xun Li, 2027-01-01): "change the code add a random option, u can use parameter to controll it", "u can use the old order parameter by special word".** In the training only. The word `random` in `vehicle_type_order`:

| `vehicle_type_order` | Order in every step |
|---|---|
| `[shuttle, car, scooter]` | fixed, as before |
| `random` | all 6 orders, each with the same chance |
| `[random, random, scooter]` | shuttle and car change places at random, the e-scooter is always last |

Formula. `o_t(1), o_t(2), o_t(3)` = the first, second and third type in step t. With the word `random`, `o_t` is drawn new in every step of 20 minutes, every allowed order with the same chance. Lines (25b) and the decision of change 2 then use `o_t`:

- `delta^(o_t(1))_rs = delta_rs` and `delta^(o_t(n))_rs = delta^(o_t(n-1))_rs - served^(o_t(n-1))_rs` for n = 2, 3
- `a^k = pi(k, maps, d_t)` for type `k = o_t(n)`: the maps are `mu_(t+1)` for the types `o_t(1), ..., o_t(n-1)`, and `mu_t` for type k and the types after it

Matching and decision of one step use the same order. `draw_type_order` draws it.

Measured before the trainings: the 6 orders in the training model with finished policies, no new training (mean of 3 mornings). In % of the riders who ask; in brackets shuttle riders per morning:

| Order | Types together, 1st training | Types together, 2nd training | Step 2, shuttle first |
|---|---|---|---|
| shuttle, car, e-scooter | 83.4 (1,011) | 82.3 (1,009) | 81.2 (999) |
| car, shuttle, e-scooter | 78.9 (224) | 77.4 (244) | 75.1 (161) |
| car, e-scooter, shuttle | 77.0 (85) | 75.5 (71) | 73.1 (51) |
| shuttle, e-scooter, car | 58.2 (1,003) | 58.8 (995) | 57.2 (975) |
| e-scooter, car, shuttle | 52.5 (88) | 51.7 (85) | 49.1 (90) |
| e-scooter, shuttle, car | 50.3 (547) | 51.5 (554) | 49.8 (499) |
| Test | 84.4 (374) | 84.0 (333) | 79.2 (142) |

With the e-scooter before the car, the training model is far from the test: an e-scooter takes 1 rider of a car group, and the training uses average car groups (about 3 riders), so the whole group gets smaller or is lost.

Checks of the random order: with a fixed order, the training gives exactly the same numbers as before (difference 0). In 12,000 drawn steps every order comes up equally often. With random orders, the matchings have the same quality as a separate program, no limit is broken,
and every type sees the new maps of the types before it.

Xun Li, 2027-01-01: "train the model use different order and test it, the test logic is not changed, same as before, because we just change the training code".

Result (2027-01-01), 580 vehicles, one training of 100 rounds per order, 15 test dates, 5 repeats. In % of the riders who ask; shuttle riders per morning:

| Order in the training | Training: all | Training: lowest area | Training: gap | Test: all | Test: lowest area | Test: gap | Shuttle riders, test |
|---|---|---|---|---|---|---|---|
| Types together, 1st training | 82.7 | 78.6 | 14.2 | 84.4 | 79.2 | 15.6 | 374 |
| Types together, 2nd training | 81.5 | 79.4 | 11.7 | 84.0 | 80.1 | 12.2 | 333 |
| shuttle, car, e-scooter | 81.2 | 79.6 | 12.8 | 79.2 | 76.4 | 9.7 | 142 |
| car, shuttle, e-scooter | 77.3 | 73.5 | 17.0 | 82.1 | 79.1 | 12.9 | 471 |
| **shuttle and car random, e-scooter last** | 79.9 | 76.1 | 16.9 | **83.8** | 77.7 | 16.3 | **485** |
| all three random | 67.1 | 62.2 | 19.7 | 82.4 | 77.9 | 15.0 | 376 |

The order matters, but no order is better than the types together. The random order of shuttle and car is about as good (trainings differ by chance by up to 0.5 points), its lowest area is about 2 points lower. Training time: 9 minutes, only shuttle and car random took 24 minutes.
