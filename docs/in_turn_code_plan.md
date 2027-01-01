<!-- Xun Li let Claude modify (2027-01-01): new file, the plan for the code of deciding in turn. -->

# Deciding in turn: code plan

**Status (2027-01-01): not checked by Xun Li, no code.** The formulas are in `docs/in_turn_design.md`. This file says only how the code changes, and in which order.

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
  - Both are coded in step 1, the default is `shared`. `separate` gets its own run, when the turns are finished, so that we see its effect alone.
- **Joint and conditional match** (Xun Li, 2027-01-01: "for the match, later we need to use a new conditional match, this matching is a joint prob"). One function for both:
  - Step 1, joint: `match(all types, free vehicles of all types, all riders)`, called one time. All types are matched together, as today.
  - Step 2, conditional: `match(k, free vehicles of k, riders left)`, called three times. The riders left depend on the types matched before: shuttle; car given shuttle; e-scooter given shuttle and car
    (change 1, lines 23, 25 and 25b).
- **The test uses the same `decide`.** Today the input of the policy is built in three places: in the training, in the test at the step start, and in the test after a trip.
- Jusup's files in `safe_mf/` stay as they are. Everything stays in `adapters/mel_simulator.py`.

## Reward and constraint

- `reward_t = reward^shuttle_t + reward^car_t + reward^scooter_t`, `reward^k_t` = riders served by type k in step t / all riders who ask in the morning. This is exactly line 30.
- `phi_t = phi^shuttle_t + phi^car_t + phi^scooter_t`, `constraint_t = log(1 - phi_t / epsilon)`, `epsilon` = 1% of the whole fleet. This is exactly the constraint of today.
- Not `log(1 - phi^shuttle / epsilon) + log(1 - phi^car / epsilon) + log(1 - phi^scooter / epsilon)`: the log of a sum is not the sum of the logs. With three logs each type could have almost 1% stranded, together
  almost 3%. This would be a new formula.
- Fairness: unchanged. It needs the riders served per area of all types together.

## Check of step 1

1. Save the numbers of today first: 3 rounds of training and one test, with a fixed seed.
2. After the refactor, the same runs must give the same numbers, apart from rounding. The policy is asked three times and not once, so the last digits can differ.
3. Then one training with 580 vehicles and the test on the 15 dates, as the numbers to compare with in steps 2 to 5.
