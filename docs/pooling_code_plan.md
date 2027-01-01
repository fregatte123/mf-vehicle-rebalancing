<!-- Xun Li let Claude modify (2026-12-29): new file, the plan for the pooling code. -->

# Pooling: code plan

**Status (2026-12-29): parts 0, 1a, 1b, 2a and 2b are written.** The rules are in `docs/pooling_design.md`. This file says only where and in which order they
go into the code.

## Order

| Part | What | File | At the end we have |
|---|---|---|---|
| 0 | Save today's results | none | numbers to compare with |
| 1a | **Dataset, move only:** all reading of the dataset goes to one place | `mel_riders.py` (new), `mel_simulator.py` | exactly today's results |
| 1b | **Dataset, new data:** each rider gets a minute and a street point | `mel_dataset_spread.py` (new), `mel_riders.py` | run 1: the policy that we have, tested with the new riders |
| 2a | **Matching, move only:** the matching gets its own file | `mel_matching.py` (new), `mel_simulator.py` | exactly today's results |
| 2b | **Pooling:** make the groups | `mel_pooling.py` (new) | groups, checked alone |
| 3 | **Matching in the test** | `mel_matching.py`, `mel_simulator.py` | run 2: the first answer, does pooling help? |
| 4 | **Matching in the training** | `mel_matching.py`, `mel_simulator.py` | run 3 can train |
| 5 | Results | comparison page, change log | the three runs side by side |

Why the test comes before the training:
- The test is the real algorithm. The training is a prediction of it.
- Run 2 uses the policy of run 1 and needs only the test. So we see the effect of pooling before we change the training.
- The training is the largest change. It is easier to check when the test already works.

Rules for every part:
- Two switches: the data folder (old or new) and `pooling: enabled`. With the old folder and pooling off, the results are exactly today's (point 39).
- Xun Li sees the code of a part before it is committed. One commit per part, on the branch `2026-12-29-pooling` from `main`.
- Each formula stands in a comment next to the code that calculates it, with the line number of `docs/pooling_design.md` (Xun Li, 2026-12-29).
- Only the methods that need it are changed. Jusup's files in `safe_mf/` stay as they are.
- **The old dataset logic is not changed** (Xun Li, 2026-12-29): no line of `mel_dataset.py` and no file in the old data folders.

## Part 0. Save today's results

**Done (2026-12-29).** The program has no fixed seed for its random numbers, so two runs of the same code differ. For the comparison, a test script
sets the seed from outside. Runs: two trainings of 3 epochs (lambda = 0; lambda = 0.6 with the penalty) and three tests of 10 dates (our policy on
fixed dates and on random dates, Jusup's policy).

- Training: 3 epochs with the configuration without fairness (lambda = 0). Save the reward and the service rate of every epoch.
- Test: the saved policy on 10 test dates. Save the service rate of all riders and of the 11 areas.
- The same two runs are repeated after the parts 1a, 1b, 3 and 4 with the old data folder and pooling off. Every number must be the same.

## Part 1. Dataset

Points 1, 4-8, 37, 48, 56-58.

**One place owns the dataset and publishes its methods** (point 58, idea of Xun Li). All other code calls only these methods. A new dataset is a new
class, and no other code changes.

| Method | Gives | Called by |
|---|---|---|
| `riders_of_date(date)` | one row per rider of this date: step, minute, place, station, decile, row in `days.npz` | the test for the riders of a day; the training for the groups, for each of the 101 dates |
| `average_riders()` | the average riders per date of each row, with step, place, station and decile | the fleet model: areas and stations |
| `most_riders(dates)` | the most riders in one step | Jusup's code, which needs the size of its table before the start |

| | `RecordRiders`: old data | `SpreadRiders`: new data |
|---|---|---|
| `riders_of_date` | today's logic: Poisson draw, copies of the record | the rows of this date, each once, no draw |
| `average_riders` | average weight over the dates | each row counts 1 / 101 |
| `most_riders` | today's estimate from the weights | counted from the rows |

Both classes are in one new file, `adapters/mel_riders.py`. The data folder of the configuration decides which class is used: only the new data has a
date for each row.

### Part 1a. Move only

**Done: commit b730941 on the branch `2026-12-29-pooling` (2026-12-29).** `RiderData` is the interface, `RecordRiders` is the old dataset. All 149
saved arrays of the five runs are exactly the same as with the old code, and so is every value of the fleet model for all eight data folders.

| Where | Change |
|---|---|
| `mel_riders.py` (new) | `RecordRiders` with the old code of `load` and `init_requests`. The logic is not changed. It uses the same random generator in the same order as today |
| `MelRequestSimulator.load`, `init_requests`, `save` | Call the methods and do not read the columns of `days.npz` any more |
| `MelFleetModel.__init__` | The areas and the stations come from `average_riders` |

Check: training and test give exactly the numbers of part 0. Then it is committed, before part 1b starts.

### Part 1b. New data

The new data has the same pattern as the old data: one row = one rider, weight 1 (point 57).

| File in the new folder | Content |
|---|---|
| `days.npz` | as today, but one row per rider and date: weight 1, own minute, own street point, and the date |
| `demand_matrix.npy` | the formula of today, counted with the new rows (points 37, 56) |
| `origin_destination_matrix.npy`, `weight_matrix.npy` | copies of the old files. There is no new OD table |

| Where | Change |
|---|---|
| `mel_dataset_spread.py` (new) | Reads the old `days.npz`, AToM's trip file and the map of the areas. Finds the street points (point 5). For each date: Poisson draw (point 1), random minute (point 4), random street point (point 5). Writes the new folder |
| `mel_riders.py` | The second class, `SpreadRiders` |
| `main` | Training with the new data but without pooling: stops with a message, because the OD table does not fit |

Checks:
- `mel_dataset.py` and every file of the old dataset are exactly the same as before.
- Riders per date: on average weight x 10%, so 6,520 in the training data and 6,625 in the test data.
- Every rider has a minute of the right 30-minute period, and a point in the right area, 0.8-8 km from the station.
- Training and test demand: about 3% of the riders are in another cell or step (point 37).

**Done: commit 07bb07d on the branch `2026-12-29-pooling` (2026-12-29).** New folders in `data/melbourne/` (not in git):
`mel_city_train_0600-1000_share10_FM_spread` and `mel_city_test_0600-1000_share10_FM_spread`.

- **All checks pass:** every rider has the half hour, area, station and decile of its record (669,524 test riders, 658,535 training riders). The old
  files are the same as before. With the old data, all 149 saved arrays of the five runs are the same as before.
- **0.05% of the riders** have no street point 0.8-8 km from the station and keep the record's point (point 5).
- **Training and test demand:** 3.1% of the riders are in another cell or step. With the old training demand it is 39%.
- **Riders at the same point in the same minute as another rider:** 96% in the old data, 9% in the new data.
- **For part 4:** the safety stop in `main` stops every training with the new data. Part 4 must allow it when `pooling: enabled: true`.

**Run 1 (2026-12-29):** the policy that we have, without pooling, 15 test dates, five repeats. No training.

| | Old riders | New riders |
|---|---|---|
| SR of the area with the lowest SR (area 8) | 47.3% | 49.4% |
| SR of all riders | 58.7% | 60.9% |
| Riders per date | 6,717 | 6,700 |
| Riders in the busiest step of these dates | 1,191 | 1,283 |

Repeats differ by 0.05 points (all riders) and by up to 0.5 points (lowest area). The SR is higher because the riders ask in more cells: 151 cells per
step instead of 91. So more vehicles have a rider within 834 m. Run 2 must be compared with the new 60.9%, not with the old 58.7%.

## Part 2a. Matching, move only

Idea of Xun Li (2026-12-29): "extract the original matching logic to a separate file for testing and training", "decouple pooling matching
simulator", "just decouple do not modify logic".

- The simulator asks the matching who gets a vehicle. The matching asks the pooling for the groups (from part 3 on). The simulator never calls the
  pooling, and the matching never calls the simulator.

| Moved from `mel_simulator.py` to `mel_matching.py` | |
|---|---|
| `MelMatchingProcess` | Test, once per minute. The simulator gives it the station of each rider (`dest`) and the side of the square (`side_km`) |
| `MelOptimalTransport` | Training, once per step |
| The matching lines of `train_step` | New method `MelOptimalTransport.match_step` |

**Done: commit f686ff6 on the branch `2026-12-29-pooling` (2026-12-29).** With fixed seeds all saved arrays are the same as before: 149 of 149 with
the old data (two trainings, three tests) and 58 of 58 with the new data (two tests).

## Part 2b. Pooling

Points 10-13, 15-17, 33, 49, 50, 52. Lines 1-17, 19-22, 44 and 46.

One new file, `adapters/mel_pooling.py`. The training and the test use the same functions, so the grouping rule is written once. The file does not
know the matching or the simulator. A group is the list of the stops of its vehicle: the pickups, then the station.

| Name | What it does | Lines |
|---|---|---|
| `Rules` | The settings of one vehicle type: seats, speed, smallest group (shuttle 4), 10 minutes open, 10 minutes wait, 5 minutes detour, 834 m | 4-6, 10, 12, 13 |
| `drive`, `keeps_limits` | The minutes of a route. The limits of all its riders | 7, 8, 12, 13 |
| `best_place` | One group and one new rider: the place on the route that adds the fewest minutes, or none | 7, 10-15 |
| `make_groups` | All riders of one step and one vehicle type: the groups. `start` = the current minute in the test (line 50), empty in the training (line 6) | 1-6, 14, 16, 17, 50 |
| `group_table` | The 101 training dates: for each possible trip the average riders per start cell, groups, km, and when the vehicle is free again. Also the riders who ask | 19-22, 44, 46 |

`best_place` is used three times: groups in the training, groups in the test, and riders who join a driving vehicle (line 51).

One thing that line 14 does not say in words: a rider cannot join a vehicle that is already at the station. Line 51 says it for the test (`E(g_v)`).

**Done: commit 8a92624 on the branch `2026-12-29-pooling` (2026-12-29).** Nothing uses the new file yet.

| Check | Result |
|---|---|
| Same groups as the separate check script (6 training dates, all three types) | 65,354 of 65,354, also the same minutes |
| Groups in the test, line 50 (3 dates) | 47,174 of 47,174 the same |
| A rider joins a driving vehicle, line 51 (3 dates) | 917,364 of 917,364 cases the same |
| Limits calculated again for all 101 dates | 0 of 1,087,316 groups break a limit. Every rider is in exactly one group of each type |
| Table against sums of the check script (4 dates) | 7,745 of 7,745 possible trips, all numbers the same |
| Four errors put into copies of the code | the comparison finds all four |

- Riders per trip on the 101 training dates: car 2.96, shuttle 6.47 (only groups with 4 or more, 628 per date).
- The numbers 2.6 and 4.8 in line 21 are from the 5-minute window, before Xun Li changed it to 10 minutes.
- Time: the table takes about 90 seconds, once per training.

## Part 3. Matching in the test

✅ Written and checked on 2026-12-29, commit `0037b9e`. Points 18-23, 25, 36, 39, 45, 46, 55. Lines 31-42 and 50-53.

**The switch** stands in the `fleet:` part of a configuration. Without it everything is as before.

```yaml
fleet:
  types:
    shuttle: {seats: 15, least_riders: 4, ...}
    car: {seats: 4, ...}
    scooter: {seats: 1, ...}
  pooling:
    enabled: true        # also possible: open_minutes: 10, longest_wait: 10, longest_detour: 5
```

| Where | Change |
|---|---|
| `MelMatchingProcess.matching` (in `mel_matching.py`) | Runs once per minute, as before. Pooling on: `matching_with_groups` (one minute), `join` (line 51), `allowed_pairs` (lines 32-38, 50), `best_plan` with `milp` (lines 39-42), `trips_of_step` (line 52). Pooling off: the old code |
| `MelRequestSimulator.init_requests` | Pooling on: a rider stays in the list until 10 minutes after asking. Pooling off: 5, as before |
| `MelVehicleSimulator.update_available_vehicles` | The trips come after the last minute of the step, when nobody can join any more. Then the arrival, the km and the battery are calculated once, from the whole route (line 52). The vehicle gets no second trip in the step (line 31) |
| `MelFleetModel.after_step`, `save` | Counts riders, not trips, for the service rate (line 53). New file `stops<k>.npz`: every stop of every trip with its minute (points 45 and 46), and each vehicle has its own number in it |
| `main` | Stops a training with pooling (part 4 is missing) and pooling with last-mile riders (point 47) |

Checks and results:

| Check | Result |
|---|---|
| Pooling off: 3 trainings and 5 tests with fixed random seeds, old code against new code | all 246 saved arrays are the same |
| Every minute again with separate code: who joins, the allowed pairs, the best plan | 1,200 of 1,200 minutes agree |
| Three errors put into copies of the code (shuttle from 3 riders, 11 minutes, worst place to join) and a wrong sign for the minutes | all found |
| 10 minutes, 5 minutes, seats, 4 riders for a shuttle, 834 m, one trip per vehicle and step, no rider twice, from the saved stops | no limit broken |
| Line 52: place, battery and the step when the vehicle is free again | all trips agree |

**Service rate against my earlier estimate:** the estimate was 76.1% of all riders, the simulator gives 85.5%. The reason is where the cars stand. The
estimate used the places of a run without pooling. With pooling fewer cars make a trip, so fewer free cars stand at a station (104, not 187, of
about 680 free cars) and more stand near the riders. My separate code gives 83.4% with the places of the run with pooling.

**Run 2** (same policy and same 15 dates as run 1, mean of 5 repeats; all percentages: of the riders who asked):

| | Run 1, pooling off | Run 2, pooling on |
|---|---|---|
| Lowest area | 49.4% | 81.7% |
| All riders | 60.9% | 85.5% |

## Part 4. Matching in the training

✅ Written and checked on 2026-12-29. Xun Li: the code is right, "yes" (2026-12-29). Commit `10053a1`. Points 31, 33, 36, 53, 55. Lines 18, 23-30, 43, 45 and 47-49.

The switch is the same as in part 3 (`pooling: enabled: true`). Without it the training is as before.

| Where | Change |
|---|---|
| `MelFleetModel.make_trips` (new, called in `main`) | Makes the group table once, before the first epoch, about 80 seconds for the 101 training dates |
| `MelOptimalTransport.match_trips` (new, in `mel_matching.py`) | One matching for all three types with `linprog` (lines 23-27). Result: the share of vehicles with riders per type and cell (line 28), and which trip they make (line 29) |
| `MelOptimalTransport.trip_limits` (new) | The parts of lines 23-26 that stay the same in every epoch, made once per step of the day |
| `MelFleetModel.train_step` | Pooling on: the riders served count all riders of a trip (lines 30, 43). Where the vehicles arrive, when they are free, and their battery (lines 45, 47-49). A separate method `drive_trips` was not needed: the code that already moves the vehicles is used, with the trips as input |
| `main` | A training with pooling is allowed now. The new data folder in the training needs pooling on |

The policy network, its input and its output are not changed (point 31). Idle vehicles, repositioning and charging stay as they were.

Checks and results:

| Check | Result |
|---|---|
| Pooling off: 3 trainings and 5 tests with fixed random seeds, old code against new code | all 246 saved arrays are the same |
| Test with pooling (part 3), 15 dates, before and after part 4 | all 84 saved arrays are the same |
| Lines 18, 23-30, 43 and 47-49 again with separate code, 12 steps of one epoch | all agree; the largest difference is 0.000004 vehicles or riders in the limits of lines 24-26 |
| All vehicles of a type together: free, on a trip, charging or stranded | always 100% of the vehicles of the type |
| Four errors put into copies of the code (goal without riders, trips without km, late arrivals reversed, no limit for shuttle groups) | all found |
| Point 53: the gradient against a small change of the policy, matching results held fixed | 14.56 against 14.61 |
| 1 seat for every type, old data, groups of 25 dates | 59.7% of all riders; without pooling 60.9% |
| Short training, 5 epochs | runs; all riders 83.7% in epoch 1, 86.9% in epoch 5 |

**Time:** about 15 seconds per epoch with pooling, 12 seconds without. 100 epochs take about 25 minutes, and the test comes after that.

**Same policy (of run 1), training against test** (percentages: of the riders who asked; trips and riders: per date):

| | Training, pooling on | Test, pooling on (run 2) |
|---|---|---|
| Lowest area | 79.1% | 81.7% |
| All riders | 83.7% | 85.5% |
| Shuttle | 106 trips, 661 riders | 12 trips, 103 riders |
| Car | 1,427 trips, 4,198 riders | 1,867 trips, 5,331 riders |
| E-scooter | 601 trips, 601 riders | 296 trips, 296 riders |

The service rates are close, but the training uses the shuttles much more than the test does. The training dates and the test dates are different.

## Part 5. Results

Points 43-45, 47.

- Run 3: 100 epochs with the new data folder and pooling on, then the test. **Done on 2026-12-29** (settings of run 1; only the data folder, the seats, the 4 riders for a shuttle and pooling changed).

  Riders served in % of the riders who asked, 06:00-10:00. Test: the same 15 dates for all runs, 5 repeats. Training: the training model, average riders of the 101 training dates (run 1: old rider data).

  | Run | Policy | Test | Training: lowest area | Training: all riders | Test: lowest area | Test: all riders |
  |---|---|---|---|---|---|---|
  | 1 | trained without pooling | without pooling | 51.6 | 60.6 | 49.4 | 60.9 |
  | 2 | the policy of run 1 | with pooling | 78.7 | 83.2 | 81.7 | 85.5 |
  | 3 | trained with pooling | with pooling | 85.2 | 88.9 | 85.7 | 89.1 |

  Two more policies in the same test with pooling (2026-12-29, Xun Li: "yes, run the two tests and add the rows"):

  | Policy | Test: lowest area | Test: all riders | Gain over no repositioning | All km per date | Km without a rider, in % of all km |
  |---|---|---|---|---|---|
  | Nobody repositions | 64.4 | 76.1 | - | 7,501 | 14.9 |
  | Jusup's policy (201 epochs, his stopping rule, trained without pooling) | 67.7 | 77.5 | +1.4 | 8,249 | 20.8 |
  | Run 2 | 81.7 | 85.5 | +9.5 | 16,734 | 55.8 |
  | Run 3 | 85.7 | 89.1 | +13.0 | 16,363 | 52.0 |

  Changes for Jusup's policy, outside the repository code: demand as riders / 1160; a move is at most what the vehicle can drive in one step;
  charging by the simple rule at 20% battery (also for "nobody repositions"; runs 2 and 3 charge by their policy). His vehicles reposition before the
  matching, as in his paper. His policy repositions about 250 vehicles per date, almost all before 07:20; in his own simulator it is the same.

  Trips and riders of run 3 per date:

  | Type | Training: trips | Training: riders | Test: trips | Test: riders | Test: riders per trip |
  |---|---|---|---|---|---|
  | Shuttle | 114 | 709 | 14 | 115 | 8.39 |
  | Car | 1,526 | 4,518 | 1,927 | 5,494 | 2.85 |
  | E-scooter | 566 | 566 | 361 | 361 | 1.00 |

  Km without a rider in the test, in % of all km: run 1 49.4, run 2 55.8, run 3 52.0. Open: the training predicts about 8 times more shuttle trips than the test makes.
### Four comparisons with pooling (decided by Xun Li, 2026-12-29 and 2026-12-30)

All use the first mile 06:00-10:00, 1,160 vehicles (except the vehicle-type groups in 3), the new riders, the same 15 test dates and 5 repeats. No repository code changes.

1. **Fairness, Jusup's method against ours** ("I want to draw more point in the curve"). Jusup: accessibility level p = 0, 0.2, 0.4, 0.6,
   0.75, 0.85. Ours: lambda_F = 0, 0.2, 0.4, 0.6, 0.8, 1, each 100 more epochs from run 3 (also lambda_F = 0).
   **Decision of Xun Li, 2026-12-30: "Fairness is needed not use pof".** The price of fairness is not used. Fairness is shown with the service rate of the
   lowest area and the gap between the areas (highest - lowest area), next to the service rate of all riders.
   p and lambda are not the same thing, so the methods are compared at the same service rate of the lowest area.
   **Changed on 2026-12-30:** p = 0.85 is not used. In that training the accessibility rule was broken in all 13 checked steps, so the policy did not learn
   and repositions almost nobody (0.2% of the vehicles). New points instead: p = 0.1, 0.3, 0.5. p = 0 and p = 0.2 are trained three times, because p = 0
   served fewer riders than p = 0.2 (73.0% against 84.2% of the riders who asked).
   **Correction:** the row "Jusup's policy" above was trained with the vehicles starting where the riders are. His paper starts them evenly for p = 0.
   The policy p = 0 of this comparison replaces that row.
2. **Fairness, one vehicle type against the mix** ("yes, use 1,160 AVs for every fleet"). 1,160 shuttles, 1,160 cars, 1,160 e-scooters, each with the
   six lambda_F and our method. The same number of vehicles is not the same number of seats: 17,400 / 4,640 / 1,160, the mix has 4,218.
3. **Shapley value** ("all I need": for the algorithm modules and for the vehicle types). v(S) = service rate with only the parts of S; once for all
   riders, once for the lowest area.
   - Modules: repositioning, pooling, learned charging (without it: the rule at 20% battery), fairness (lambda_F = 0.6; without it 0).
     Learned charging and fairness are parts of the trained policy. Without repositioning there is no trained policy, so there they change nothing.
     Agreed by Xun Li: "Yes, these four" (2026-12-30).
   - Vehicle types: 59 shuttles, 744 cars, 357 e-scooters. Every group of types keeps its own vehicles and gets its own training. No vehicles: 0.
4. **The six measures of Jusup's paper (section 5.3.2)** for his method and ours, with and without fairness ("using jusup paper's metric to compare
   our algorithm with jusup alogrithm, fairness version and non-fairness version"). Per time step, then the mean over the steps and dates:
   - accessibility: zones with at least one free vehicle / all 520 zones
   - fulfillment: zones with at least 90% of their requests served / zones with at least one request in the step (our choice, the paper does not say it)
   - utilization: vehicles with a rider trip, new or still driving / all vehicles
   - rebalancing: vehicles that reposition / all vehicles
   - pickup distance: metres from the matched vehicle to its first rider
   - service rate: riders served / riders who asked

**300-epoch version** (Xun Li, 2026-12-30: "after all the task, you can try to run epoch 300 version if it can finished before 9:00am"): the same settings, but 300
epochs for every policy that starts from zero, and the stopping rule off (it would stop after 100 or 200 epochs). The fairness policies again get 100 more
epochs from that policy. Order: the mix with the six lambda_F, the fleets with one type, the vehicle-type groups, the module groups. A group starts only if it can finish in time.

**Results page** ("all the result should use html to display"): `mel_mfc_eval_fleet/pooling_comparisons.html`.

**Results of the four comparisons (2026-12-30).** Test with pooling, riders served in % of the riders who asked, lowest area / all riders.

| Policy | 100 epochs | 300 epochs |
|---|---|---|
| Nobody repositions | 64.4 / 76.1 | - |
| Jusup, p = 0 (his stopping rule, 201 to 501 epochs, mean of 3 trainings) | 64.7 / 75.6 | - |
| Jusup, p = 0.1 (his stopping rule, 201 to 501 epochs) | 76.5 / 83.2 | - |
| Jusup, p = 0.2 (his stopping rule, 201 to 501 epochs, mean of 3 trainings) | 78.7 / 83.6 | - |
| Jusup, p = 0.3 (his stopping rule, 201 to 501 epochs) | 71.5 / 81.8 | - |
| Jusup, p = 0.4 (his stopping rule, 201 to 501 epochs) | 66.4 / 78.6 | - |
| Jusup, p = 0.5 (his stopping rule, 201 to 501 epochs) | 64.2 / 76.7 | - |
| Jusup, p = 0.6 (his stopping rule, 201 to 501 epochs) | 53.2 / 68.9 | - |
| Jusup, p = 0.75 (his stopping rule, 201 to 501 epochs) | 33.1 / 44.5 | - |
| Ours, the mix, lambda_F = 0 | 85.8 / 89.2 | 91.7 / 94.4 |
| Ours, the mix, lambda_F = 0.2 | 85.7 / 89.0 | 91.9 / 94.5 |
| Ours, the mix, lambda_F = 0.4 | 85.5 / 89.0 | 92.2 / 94.6 |
| Ours, the mix, lambda_F = 0.6 | 85.1 / 88.8 | 91.9 / 94.5 |
| Ours, the mix, lambda_F = 0.8 | 84.8 / 88.6 | 92.7 / 94.6 |
| Ours, the mix, lambda_F = 1 | 84.6 / 88.7 | 92.3 / 94.4 |
| Ours, 1,160 cars, lambda_F = 0 | 90.2 / 92.8 | 93.6 / 95.5 |
| Ours, 1,160 cars, lambda_F = 0.2 | 90.6 / 92.7 | 93.9 / 95.5 |
| Ours, 1,160 cars, lambda_F = 0.4 | 90.3 / 92.4 | 93.8 / 95.6 |
| Ours, 1,160 cars, lambda_F = 0.6 | 89.5 / 92.2 | 94.3 / 95.8 |
| Ours, 1,160 cars, lambda_F = 0.8 | 88.3 / 91.9 | 94.3 / 95.9 |
| Ours, 1,160 cars, lambda_F = 1 | 89.9 / 92.6 | 94.7 / 96.0 |
| Ours, 1,160 e-scooters, lambda_F = 0 | 40.2 / 52.4 | 41.9 / 53.8 |
| Ours, 1,160 e-scooters, lambda_F = 0.2 | 41.1 / 53.3 | 44.8 / 53.8 |
| Ours, 1,160 e-scooters, lambda_F = 0.4 | 41.8 / 53.0 | 46.7 / 52.8 |
| Ours, 1,160 e-scooters, lambda_F = 0.6 | 41.8 / 52.3 | 46.9 / 52.5 |
| Ours, 1,160 e-scooters, lambda_F = 0.8 | 41.8 / 51.4 | 47.0 / 52.4 |
| Ours, 1,160 e-scooters, lambda_F = 1 | 42.0 / 50.9 | 46.8 / 52.7 |
| Ours, 1,160 shuttles, lambda_F = 0 | 40.8 / 47.2 | 40.7 / 47.2 |
| Ours, 1,160 shuttles, lambda_F = 0.2 | 40.8 / 47.1 | 40.8 / 47.2 |
| Ours, 1,160 shuttles, lambda_F = 0.4 | 40.7 / 47.2 | 40.6 / 47.2 |
| Ours, 1,160 shuttles, lambda_F = 0.6 | 40.7 / 47.2 | 40.6 / 47.1 |
| Ours, 1,160 shuttles, lambda_F = 0.8 | 40.9 / 47.2 | 40.7 / 47.2 |
| Ours, 1,160 shuttles, lambda_F = 1 | 40.8 / 47.2 | 40.7 / 47.2 |

Fairness between the areas, test, ours with 300 epochs. Gap = highest area - lowest area, in points:

| Policy | Lowest area (%) | Gap | All riders (%) |
|---|---|---|---|
| Nobody repositions | 64.4 | 32.3 | 76.1 |
| Jusup, p = 0 | 64.7 | 30.3 | 75.6 |
| Jusup, p = 0.2 (his fairest) | 78.7 | 16.2 | 83.6 |
| Ours, the mix, lambda_F = 0 | 91.7 | 7.6 | 94.4 |
| Ours, the mix, lambda_F = 0.8 | 92.7 | 7.0 | 94.6 |
| Ours, 1,160 cars, lambda_F = 0 | 93.6 | 6.0 | 95.5 |
| Ours, 1,160 cars, lambda_F = 1 | 94.7 | 4.8 | 96.0 |
| Ours, 1,160 e-scooters, lambda_F = 0 | 41.9 | 37.7 | 53.8 |
| Ours, 1,160 e-scooters, lambda_F = 0.8 | 47.0 | 29.8 | 52.4 |
| Ours, 1,160 shuttles, lambda_F = 0 | 40.7 | 20.6 | 47.2 |
| Ours, 1,160 shuttles, lambda_F = 0.2 | 40.8 | 20.8 | 47.2 |

The gap must be read together with the lowest area: it is also small when all areas are served badly.

Second utility: riders served / all km of the AVs (Xun Li, 2026-12-30: "This could be another utility to compute fairness"). All km = to the first pickup, with
riders, repositioning, to a charging site.

| Policy | Riders per 100 km |
|---|---|
| Nobody repositions | 67.9 |
| Jusup, p = 0 to 0.75 | 21.3 to 43.7 |
| Ours, the mix, 100 epochs | 35.4 to 36.6 |
| Ours, the mix, 300 epochs | 30.0 to 31.6 |

Km are not in the training reward (lambda_E = 0), so no policy was trained for this utility.

Shapley values, 100 epochs only, in points (lowest area / all riders):

| Part | Value |
|---|---|
| 59 shuttles | +3.5 / +8.7 |
| 744 cars | +72.9 / +67.1 |
| 357 e-scooters | +9.3 / +13.3 |
| repositioning | +20.2 / +12.6 |
| pooling | +36.1 / +29.1 |
| learned charging | +7.2 / +3.9 |
| fairness (lambda_F = 0.6) | +0.5 / +0.0 |

- 100 epochs were not enough: with 300 epochs the mix and the cars are clearly better. The mix then also drives more: 20,024 km per date against 16,786.
- One training per point (Jusup p = 0 and p = 0.2: three), so differences of 1 to 2 points in the lowest area are not certain.
- The training of the group "repositioning + pooling" was not finished after 100 epochs. With the better result of Jusup's policy (p = 0.2) for this group, learned charging is only +3.1 / +2.4.
- Not done: the Shapley groups with 300 epochs (15 trainings, they would not have ended before 09:00).
- Our policies were trained with pooling, Jusup's without, as in his paper.

- The comparison page: training and test side by side, first the lowest service rate of an area and the global one, then trips and riders per trip.
- A change log for the pooling.
- Later, not in this plan: the three fleets (point 44), the viewer (point 46), the ideas of Section G.

### Half the fleet: 580 vehicles (2026-12-30)

Asked by Xun Li: half the vehicles, train again, compare Jusup's fairness with ours. Same riders, same 15 test dates, 5 repeats, same mix (30 shuttles, 372 cars, 178 e-scooters). Test, in % of the riders who asked; gap in points.

| Policy | Worst area | Gap | All riders |
|---|---|---|---|
| Jusup, no fairness (p = 0) | 44.4 | 44.3 | 61.1 |
| Jusup with fairness (p = 0.2) | 52.0 | 31.5 | 65.6 |
| Ours, no fairness (λ = 0) | 68.7 | 24.5 | 78.0 |
| Ours with fairness (λ = 0.8) | 73.8 | 17.0 | 78.1 |

- Fairness adds 5.1 points to our worst area (1.0 with 1,160 vehicles), better on 15 of 15 dates.
- Cost: decile 4 falls from 93.2 to 87.4, decile 1 from 78.1 to 75.5, and the vehicles drive 10% more km.
- Every policy was trained once. Ours: 100 epochs from the policy for 1,160 vehicles. Jusup: from zero with his stopping rule.

### Main policies on all 101 test dates (2026-12-30)

The first tests used 15 of the 101 test dates. The main policies are now also tested on the other 86 dates, 5 repeats
each. The new dates confirm the first 15. All values in % of the riders who asked; gap = highest minus lowest area, in points.

| Policy, 1,160 vehicles | 15 dates: worst / gap / all | 86 new dates: worst / gap / all | 101 dates: worst / gap / all |
|---|---|---|---|
| Nobody repositions | 64.4 / 32.3 / 76.1 | 63.3 / 33.7 / 75.9 | 63.5 / 33.5 / 75.9 |
| Jusup with fairness (p = 0.2), mean of 3 trainings | 78.7 / 16.2 / 83.6 | 78.4 / 16.3 / 83.7 | 78.5 / 16.3 / 83.7 |
| Ours without fairness (λ = 0) | 91.7 / 7.6 / 94.4 | 92.1 / 7.2 / 94.5 | 92.0 / 7.2 / 94.5 |
| Ours with fairness (λ = 0.8) | 92.7 / 7.0 / 94.6 | 93.0 / 6.6 / 94.7 | 93.0 / 6.7 / 94.6 |
| Only cars, without fairness | 93.6 / 6.0 / 95.5 | 93.6 / 6.0 / 95.4 | 93.6 / 6.0 / 95.4 |
| Only cars, with fairness (λ = 0.8) | 94.3 / 5.3 / 95.9 | 94.4 / 5.1 / 95.9 | 94.4 / 5.1 / 95.9 |

The Shapley values, the price of fairness and the 580-vehicle tests still use the 15 dates.
