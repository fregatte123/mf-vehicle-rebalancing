<!-- Xun Li let Claude modify (2026-12-27): new file, the design of the pooling feature. -->
<!-- Xun Li let Claude modify (2026-12-31): new point 59 and line 54, a vehicle may reposition right after its trip (test). -->

# Pooling: design

**Status (2026-12-30): all points and formula lines are agreed. Not checked: only the charging power of the Holon (point 44).** The code is written part by part,
each part only when Xun Li says so. Written: the dataset (parts 1a and 1b of `docs/pooling_code_plan.md`).

Topic: first mile, 06:00-10:00, 1,160 vehicles (59 shuttles, 744 cars, 357 e-scooters).

**How to read this file**

| Tag | Meaning |
|---|---|
| ✅ AGREED | Xun Li checked this point and agreed. |
| ⬜ NOT CHECKED | Xun Li has not agreed yet. |
| 🔄 CONFIRM AGAIN | Xun Li confirmed the old text, and Claude proposes a change. The change does not count until Xun Li confirms it. |

- **A confirmed point or line is never changed without asking.** Claude shows the old and the new text and asks Xun Li to confirm. The old text
  stays here until then. (Xun Li, 2026-12-29)
- "Rule" is what the code must do. "Not" names a wrong way to read it.
- "Basis" says where a point comes from: a message of Xun Li, a paper, or Claude.
- New points get the next free number, so the old numbers stay the same.
- We go through the ⬜ points one by one. When all points are ✅, we do the final check in Section 3.
- Section 2 shows how the points work together. Nothing in it is decided unless its point in Section 1 is ✅.

| Part | Points | Agreed |
|---|---|---|
| A. Demand in the test | 1, 4-8, 48 | all |
| B. Building a group | 10-13, 15-17, 49, 50, 52 | all |
| C. Giving vehicles to groups | 18-23, 25 | all |
| D. Policy and training | 31, 33, 36, 37, 53, 55-58 | all |
| E. Switch, checks and runs | 39, 43-47 | all |
| Formula lines (Section 2.0) | 1-53 | all |

## 1. Keypoints

**Words used in the rules**

| Word | Meaning |
|---|---|
| Record | One AToM trip in our data file, with a start time, a start point and a station. |
| Minute 08:05 | From 08:05:00 to 08:05:59. The test works minute by minute. |
| Step 08:00-08:20 | The minutes 08:00 to 08:19. |
| Distance | Straight line, as today. |
| Drive time | Distance / speed of the vehicle type: speed without riders until the first pickup, speed with riders after it (today's settings). |
| Group | Riders with one planned route, not yet a vehicle. |
| Trip | One vehicle with the riders it picks up. |

### A. Demand in the test

#### 1. Number of riders: a Poisson draw, made once with the new data · ✅ AGREED

- **Rule:** `riders of a record on a date = Poisson(weight x 10%)`, drawn once for each record and date **when the new data is made** (point 57).
  - `weight` = real count of the station on this date in this time band / number of AToM trips to this station in this band.
  - The seed is fixed: 0 for the test data and 1 for the training data. With the same seed, the test riders would be almost copies of the training
    riders. (Xun Li: "yes to both", 2026-12-29.)
- **Example:** Poisson(56.5 x 10%) = Poisson(5.65), for example 6 riders.
- **Not:** no rounding of 5.65. The simulator does not draw again, it takes every rider of the date exactly once. Poisson(1) would remove 37% of the
  riders and copy others.
- **Basis:** Xun Li: "it looks right ... we don't modify it" (the draw), and Xun Li: "yes to all, start the new dataset" (2026-12-29) (its place). Engelhardt et al. 2020 also use Poisson.

#### 4. Start minute: random in the record's 30-minute period · ✅ AGREED

- **Rule:** `minute = start of the period + random whole number from 0 to 29`, every number with the same chance.
  - The period is the record's start time rounded down to :00 or :30. The exact start time is not used for anything else.
  - Each rider has an own draw. Two riders may get the same minute.
  - The rider's 20-minute step comes from the new minute, not from the record.
- **Example:** 08:13 gives 08:00-08:29. Its 4 riders get, for example, 08:02, 08:11, 08:19 and 08:27. The last one asks in the step 08:20-08:40.
- **Not:** not around 08:13.
- **Basis:** Xun Li: "random select a new time in 8:00-8:30 for each request". AToM paper, page 24.

#### 48. AToM's end time and train departure time are ignored · ✅ AGREED

- **Rule:** a trip ends when the vehicle reaches the station, as today. Trains are not simulated and a rider has no deadline.
- **Example:** start 08:27, wait 4 minutes, ride 6 minutes: the trip ends at 08:37.
- **Not:** AToM's end time or train time is not moved, checked or read.
- **Basis:** Xun Li: "we just ignore the end time and the train departtime".

#### 5. Start point: a random street point in the record's area · ✅ AGREED

- **Rule:** the area is the census area (SA1) of the record's start point. Each rider gets one of the area's street points.
  - Street points of an area: the start points of all AToM trips, of any mode, that start in this area between 06:00 and 10:00. The extra
    trips give only the points. They add no riders.
  - Chance of a point = number of these trips starting at the point / number at all allowed points of the area.
  - Allowed: 0.8-8 km from the record's station and inside our study area.
  - Each rider has an own draw. Two riders may get the same point. If no point is allowed, the rider keeps the record's point.
- **Example:** in an area, 4 trips start at point A, 3 at B, 2 at C and 1 at D. A rider gets A with 40%, B with 30%, C with 20%, D with 10%.
- **Where the points come from:** AToM's trip file (`output_legs.csv.gz`) has the start point of every trip. The map of the areas is from the
  Australian Bureau of Statistics. We check in which area each start point lies.
- **Not:**
  - not a random place inside the area, and not a point of a neighbour area
  - not only the points of our own demand: they are about 2 per area, so many riders would still stand together
  - not only homes: 40% of our riders do not start at home
- **Limit of the data:** our riders start in 696 areas. Points per area: smallest 1, median 6, largest 38. 81 areas (12%) have fewer than 3,
  with 10% of the riders. 31 of them have only 1 point (4% of the riders): there only the minute is spread.
- **Basis:** Xun Li: "we spread the one request to the whole SA1", "yes I agree". AToM paper, page 24. It uses the number of addresses as the
  chance. We do not have it per point.

#### 6. The rider keeps the station and the decile of the record · ✅ AGREED

- **Rule:** destination = the record's station. Decile = the record's decile. It is the same area, so nothing has to be calculated again.
- **Basis:** Claude, Xun Li agreed.

#### 7. Minute and point are drawn when the new data is made, with an own random generator · ✅ AGREED

- **Rule:** the order in the script: (1) Poisson draw of point 1, (2) a minute for each rider, (3) a start point for each rider, (4) sort the riders
  by date and by the new minute into the 20-minute steps.
  - The generator of (2) and (3) has a fixed seed and is separate from the one of point 1.
- **So:** all runs and the training groups use exactly the same riders.
- **Why before the first step:** a rider of the 08:44 record can get 08:33, a step earlier than the record.
- **Basis:** Xun Li: "first do poisson and then do the spreading", "I agree with 7", and Xun Li: "yes to all, start the new dataset" (2026-12-29).

#### 8. The switch for the spreading is the data folder · ✅ AGREED

- **Rule:** the configuration names the data folder (`model.input_data_path`). Old folder: riders as today. New folder: spread riders. There is no extra
  setting. It does not depend on the pooling switch.
- **Why:** with the old folder and pooling off, the test must give today's results (point 39). And we can see the effect of pooling alone.
- **Basis:** Xun Li: "yes I agree 8, we need a switch", and Xun Li: "yes to all, start the new dataset" (2026-12-29).

### B. Building a group

#### 49. Two steps, and own groups for each vehicle type · ✅ AGREED

- **Rule:**
  1. **Paths:** list the groups that can share a vehicle, each with its planned path. Each vehicle type has own groups, made from the same
     riders with the seats and the speed of the type.
  2. **Choice:** give groups to vehicles so that the most riders are served. Each rider is served at most once.
- **Example:** 7 riders are one shuttle group, and at the same time two car groups (4 and 3) and 7 single e-scooter riders. Only one of these
  ways is used for each rider.
- **Not:** not one set of groups that is cut into parts for the cars. That gives 2.2 riders per car trip instead of 2.8 (estimate).
- **Basis:** Xun Li: "yes" to the two-step way with own groups and paths for each type. Alonso-Mora et al. 2017.

#### 50. One place can need several vehicles · ✅ AGREED

- **Rule:** a group is made of riders, not of places. If a street point has more riders than one vehicle can take, they are in different groups,
  and several vehicles come to this point.
- **Example:** 10 riders at one point to one station: three cars take 4, 4 and 2, or one shuttle takes all 10.
- **Basis:** Xun Li: "the same place may have many passengers, one agent may can't pick them".

#### 10. A new rider is inserted at the best place in a route · ✅ AGREED

- **Rule:** when a rider asks, do this once for the car groups and once for the shuttle groups. Try every position in every open group of this
  type to the same station, but only after the riders already picked up (line 14, confirmed 2026-12-29).
  - Allowed: points 11-13 hold for **all** riders of the group, not only for the new one.
  - Choose the allowed position that adds the least time to the route (first pickup to station).
  - Same time: the group that opened first. The order of the old riders never changes.
  - No allowed position: the rider opens a new group. Riders of the same minute are handled one after the other.
- **Example:** the route is A, B, station. Rider C is tried as C-A-B, A-C-B and A-B-C.
- **Basis:** the insertion method of Ng et al. 2025 and FleetPy. Xun Li agreed with lines 14-17.

#### 11. A group stays open for 10 minutes, also when it is full · ✅ AGREED

- **Rule:** lines 4 and 5: if the group opens in minute t, riders of the minutes t to t+9 can join. It closes at minute t+10.
  - The 10 minutes count from the first request of the group, even if another rider is picked up first.
  - They only say who can join. The vehicle does not wait for them (line 6).
  - A full group (4 riders in a car group, 15 in a shuttle group) takes no more riders.
- **Example:** opened at 08:00: a rider of 08:09 can join, a rider of 08:10 cannot.
- **Not:** this is not the longest wait of a rider. That is point 12, also 10 minutes, but counted for each rider from asking to pickup.
- **Why 10:** the vehicle is already driving, so a longer window costs no waiting time. Check on 3 test dates (Claude's calculation, not the
  simulator), cars chosen first: 5 minutes 74.5% served, 10 minutes 74.8%, no limit 74.8%. Shuttles chosen first: 73.8%, 74.4%, 74.5%.
- **Basis:** Xun Li: "why do not we make the window from 5 to 10", "4 5 6 14 confirmed" (2026-12-29). Before: 5 minutes.

#### 12. A rider is picked up at most 10 minutes after asking · ✅ AGREED

- **Rule:** arrival of the vehicle at the rider's point - minute of asking <= 10 minutes, for every rider of the group.
  - Checked twice: when a rider joins (with the assumed times of point 15) and when a vehicle is chosen (with its real position and speed).
- **Example:** a rider who asks at 08:00 is picked up by 08:10.
- **Basis:** Xun Li agreed with lines 12 and 38. Engelhardt et al. 2020 use 8 minutes. Today the latest pickup is 7 (car) to 10.6 minutes (e-scooter).

#### 13. The detour of a rider is at most 5 minutes · ✅ AGREED

- **Rule:** detour = (arrival at the station - own pickup) - direct drive time from the own start point, at the same speed. At most 5 minutes.
  - The way to other riders counts as detour. The wait before the pickup does not.
- **Example:** the direct ride takes 6 minutes, so the rider is at the station at most 11 minutes after the own pickup.
- **Basis:** Claude, Xun Li agreed with line 13. Engelhardt et al. 2020 use 40% of the direct ride instead.

#### 15. First distance in the grouping: the full matching radius · ✅ AGREED

- **Rule, grouping (the vehicle is not known):** assume that the vehicle stands at the matching radius, 834 m from the first rider of the route.
  `first pickup = minute of the first request + 834 m / speed` (line 6): 2.0 minutes for a car, 4.5 for a shuttle. Points 12 and 13 use these planned times.
- **Rule, matching (the vehicle is known):** use the real distance. In the test, from the vehicle's exact point to the first rider. In the training,
  between the two cells.
- **Example:** the first request is at 08:00, so the planned first pickup of a car is 08:02. The chosen car is 300 m away and is there at 08:00.7.
- **Not:** not half of the radius, not a random distance. The 834 m is never the real trip.
- **Why:** if every rider is in time for a vehicle at 834 m, every closer vehicle is also in time. In a check on 8 test dates, half and random
  served fewer riders, for cars and for shuttles.
- **In the test:** every minute, the riders without a vehicle are grouped again for each vehicle type. The plan starts in the current minute m, not
  at the first request (line 50). Example: A asked at 08:00 and still waits at 08:03: planned pickup by a car at 08:05, not 08:02.
- **Basis:** Xun Li: "use radius as the first distance". The matching part is Claude's proposal and is checked with line 37 and point 33.
- **Changed 2026-12-29, confirmed by Xun Li with line 6.** Before: closing minute + 834 m / speed. The text "In the test" was confirmed on 2026-12-29 ("yes").

#### 16. No stop time · ✅ AGREED

- **Rule:** a pickup takes 0 minutes. Next pickup = last pickup + distance / speed. The station adds nothing.
- **Example:** the car route C-A-B-station takes 7.5 minutes from the first pickup, not 9.0 with 0.5 minutes for each of the 3 stops.
- **Why:** today's model without pooling has no stop time either, so pooling on and off can be compared.
- **Price:** shuttles look too good, because they make more stops. In a check on 8 test dates they served about 27% more riders than with 0.5
  minutes, cars about 1% fewer. If a result says that shuttles are better than cars, check it once with 0.5 minutes.
- **Basis:** Xun Li: "I think we can give up 0.5. because the distance is a simple version". Engelhardt et al. 2020 use 30 seconds.

#### 52. Straight lines now, real street distances later · ✅ AGREED

- **Rule:** all distances of a group are straight lines, as today: to the first rider, between the riders and to the station. Real distances from
  OpenStreetMap come later, after the idea is verified.
- **Price:** real trips are longer, so the results with pooling are too optimistic.
- **Not:** no street routing in this version.
- **Basis:** Xun Li: "in the future we can compute real distance for each group by openstreet map, but now we need to verify our idea fast".

#### 17. Riders join while the vehicle drives · ✅ AGREED

- **Rule:** the vehicle starts at the first request (line 6) and the group stays open for 10 minutes (point 11). A rider of these 10 minutes can
  join while the vehicle drives, after the riders who are already picked up (line 14). The vehicle turns to the new rider at once (line 7).
- **Example:** a car picks up rider 1 at 08:02.0 and drives to the station. Rider 2 asks at 08:04. The car turns at 08:04 and is there at 08:05.6.
- **Not:** the vehicle does not have to reach its next stop first.
- **Why:** check on 3 test dates (Claude's calculation, not the simulator), cars chosen first: turning at once 74.8% served, only after the next
  stop 71.5%. Shuttles chosen first: 74.4% and 71.3%.
- **Basis:** Xun Li: "Confirm line7" (2026-12-29). Ng et al. 2025 and FleetPy also add riders while the vehicle drives.

### C. Giving vehicles to groups

#### 18. The plan that serves the most riders, over all waiting riders · ✅ AGREED

- **Rule:** take the plan that serves the most riders over **all** waiting riders together, not the best plan for one group. A group of 4 or
  more can use one shuttle or several cars.
- **Example:** Section 2.2.
- **Basis:** Xun Li: "Yes to all" (2026-12-29, points 18-23, 25, 33). Before: over all closed groups.

#### 19. The vehicle is chosen while the group is still open, and starts at once · ✅ AGREED

- **Rule:** the vehicle is chosen as soon as a free vehicle can take the waiting riders, at the earliest in the minute of the first request (a
  shuttle: when 4 riders wait, point 20). It starts to drive at once. The group stays open for 10 minutes after the first request (point 11).
- **Example:** A asks at 08:02 and a free car is near. The car starts at 08:02. Riders of 08:02 to 08:11 can join.
- **Not:** the vehicle does not wait until the group closes.
- **Why:** check on 3 test dates (Claude's calculation, not the simulator; vehicles chosen one by one, cars first, no minimum for a shuttle).
  Only the start is different: wait until the group closes 71.9% served, start at once 74.5%. Average wait 6.5 and 3.5 minutes.
- **Basis:** Xun Li: "Yes to all" (2026-12-29, points 18-23, 25, 33), and "I think the trip should start immediately not group close".
  Before: the vehicle was chosen after the group closed.

#### 20. A shuttle takes only groups of 4-15 waiting riders · ✅ AGREED

- **Rule:** a shuttle can start as soon as 4 or more riders who can share it are waiting (exactly 4 is allowed). This is decided every minute
  together with the cars and e-scooters. After the start more riders can join, up to 15 seats and until the group closes.
  - Every waiting rider can also take a car or an e-scooter, in a group of any size, also with 4 or more. The matching decides (line 39).
  - With fewer than 4 waiting riders only the shuttle is not possible. Nobody is kept waiting for a shuttle.
- **Example:** 6 riders wait. Possible plans: one shuttle, or two cars, or one car and two e-scooters.
- **Where the minimum is checked:** not in the grouping (lines 4-17) and not in the list of trips (line 32), but when a shuttle takes a group
  (test: line 36, training: lines 20, 22 and 26).
- **Check on 3 test dates** (Claude's calculation, not the simulator, vehicle places from an old run without pooling): 76.1% served, but only 13
  shuttle trips per date with 9.3 riders, because a car has 4 seats and is faster. With "more than 4": 76.0% and 7 shuttle trips.
- **Small difference to the training:** the training plans a shuttle from the first request, but in the test it starts when 4 riders wait. In the
  training groups of 4 or more, the 4th request comes 4.2 minutes after the first on average (6 training dates).
- **Basis:** Xun Li: "Yes to all" (2026-12-29, points 18-23, 25, 33). Before: only closed groups of 4-15 riders.

#### 21. A car takes a group of 1-4 waiting riders, or a part of it · ✅ AGREED

- **Rule:** a car takes a car group of waiting riders, or a part of it in the same order (line 32). The groups are made new every minute from all
  waiting riders. After the start more riders can join, up to 4 seats and until the group closes.
- **Example:** A-B and C-D are two car groups. Two e-scooters take A and C. In the next minute B and D can form a new group.
- **Basis:** Xun Li: "Yes to all" (2026-12-29, points 18-23, 25, 33). Before: only closed groups, and left-over riders of
  different groups did not form a new group.

#### 22. An e-scooter takes 1 waiting rider, also one out of a group · ✅ AGREED

<!-- Xun Li let Claude modify (2026-12-30): new speed and battery. A 15-minute limit for the ride was added and removed again on the same day. -->

- **Rule:** the rider goes directly to the station. E-scooters are given in the same minute and in the same decision as cars and shuttles.
  The ride has **no time limit**. The e-scooter must be within 834 m of the rider, like all types (line 37).
- **Example:** a rider 2 km from the station (8 minutes) can take an e-scooter, and also a rider 8 km away (32 minutes).
- **Why:** few riders stay alone. Otherwise most of the 357 e-scooters would stand still.
- **Attention:** in the old test (1,160 vehicles), 40% of the e-scooter rides would take more than 15 minutes at 15 km/h, 20% more than
  20 minutes, and the longest 32 minutes. The service rate does not show this.
- **Speed:** 15 km/h, with and without a rider, the general speed of real human riders. The legal limit for riders in Victoria is 20 km/h.
  Sources: Pazzini et al. 2022 (204 e-scooters in Trondheim, 15.4 km/h), Kegalle et al. 2025 (e-scooters limited to 20 km/h, 16.7 to 18.1 km/h),
  Abouelela et al. 2023 (whole trips, about 12 km/h, about 15 km/h in the morning). Without a rider it is an assumption: no source shows this speed.
- **Battery:** 60 km range, before 30 km. Example vehicle: Segway Max S100 with the 1,033 Wh battery (Segway's page: 80 km at 20 km/h with 85 kg).
  1,033 Wh / 15.9 Wh per km (Jia and Gao 2025, shared e-scooters in 100 European cities) = 65 km; 60 km leaves a little for the self-driving, whose
  energy is not known. The swap stays 20 minutes (one step). For the settings: 20 battery bands of 3 km, before 10.
- **Basis of the speed and the battery:** Xun Li: "escooter speed 15 battery 60 seat 1" (2026-12-30).
  Before that: "we can use the general speed used by real human ride escoooter", then "ok" to the question if 15 km/h is the
  right number (2026-12-30). Before, on the same day: 9 km/h ("ok use 9"), from a news article on the Victorian trial (NewsWire, 4 April 2024) and
  the UK national evaluation of e-scooter trials, section 3.5 (2.2 km in 14 minutes = 9.4 km/h, whole trips).
- **Settings:** they still have 9 km/h and 30 km. The formula lines (32 in the test, 20-25 in the training) and the code need no change.
- **Basis of the rule:** Xun Li: "remove 15 min limit" (2026-12-30). Before, on the same day: at most 15 minutes ("we should plus the 15-minute
  limit, which may affact both training and testing"). Before that: no limit (Xun Li: "Yes to all", 2026-12-29, points 18-23, 25, 33).
  Before that: only after the own car group was closed.

#### 23. Every minute: first join a driving vehicle, then decide all waiting riders together · ✅ AGREED

- **Rule:** every minute, in this order:
  1. A rider without a vehicle tries to join a vehicle that is already driving (lines 14 and 15, with the real minutes of this vehicle).
  2. All riders who are still waiting and all free vehicles are decided together (lines 31-42): first the most riders, then, for the same number
     of riders, the least total vehicle time (Section 2.2).
- **Example:** a rider asks at 08:04. A car with 2 riders drives nearby to the same station, and an empty car stands nearby. If the limits hold,
  the rider joins the car with 2 riders, and the empty car stays free.
- **Not:** not the nearest vehicle for one group after the other. We do not keep a vehicle back for a later group.
- **Basis:** Xun Li: "Yes to all" (2026-12-29, points 18-23, 25, 33). Idea of step 2: Alonso-Mora et al. 2017, as described in the FleetPy
  paper. Before: only step 2, with closed groups.

#### 25. A waiting rider without a vehicle tries again every minute · ✅ AGREED

- **Rule:** until no vehicle can pick the rider up within 10 minutes after asking, or until the step ends. Then the rider is lost.
- **The 5 minutes of today (agreed by Xun Li with line 38):** with pooling on, the 10 minutes of point 12 replace the rule that a rider is
  matched only in the first 5 minutes after asking. With pooling off, the 5 minutes stay.
- **Basis:** Xun Li: "Yes to all" (2026-12-29, points 18-23, 25, 33). Before: a closed group tried again, from its closing minute.

### D. Policy and training

#### 31. The policy still decides repositioning and charging · ✅ AGREED

- **Rule:** the policy decides for each vehicle type where free vehicles go and which vehicles charge. Its network, inputs and outputs stay as
  today. It does not decide who shares a vehicle or which vehicle takes a group: that is a fixed rule (lines 1-42 and 50-51).
- **Basis:** Xun Li: "yes" (2026-12-29).

#### 59. After a trip, the policy decides again: stay at the station, or move (test only) · ✅ AGREED, details ⬜ NOT CHECKED

- **Old rule (line 52):** after its trip, a vehicle stands at the station until the next step.
- **New rule, agreed by Xun Li on 2026-12-31 ("Yes, change the test"):** as soon as the trip ends, the policy decides again for this vehicle:
  stay at the station, or move to a better place. It can move only as far as it can drive before it is free again (line 54).
- **Example:** a car ends its trip at 06:08. 12 minutes are left until 06:20, so it can drive at most 5 km (25 km/h). At 06:20 it is free at
  the new place. Before, it stood at the station until 06:20, and without a new trip until 06:40.
- **Details, added by Claude, ⬜ not checked by Xun Li:**
  - The policy sees the type, the station and the battery after the trip. Everything else (where the vehicles are, demand, time) is the same
    as for the other vehicles in this step.
  - If the policy asks for a longer drive, the vehicle keeps the direction and drives only as far as it can.
  - If the policy wants the vehicle to charge, it stays at the station. It goes to charge at the next step start, as today.
- **Not changed:** one trip per vehicle and step, no riders on this drive, the matching, and the training. The training comes later, in its own
  part: until then the policy does not know that vehicles can leave the station after a trip.
- **Switch:** `reposition_after_trip: true` in the fleet settings. Without it, everything is as before.
- **Why:** with 580 vehicles, 63% of the vehicles got no new trip in the first step after their trip. They stood 30 minutes on average until
  the policy could reposition them (15 test dates, 5 repeats).
- **First test, 2026-12-31** (580 vehicles, our policy with fairness, not trained for the rule, 15 test dates, 5 repeats), in % of the riders:

  | | Old rule | New rule |
  |---|---|---|
  | All areas | 81.5 | 85.3 |
  | Lowest area | 78.6 | 79.5 |
  | Gap between the areas, in points | 14.6 | 14.8 |
  | km of all vehicles per morning | 14,330 | 17,306 |

  Switch off: all saved results are the same as before the change (same random numbers, 5 test dates).
  Xun Li, 2026-12-31: "good we can accept it".

#### 33. The training gets the groups as a table of averages · ✅ AGREED

- **Rule:** the training cannot form groups, because it does not know exact points and minutes. So the groups are formed once **before** the
  training, with single riders:
  1. Take the 101 training dates with exact riders: Poisson draw, new minute, new start point (points 1 and 4-7).
  2. Form the car groups and the shuttle groups with the same rule and the same code as in the test (part B).
  3. Store the averages: a trip of type k that starts in cell j in step t picks up `a[k, j, i, t]` riders in cell i.
  - The start cell is the cell of the first pickup. The riders can come from several cells, but all go to the same station.
  - The table does not change during the training. E-scooters always have 1 rider, in the start cell.
- **Example:** a car group has 2.6 riders on average over all cells: 1.4 in the start cell and 1.2 in other cells.
- **Not:** not all riders in the start cell. 61% of the car groups and 61% of the shuttle groups have riders from more than one cell.
- **Why the table can be made before the training:** the grouping assumes a vehicle at 834 m from the first rider (point 15), not a real place.
  So the groups do not depend on where the policy sends the vehicles. (Xun Li: "Yes to all", 2026-12-29. Before: a group closes before it gets
  a vehicle.)
- **Other way:** Paparella et al. 2024 calculate the chance that trips can share from the average demand, with a formula. It is published, but
  it checks every combination of trips, which is too many for a shuttle with 15 seats, and it does not know our limits.
- **Basis:** Xun Li agreed with lines 20, 21 and 30. Close, but not the same: Engelhardt et al. 2023 and Namdarpour & Chow 2025 also pool single riders in a simulation and use
  the result per zone for the repositioning.

#### 36. The objective keeps its formula · ✅ AGREED

- **Rule:** SR = riders served / riders who asked, for all riders and for each of the 11 areas. A trip with 5 riders counts 5. Each rider counts
  in the area of the own start point. The fairness part and the battery part do not change.
- **Basis:** Xun Li agreed with lines 30 and 43.

#### 53. Pooling changes the matching result, and the policy learns from it. The learning method stays as today · ✅ AGREED

- **Rule:** pooling -> groups -> matching result (share of vehicles with riders and riders per trip, for each vehicle type) -> riders served ->
  the policy learns where to send each vehicle type.
- **Example:** two cells with 8 riders and 2 cars each. In cell 1 all riders go to one station, in cell 2 to 8 different stations. Without pooling
  both cells look the same: 2 riders served. With pooling, the 2 cars serve 8 riders in cell 1 and 2 riders in cell 2.
- **In the code, as today:** served = F x matched x n. In the derivative, F (free vehicles, line 18) is the variable. The matching results
  (lines 28-29) and the table of groups are constants. The matching is solved again in every training step.
- **Basis:** Xun Li: "pooling indirectly affact the policy learning, because the matching prob is based on the pooling", and "yes" to this text.

#### 55. The programs that solve the two matchings · ✅ AGREED

- **Rule:** both come from the Python library SciPy, which the project already uses.

| | Today | With pooling |
|---|---|---|
| Training | `linprog` (HiGHS) | the same: `linprog` (HiGHS), because x is a share (line 27) |
| Test | `linear_sum_assignment`: one vehicle gets one rider | `milp` (HiGHS), because a vehicle gets a group and x is 0 or 1 (line 42) |

- **Why a new one in the test:** `linear_sum_assignment` can only make pairs. It cannot know that a rider stands in several groups (line 41).
- **Setting:** `milp` with `mip_rel_gap=0`. The default stops when the plan is within 0.01% of the best one. Then the most riders are found, but not
  always the least trip minutes of line 39.
- **Pooling off:** the test keeps `linear_sum_assignment`.
- **Time in the training, measured with my check script:** the groups of 12 dates and 12 steps of matching in 3 seconds.
- **Time in the test, measured with my check script** (3 test dates, one core, not the simulator):

| Way to choose | Choosing, per date | Whole test, per date | Riders served, of all who asked |
|---|---|---|---|
| `milp` | 1.10 s | 6.2 s | 76.1% |
| Today's pair solver, fixed order car, shuttle, e-scooter | 0.02 s | 5.3 s | 76.0% |
| Greedy, best pair first | 0.01 s | 5.3 s | 76.2% |

  Most of the time is for making the groups. The three service rates are too close to say that one way is better. Only `milp` always solves
  line 39 exactly.
- **Basis:** Xun Li: "yes, use milp" (2026-12-29). The setting `mip_rel_gap=0` was added by Claude so that line 39 is solved exactly.

#### 37. The demand in line 19 counts the same riders as the training groups · ✅ AGREED

- **Rule:** with their random minute and street point (points 4, 5 and 33). Not the old minute and point of the record.
- **Example:** the record says 08:44. The rider gets 08:31 and a point in cell 12. The rider counts in the step 08:20-08:40 and in cell 12.
- **Why:** with today's training demand, 39% of the riders are in another cell or step than in the test. With this rule it is 3%.
- **Basis:** Xun Li: "yes" (2026-12-29).

### E. Switch, checks and runs

#### 56. The demand numbers per cell count each rider at the random minute and street point · ✅ AGREED

- **Rule:** number of a cell = average riders who ask there in this 20-minute step / 1,160 vehicles. Each rider is counted at the random minute and
  street point of points 4 and 5, not at the place and minute of the record.
- **Used for:** (1) the policy input, 625 numbers per step as today, and (2) the start places at 06:00: the vehicles stand where the riders of
  06:00-06:20 ask.
- **Example:** 6 riders of one record in cell 12. With street points, 4 are in cell 12 and 2 in cell 13. The numbers count 4 and 2, not 6 and 0.
- **Size:** the riders of 06:00-06:20 are in 45 cells today and in 106 cells with street points. 36% of the vehicles start in another cell.
- **Training and test:** the average of the training dates in the training, of the test dates in the test, as today.
- **Switch:** with spreading off (point 8), as today.
- **Basis:** Xun Li: "yes, count at the random minute and street point" (2026-12-29). Found by Claude in the final check.

#### 57. The new data has the same pattern as the old data: one row = one rider, weight 1 · ✅ AGREED

- **Rule:** a new script makes the new data once, in a new folder with the same file names as today. In `days.npz` every row is one rider on one date,
  with the weight 1, an own minute and an own street point. All other columns are as today. New is only the column with the date.

| | Old data | New data |
|---|---|---|
| One row | a record, for all dates | one rider on one date |
| Weight | for example 56.5 on this date | 1 |
| Riders | Poisson(56.5 x 10%), for example 6 riders with the same place and minute | 6 rows, each with an own place and minute |
| Rows, 06:00-10:00, 101 dates | 1,794 | about 658,500 (training), 669,100 (test) |

- **The 10% and the Poisson draw are already in the new rows.** The simulator must not use them again.
- **Demand per cell** (points 37, 56): the formula of today, counted with the new rows.
- **OD table:** no new one. The folder has a copy of the old file, because the program always opens it. With pooling on it is not used. So a training
  with the new data must have pooling on. The code stops with a message if not.
- **All stations:** the new `days.npz` also has the list of all 60 stations. 2 of them have riders only after 10:00, so they are not in the rows of
  06:00-10:00. Without the list, the e-scooters could not swap batteries there. (Xun Li: "yes to both", 2026-12-29.)
- **Old data:** the script `mel_dataset.py` and its files are not changed.
- **Basis:** Xun Li: "we can make the new spreading data's weight =1, so they have same pattern", "we don't need to create a new OD table", "the old
  logic should not be changed" (2026-12-29). Xun Li: "yes to all, start the new dataset" (2026-12-29).

#### 58. One place in the code owns the dataset · ✅ AGREED

- **Rule:** one class reads the dataset and publishes methods, mainly `riders_of_date` and `average_riders`. All other code calls only these methods.
  A new dataset is a new class with the same methods. First the old code is moved without a change of its logic, and every result must be exactly
  the same as today. Then the new dataset is added.
- **Not:** no other code reads the columns of `days.npz`.
- **Basis:** Xun Li: "the original code should extract all the dataset structure to one place and just publish a method, so when we change the
  dataset, we can just create a new implement", and "yes, write this design into the plan" (2026-12-29).

#### 39. One switch turns pooling on and off · ✅ AGREED

- **Rule:** `pooling: enabled: false` means one rider per trip and today's matching. With pooling and spreading (point 8) both off, the global SR
  and all area SRs are exactly today's results, in training and test. We check this before any new training.
- All other settings stay as today, for example the coverage term with the weight 0.
- Each config sets the switch, so training and test can differ (point 43).
- **Basis:** Xun Li: "We also need a switch to control the pooling on and off", and "yes" (2026-12-29).

#### 43. Three runs show the effect of pooling · ✅ AGREED

| Run | Training | Test |
|---|---|---|
| 1 | no new training: the policy that we have (old data, no pooling, 100 epochs, `morning_fm_station_k100`) | new riders, pooling off |
| 2 | the same policy | new riders, pooling on |
| 3 | new training: new riders, pooling on, 100 epochs | new riders, pooling on |

- **Shows:** run 1 to 2 only the effect of pooling (same policy, same riders). Run 2 to 3 the new training, with pooling and the new riders together.
- **Attention:** the policy of runs 1 and 2 learned with the old demand numbers. In the test it sees the new ones (point 56).
- **Fairness:** all three use only the service rate as the goal (`lambda_F: 0`, no penalty). The penalty limit of 60% was chosen for a global SR of
  about 59%. With pooling the SR is probably much higher, so the limit must be chosen again later.
- **Trainings:** one, for run 3.
- **Basis:** Xun Li: "just train 100 epoch", and Xun Li: "yes to all, start the new dataset" (2026-12-29).

#### 44. After that, we compare three fleets · ✅ AGREED

- **Rule:** 59 Navya shuttles (15 seats, 11 km/h), 59 Holon shuttles (15 seats, 24 km/h, 290 km range), or 59 more cars and no shuttle. The
  other vehicles stay the same. The car does not change (4 seats, 25 km/h, 330 km range).
  <!-- Xun Li let Claude modify (2026-12-30): new Holon values. Before: 25 km/h, and "The Holon changes only the speed." -->
- **Trainings:** the Navya fleet is run 3 of point 43. The other two need an own training each, with pooling on.
- **Attention:** 24 km/h is our choice, Holon gives only the top speed (60 km/h). 290 km and the 114 kWh battery are claims of the companies. The 15
  places are 9 seats and 6 standing places. The Holon is not in normal service yet.
- **Not checked by Xun Li:** 60 kW charging power for the Holon (Claude's assumption, Holon gives no number).
- **Basis:** Xun Li: "yes" (2026-12-29), and "shuttle speed 24 battery 290 seats 15 / car not change" (2026-12-30).

#### 45. What the results show · ✅ AGREED

- **Rule:** training and test side by side on the comparison page, in this order: (1) lowest area SR and global SR, (2) for each vehicle type:
  trips and riders per trip, (3) minutes from asking to pickup and detour minutes, only in the test, because the training has no single riders,
  (4) km without a rider.
- **Km without a rider:** until the first pickup, the repositioning and the drive to charge.
- **Example:** a car drives 0.5 km to rider A, 0.6 km to rider B and 3 km to the station: 0.5 km without a rider, 3.6 km with a rider.
- **Not:** the numbers of (2) to (4) are only shown, they are not in the goal of the training.
- **Basis:** Xun Li: "yes" (2026-12-29).

#### 46. The trajectory viewer shows trips with several pickups · ✅ AGREED

- **Rule:** all pickups and the station of a trip on the map. After the first results, not before. The test saves all pickups of each trip from the
  beginning, so it does not have to run again for the viewer.
- **Basis:** Xun Li: "yes" (2026-12-29).

#### 47. What is not in this version · ✅ AGREED

- **Rule:** no fixed shuttle lines or zones, and no last mile.
- **Basis:** Xun Li: "yes" (2026-12-29).

### F. Deleted points

Deleted on 2026-12-29 because the same rule stands somewhere else (Xun Li: "yes to all"). The numbers are not used again.

| Number | Point | Now in |
|---|---|---|
| 2 | The riders of one record are spread in time and in space | points 4 and 5 |
| 3 | The way to spread follows papers, not our own values | points 4 and 5 |
| 9 | Only riders going to the same station share a vehicle | line 11 |
| 14 | A group also closes at the end of the 20-minute step | line 4 |
| 24 | The radius of 834 m is measured to the first pickup | line 37 |
| 26 | Riders without a vehicle at the end of the step are lost | point 25, lines 42 and 53 |
| 27 | A vehicle is free again at the first step start after its trip | line 52 |
| 28 | The battery uses the km of the whole route | line 52 |
| 29 | Two shuttle types: Navya and Holon | point 44 |
| 30 | The RL policy repositions free vehicles, pooling is a fixed rule | point 31 |
| 32 | The matching in the training keeps the 3 x 3 cells | line 23 |
| 34 | The training matching knows the vehicle type and maximises riders | lines 20, 23 and 25 |
| 35 | In the training, shuttles take only the groups of 4 or more | lines 20, 22 and 26 |
| 38 | The idle floor stays, the coverage term stays off | line 28 and point 39 |
| 40 | With both switches off, we get exactly today's results | point 39 |
| 41 | The step length stays 20 minutes | lines 1 and 52 |
| 42 | A training has 100 epochs | point 43 |
| 51 | The training groups use street points and a random minute | point 33 |
| 54 | New numbers in the results: riders per trip, waiting time, km without a rider | point 45 |

### G. Ideas for later

They are not in this version. The confirmed points stay as they are.

| Idea | Why it could help | Why not now |
|---|---|---|
| The policy also sees the average groups per cell: 625 numbers for cars and 625 for shuttles | Two cells with 6 riders each look the same in the demand. Only a cell with a group of 4 or more to one station is useful for a shuttle | The policy input stays as today (point 31), so the runs of point 43 differ only in pooling. The policy can learn it from the matching result. Not tested |

Basis: idea of Xun Li, "we can keep this idea in the future, now we can just keep the current version not changed" (2026-12-29).

## 2. How the points work together

### 2.0 The formula, agreed line by line

**Order (Xun Li, 2026-12-29): first the whole training formula. When it is finished, the testing formula. We do not mix them.**
Only the lines with ✅ are agreed. Lines 4, 5, 6, 7, 14, 32 and 36 were changed and confirmed again on 2026-12-29.

| Part | Lines | State |
|---|---|---|
| Training 1: make groups | 1-17 | ✅ all |
| Training 2: match vehicles and groups, service rate | 18-30, 43 | ✅ all |
| Training 3: the vehicles in the next step | 44-49 | ✅ all |
| Test: riders, planned times, limits | 1-5, 7-13, 50 | ✅ all |
| Test: joining, groups, list of trips | 51, 14-17, 32 | ✅ all |
| Test: matching | 31, 33-42 | ✅ all |
| Test: after the trip, service rate | 52, 53 | ✅ all |

#### Training 1: make groups (lines 1-17)

| Line | Formula | Meaning | Status |
|---|---|---|---|
| 1 | `T = (t_1, ..., t_N)`, `t_1 <= t_2 <= ... <= t_N` | minutes when the riders of **one 20-minute step** ask (0-19 from the step start), in the order of asking. Same minute: the order of the list. Same list for cars and shuttles | ✅ AGREED |
| 2 | `O = (o_1, ..., o_N)` | start point of each rider, one exact point on the map in km (not a cell), same order as T. The point is the random street point of point 5 | ✅ AGREED |
| 3 | `S = (s_1, ..., s_N)` | station of each rider and its point on the map, same order as T and O. It is the station of the record (point 6), nothing is drawn at random | ✅ AGREED |
| 4 | `Tc(g) = min(min over u in g of t_u + 10, 20)` if `n < Q_k` | a group that is not full closes 10 minutes after its **first request** (not the first pickup), at the latest at the end of the step (minute 20). At minute Tc nobody can join any more. Q = 4 seats (car), 15 (shuttle). The 10 is a setting. Changed 2026-12-29, confirmed by Xun Li, before: 5 | ✅ AGREED |
| 5 | `Tc(g) = min(min over u in g of t_u + 10, 20)` if `n = Q_k` | a **full** group closes at the same time as a group that is not full: option B. So line 4 is the rule for all groups. A full group takes no more riders. Changed 2026-12-29, confirmed by Xun Li, before: 5 | ✅ AGREED |
| 6 | `A_1 = min over u in g of t_u + R / speed_k` | minute when the vehicle reaches the **first rider on its route** (not always the first who asked). The vehicle starts at the **first request** of the group and does not wait until the group closes. R = 0.834 km, the full matching radius (point 15). Speed in km per minute: car 25/60, shuttle 11/60. Only for building the groups; the test matching uses the real place of the vehicle. Changed 2026-12-29, confirmed by Xun Li, before: `Tc(g) + R / speed_k` | ✅ AGREED |
| 7 | `A_(p+1) = A_p + dist(o_(u_p), o_(u_(p+1))) / speed_k`. Only if rider u joins while the vehicle drives and is picked up next: `A_(p+1) = t_u + dist(y, o_u) / speed_k` with `y = last + (t_u - A_last) / (A_next - A_last) * (next - last)` | minute of the next pickup. p = position on the route, u_p = rider picked up at position p (not the order of asking). Straight-line distance, no stop time (points 16, 52). The vehicle turns to a new rider **at once**, not only after its next stop: y = its place in minute t_u, last = last point it passed (a pickup or a turn), next = the stop it was driving to. Before the first pickup, line 6 gives A_1, because the place of the vehicle is not known in the grouping. Changed 2026-12-29, confirmed by Xun Li, before: only the first formula | ✅ AGREED |
| 8 | `E(g) = A_n + dist(o_(u_n), s) / speed_k` | minute when the group arrives at its station: last pickup + drive from there. The arrival can be after the end of the step | ✅ AGREED |
| 9 | `L(g) = E(g) - A_1` | minutes from the first pickup to the station. Not the ride time of each rider. Used in line 15 to choose the group and the position | ✅ AGREED |
| 10 | `n <= Q_k` | limit 1: never more riders than seats, counted with the new rider. Car 4, shuttle 15. The smallest shuttle group (4 riders) is a separate rule after the grouping | ✅ AGREED |
| 11 | `s_(u_p) = s` for every `p = 1..n` | limit 2: one station per group, always the last stop. The start cells and SA1s can be different | ✅ AGREED |
| 12 | `A_p - t_(u_p) <= 10` for every `p = 1..n` | limit 3: every rider is picked up at most 10 minutes after asking, checked with the assumed times of lines 6 and 7. The 10 is a setting | ✅ AGREED |
| 13 | `E(g) - A_p - dist(o_(u_p), s) / speed_k <= 5` for every `p = 1..n` | limit 4: own ride to the station minus the direct ride from the own start point is at most 5 minutes. The wait before the pickup is not a detour. The 5 is a setting | ✅ AGREED |
| 14 | `C^k_u` = all `(g, pos)` with: `g` in `Groups^k_(u-1)`, the groups of type k made so far, `t_u < min(Tc(g), E(g))`, `pos > number of p with A_p <= t_u`, and `insert(g, pos, u)` keeps lines 10-13 | allowed places for the new rider u: in every open group whose vehicle is not yet at the station (`t_u < E(g)`, line 8), every position after the riders who are already picked up when u asks (pickup minute `A_p <= t_u`) is tried. `insert(g, pos, u)` = group g with rider u at position pos of its route (in the pictures: g ⊕_π u). The order of the old riders stays. The limits are checked for **all** riders of the new group. C^k_u can be empty. k = vehicle type, car or shuttle. Changed 2026-12-29, confirmed by Xun Li, before: every position. `E(g)` added 2026-12-29, confirmed by Xun Li ("Yes"), before: only `t_u < Tc(g)`. The code already had this rule, so no result changes | ✅ AGREED |
| 15 | `(g*, pos*)` = the `(g, pos)` in `C^k_u` with the smallest `L(insert(g, pos, u)) - L(g)` | the place that adds the fewest minutes to the trip. Not the shortest total trip. Same minutes: the group that opened first, then the earlier position | ✅ AGREED |
| 16 | `Groups^k_u = (Groups^k_(u-1) without g*) + insert(g*, pos*, u)` if `C^k_u` is not empty | the rider joins the chosen group: the old group is replaced by the larger one, all other groups stay. k = vehicle type: cars and shuttles have **separate lists of groups**, made from the same riders with their own seats and speed. E-scooters are not grouped | ✅ AGREED |
| 17 | `Groups^k_u = Groups^k_(u-1) + the new group (u)` if `C^k_u` is empty | no allowed place: the rider starts a new group. Before the first rider the list is empty. Either line 16 or line 17, so every rider is in exactly one group of each type | ✅ AGREED |

#### Training 2: match vehicles and groups, service rate (lines 18-30 and 43)

| Line | Formula | Meaning | Status |
|---|---|---|---|
| 18 | `F^k_i = w^k * sum over b of (1 - pgo_(k,b,i)) * mu^k_(b,i)` | training: share of free vehicles of type k in cell i (/ 1160) = vehicles standing there without those the policy sends to charge or swap. w^k = share of the type in the fleet (59, 744, 357 of 1160). As in the code today (`available` in `train_step`) | ✅ AGREED |
| 19 | `delta_rs = D_rs / 1160` | training: riders from start cell r to station s who ask in this 20-minute step, average over the 101 training dates, / number of vehicles. Same unit as the free vehicles of line 18. Not a percentage of the riders: the sum can be above 1. New against today: split by station s, because only riders to the same station share a vehicle (line 11) | ✅ AGREED |
| 20 | `a^k_jrs = (1 / number of groups in G^k_js) * sum over g in G^k_js of c_r(g)` | training: average riders from cell r on one trip of type k that starts in cell j and goes to station s. `G^k_js` = all finished groups of type k (lines 1-17) of this step, over the 101 training dates, with first pickup in cell j and station s. `c_r(g)` = riders of group g who start in cell r. Shuttle: only groups with 4 or more riders. E-scooter: a = 1 for r = j, else 0. No group: this trip cannot be chosen | ✅ AGREED |
| 21 | `n^k_js = sum over r of a^k_jrs` | training: average riders on one trip of type k from cell j to station s, all pickup cells together. E-scooter: 1. On 24 training dates: car 2.6, shuttle 4.8 riders per group | ✅ AGREED |
| 22 | `z_js = number of groups in G^shuttle_js / (101 * 1160)` | training: shuttle groups with 4 or more riders per date that start in cell j and go to station s, / 1160. This is the most shuttle trips that can start there (used in line 26). Only for shuttles: cars and e-scooters can take a group of 1, so for them the riders are the limit (line 25) | ✅ AGREED |
| 23 | choose `x` to maximize `sum over k, i, j in N(i), s of (2 * n^k_js - d_ij) * x^k_ijs` | training: the goal of the matching. `x^k_ijs` = the unknown: vehicles of type k from cell i that start a trip with first pickup in cell j to station s, / 1160. `N(i)` = cell i and the 8 cells around it. `d_ij` = distance of the two cell centres, side of the map = 1. 2 = `cruising_cost`, as today. Today: `2 - d_ij`, the same with n = 1. **One matching for all three types together**, not one after the other. On 2026-12-31 we tried 10 minutes in place of this rule and went back on the same day, because the training took too long (Xun Li: "keep the original raius, do not use time"). One round took 2.5 minutes instead of 20 seconds. | ✅ AGREED |
| 24 | `sum over j in N(i), s of x^k_ijs <= F^k_i` for all k, i | training: not more trips than free vehicles, for every type and every cell separately. One vehicle makes one trip per step. Vehicles can stay without riders (<=, not =). Today: one limit per cell for all types together | ✅ AGREED |
| 25 | `sum over k, i, j in N(i) of a^k_jrs * x^k_ijs <= delta_rs` for all r, s | training: every rider is served at most once. For each start cell r and station s, the trips of all three types together take at most the riders who ask. A trip takes riders in every cell of its route, not only in the first. Simplification: when one type takes riders, the average trips of the other types stay as they are | ✅ AGREED |
| 26 | `sum over i of x^shuttle_ijs <= z_js` for all j, s | training: from first pickup cell j to station s, not more shuttle trips than shuttle groups with 4 or more riders. Checked on 24 training dates: 44 shuttle trips per date with this limit, 99 without it, so 55 trips would have no real group | ✅ AGREED |
| 27 | `x^k_ijs >= 0` for all k, i, j, s | training: no trip has less than zero vehicles. x is a share and does not have to be a whole number of vehicles | ✅ AGREED |
| 28 | `matched^k_i = min(0.95, sum over j, s of x^k_ijs / F^k_i)` | training: share of the free vehicles of type k in cell i that get riders. 0 if there are no free vehicles. 0.95 = 1 - `idle_floor` (0.05), as today, so the policy can always learn. All battery bands of a type in a cell have the same share. Today: one share per cell for all types together | ✅ AGREED |
| 29 | `q^k_ijs = x^k_ijs / (sum over all j2, s2 of x^k_(i,j2,s2))` | training: share of the matched vehicles of type k in cell i that make the trip from j to s. For one type and one cell, all q together are 1. It replaces the precomputed OD table: the matching gives the station. The 0.95 of line 28 is taken from all trips equally | ✅ AGREED |
| 30 | `served = sum over k, i of F^k_i * matched^k_i * (sum over j, s of q^k_ijs * n^k_js)`, `SR = sum over the steps of served / sum over the steps, r, s of delta_rs` | training: riders served in one step / 1160, and the service rate of the whole morning (12 steps). A matched vehicle counts with all riders of its trip, today with 1. For the SR of an area use `a^k_jrs` (riders per start cell r) instead of n: see line 43 | ✅ AGREED |
| 43 | `served_e = sum over r of phi_re * (sum over k, i of F^k_i * matched^k_i * (sum over j, s of q^k_ijs * a^k_jrs))`, `SR_e = sum over the steps of served_e / sum over the steps, r, s of phi_re * delta_rs` | training: service rate of area e (the 10 deciles and the places without a decile). `phi_re` = share of the riders of cell r in this step who start in area e, all 11 together are 1. Each rider counts in the area of the own start point, also when one trip has riders of different areas. In the test the area of every rider is known, so `phi_re` is not needed | ✅ AGREED |

#### Training 3: the vehicles in the next step (lines 44-49)

| Line | Formula | Meaning | Status |
|---|---|---|---|
| 44 | `theta(g) = ceil(E(g) / 20) - 1`, `late^k_js(theta) = number of g in G^k_js with theta(g) = theta / number of g in G^k_js` | training: when a matched vehicle is free again. E(g) = minute when the vehicle of group g is at the station, counted from the step start (line 8). theta(g) = step starts the vehicle misses, 0 = free at the next step start. late = share of the groups from cell j to station s with this theta, all shares together are 1. E-scooter: every rider is one group. It replaces the average of today (`late_share`), which knows only one rider per trip | ✅ AGREED |
| 45 | `land^k_(s,step)(theta) = sum over i, j in N(i) of F^k_i * matched^k_i * q^k_ijs * late^k_js(theta) + land^k_(s,step-1)(theta + 1)`, `land^k_(s,0)(theta) = 0` | training: where the matched vehicles arrive and when they are free. `step` = 1 (06:00-06:20) to 12 (09:40-10:00). First part: trips that start in this step (F, matched, q and late are of this step). Second part: the same formula one step earlier; one step has passed, so one step start less to miss, therefore theta + 1. Before the first step no vehicle is on a trip. `land(0)` = vehicles of type k / 1160 free at station s at the next step start. `land(theta)` for theta = 1, 2, ... = still on a trip to s, they cannot be matched or repositioned. Against today: the station comes from the matching (q), not from the precomputed OD table, and the missed step starts from the real groups (late). All battery bands together, line 48 splits them. Two stations can lie in one cell (58 stations, 57 cells): line 49 adds them | ✅ AGREED |
| 46 | `km^k_js = (1 / number of groups in G^k_js) * sum over g in G^k_js of (E(g) - min over u in g of t_u) * speed_k` | training: average km of one trip of type k from first pickup cell j to station s. The vehicle starts at the first request (line 6) and drives without a stop until the station (line 8), so minutes * speed = length of the whole route: drive to the first rider (0.834 km, line 6) + all pickups + ride to the station. Checked on 12 training dates: exactly the length of the route. Average: car 4.6 km, shuttle 4.2, e-scooter 3.3. Today: one rider per trip, straight line to the station (2.4 km for every type), without the drive to the rider. Simplification: all trips from j to s use the same average km; the real drive to the first rider can be shorter than 0.834 km | ✅ AGREED |
| 47 | `drop^k_js(b, b2) = length of the part that [low_b - km^k_js, high_b - km^k_js] and [low_b2, high_b2] have in common / (high_b - low_b)`, `stranded^k_js(b) = length of the part of [low_b - km^k_js, high_b - km^k_js] below 0 / (high_b - low_b)` | training: battery band after a trip. b = band before, b2 = band after the trip (in the picture: b'), low and high = ends of the band in km, every band is 3 km wide. The vehicles of a band are spread evenly over its km. All drop shares and the stranded share of one band together are 1. Example: shuttle, 4.2 km, band 3 (9-12 km): 40% in band 1, 60% in band 2; band 1 (3-6 km): 40% stranded, 60% in band 0. The same rule as today (`bands_after_drive`), only the km are new (line 46). Vehicles of all bands are matched (line 28), so the policy must send low batteries to charge in time, as today | ✅ AGREED |
| 48 | `land^k_(s,b2,step)(theta) = sum over b, i, j in N(i) of F^k_(b,i) * matched^k_i * q^k_ijs * late^k_js(theta) * drop^k_js(b, b2) + land^k_(s,b2,step-1)(theta + 1)`, `empty^k_(s,step) = sum over b, i, j in N(i) of F^k_(b,i) * matched^k_i * q^k_ijs * stranded^k_js(b) + empty^k_(s,step-1)`, both 0 before the first step | training: line 45 for each battery band. b = band before, b2 = band after the trip (in the picture: b'). `F^k_(b,i) = w^k * (1 - pgo_(k,b,i)) * mu^k_(b,i)` = one band of line 18. land = vehicles / 1160 on a trip to s with band b2, theta = 0: free at s at the next step start. empty = vehicles / 1160 stranded at station s since 06:00, not used any more, as today. No battery runs out: the sum over all bands is exactly line 45. The code calculates line 48, not line 45. Checked on 12 training dates: matched vehicles = land + empty in every step, no vehicle is lost. The riders of a stranded trip still count as served in the training (line 30), as today; the penalty for stranded vehicles stays | ✅ AGREED |
| 49 | `mu^k_(b2,i2,step+1) = (1 / w^k) * sum over the stations s in cell i2 of land^k_(s,b2,step)(0) + idle^k_(b2,i2) + reposition^k_(b2,i2) + charged^k_(b2,i2)`, `idle^k_(b2,i2) = sum over i of (1 - matched^k_i) * pidle_(k,b2,i) * mu^k_(b2,i) * noise_(i,i2)`, `reposition^k_(b2,i2) = sum over b, i of (1 - matched^k_i) * prep_(k,b,i) * mu^k_(b,i) * droprep^k_(b,i)(b, b2) * noiserep_(k,b,i,i2)` | training: where all free vehicles stand at the next step start. i2, b2 = cell and band at the next step start (in the picture: i', b'). Four parts: arrived from a trip (new, line 48, divided by w^k because mu is a share of the type and land is / 1160), idle vehicles that stay, repositioned vehicles, vehicles back from charge or swap. The last three are as today in `train_step`, only `matched^k_i` is now one share for each type. pidle + prep + pgo = 1. noise = movement noise, droprep = rule of line 47 with the km of the reposition, both as today. One cell has two stations: their vehicles are added. For each type: free (mu) + still on a trip + charging or swapping + stranded = 1. The policy and the matching see only mu. Checked: lines 18-30 and 44-49 together over the 12 steps on 12 training dates (all idle vehicles stay, no charging, no noise): the sum is 1 in every step | ✅ AGREED |

**The training formula is complete (2026-12-29): lines 1-30 and 43-49 are agreed by Xun Li.** The reward stays as today, with the service rates of lines 30 and 43. Repositioning, going to charge and idle vehicles stay as today.

#### Each number of the training: a share of what?

No new rule, only the units of the lines 18-49 in one place (Xun Li, 2026-12-29: write clearly what a percentage is a share of).

| Share of what | Symbols |
|---|---|
| all 1160 vehicles (cars, shuttles, e-scooters together) | `w^k`, `F^k_i`, `x^k_ijs`, `land`, `empty`; riders / 1160: `delta_rs`, `served`, `served_e`; groups / 1160: `z_js` |
| the vehicles of one type (744 cars, 59 shuttles or 357 e-scooters) | `mu^k`, `idle^k`, `reposition^k`, `charged^k` |
| the vehicles of type k with band b in cell i | `pgo`, `pidle`, `prep` (together 1) |
| the free vehicles of type k in cell i that are not sent to charge | `matched^k_i` |
| the matched vehicles of type k in cell i | `q^k_ijs` (all j, s together 1) |
| the trips of type k from cell j to station s | `late^k_js(theta)` (all theta together 1) |
| the vehicles of band b on the trip from j to s | `drop^k_js(b, b2)`, `stranded^k_js(b)` (together 1) |
| the riders who start in cell r in this step | `phi_re` (all 11 areas together 1) |
| the riders who ask from 06:00 to 10:00 (of area e) | `SR` (`SR_e`) |
| not a share | `a^k_jrs`, `n^k_js` riders per trip; `km^k_js` km; `d_ij` side of the map = 1; `theta` a number |

Example: 4 cars arrive at a station. That is 4 / 1160 = 0.345% of all vehicles (`land`) and 4 / 744 = 0.538% of the cars (part of `mu`).

#### Test (lines 31-42)

| Line | Formula | Meaning | Status |
|---|---|---|---|
| 31 | `V_m = V_0 without the vehicles that got a trip in minutes 0 ... m-1` | test: free vehicles in minute m (0-19) of the step, the same clock as the riders in line 1. `V_0` = free at the step start: not on a trip, not charging, not stranded, not sent to charge or swap now. At most one trip per vehicle and step, free again only at a step start, as today. The matching runs once in every minute. Changed 2026-12-29, confirmed by Xun Li, before: minutes 1-20 and `V_1` | ✅ AGREED |
| 32 | `W_m = {u : t_u <= m, u has no vehicle yet}`, `H^shuttle_m = {h : h in Groups^shuttle(W_m), 1 <= n_h <= 15}`, `H^car_m = {h : h part of g, g in Groups^car(W_m), 1 <= n_h <= 4}`, `H^scooter_m = {(u) : u in W_m}` | test: the list of all possible trips in minute m. `W_m` = waiting riders. `Groups^k(W_m)` = groups of type k that lines 14-17 make from the riders of `W_m`, made new every minute. h = one possible trip, `n_h` = its riders. Shuttle: whole groups. Car: whole groups and every part of them, same pickup order. The upper limits are the seats of line 10. The list has no minimum for a shuttle, that is line 36. Cars are not limited to single riders: two riders of the same minute would then get two cars. Changed 2026-12-29, confirmed by Xun Li, before: only closed groups (`Tc(g) <= m`), shuttle groups with 4 or more riders | ✅ AGREED |
| 33 | `B_1 = m + dist(y_v, o_(u_1)) / speed_k` | test: real minute when vehicle v reaches the first rider u_1 of trip h = (u_1 ... u_n). m = minute when the vehicle gets the trip and starts to drive, y_v = its real place. Not the fixed 834 m of line 6, that is only for the grouping. It is never later than `A_1` of line 50, because the vehicle is at most 834 m away (line 37) | ✅ AGREED |
| 34 | `B_(p+1) = B_p + dist(o_(u_p), o_(u_(p+1))) / speed_k` | test: real minute of the next pickup, p = 1 ... n-1. Same rule as line 7 (straight line, no stop time), but it starts from the real `B_1`. If a rider was taken out of the group, the vehicle drives directly to the next one | ✅ AGREED |
| 35 | `tau_vh = B_n + dist(o_(u_n), s) / speed_k - m` | test: minutes that vehicle v needs for trip h, from its start in minute m until the station s. It contains the drive to the first rider (L of line 9 does not). Used to choose between plans with the same number of riders (line 39) and to know when the vehicle is free again (line 31) | ✅ AGREED |
| 36 | `k_v = k_h` and `n_h >= least_k` with k = `k_v`; `least` = 4 (shuttle), 1 (car), 1 (e-scooter) | test, condition 1 of 3 for an allowed pair (v, h): vehicle and trip have the same type, and a shuttle takes only a trip with **4 or more** riders (exactly 4 is allowed). `k_h` = the list of line 32 that the trip comes from. `P_m` = all pairs (v, h) for which lines 36, 37 and 38 hold in minute m. It does not reserve riders for one type: a rider can be in trips of several types. Checked on 3 test dates: 4 or more 76.1% served, more than 4 76.0%. Changed 2026-12-29, confirmed by Xun Li, before: only `k_v = k_h` | ✅ AGREED |
| 37 | `dist(y_v, o_(u_1)) <= R`, R = 834 m | test, condition 2 of 3 for an allowed pair (v, h): straight line from the real place of the vehicle to the first rider of the trip, same radius for all types, as in the test today. The later pickups have no radius. On 2026-12-31 we tried 10 minutes in place of this rule and went back on the same day, because the training took too long (Xun Li: "keep the original raius, do not use time"). In the code: the method `within_reach`. | ✅ AGREED |
| 38 | `B_p - t_(u_p) <= 10` for all p = 1 ... n | test, condition 3 of 3 for an allowed pair (v, h): every rider of the trip is picked up at most 10 minutes after asking, with the real vehicle and the real start minute. If it fails, a shorter trip of line 32 can still be allowed. It is a safety check: car and shuttle groups always keep it, because they were planned with the same start minute and 834 m (line 50). An e-scooter can break it only for a rider at 834 m who has already waited more than 4.4 minutes. On 3 test dates it removed no pair of any type. With pooling on, this replaces the rule of today (matched only in the first 5 minutes after asking, `waiting_rounds: 5`). With pooling off, the rule of today stays | ✅ AGREED |
| 39 | `max over x of sum over (v,h) in P_m of (n_h - 0.0001 * tau_vh) * x_vh` | test: the plan with the most riders, and for the same number of riders the one with the least total trip time. One matching for all three types together, once per minute. `x_vh` = 1: vehicle v takes trip h, `n_h` = riders of trip h. Checked on 3 test dates: served 64.6% with 0, 66.7% with 0.0001, 65.2% with 0.05 | ✅ AGREED |
| 40 | `sum over h with (v,h) in P_m of x_vh <= 1` for every v in `V_m` | test: every free vehicle takes at most one trip in this minute, or none. Together with line 31: at most one trip per vehicle and step | ✅ AGREED |
| 41 | `sum over (v,h) in P_m with u in h of x_vh <= 1` for every rider u | test: every rider gets at most one vehicle, or none, over all three types together. A rider can be in a shuttle group, a car group and an e-scooter trip at the same time, but only one of them is chosen | ✅ AGREED |
| 42 | `x_vh in {0, 1}` for every (v,h) in `P_m` | test: a trip is taken or not taken, no shares. After minute m: a matched vehicle is not free until a later step starts, matched riders leave their groups of all types, riders without a vehicle are tried again in minute m+1 (hardly any effect: served 66.7% with and without it on 3 test dates), riders without a vehicle after minute 19, the last minute, are lost | ✅ AGREED |
| 50 | `A_1 = m + R / speed_k` | test: planned minute of the first pickup, only for making the groups of line 32. Replaces line 6 in the test; line 6 itself does not change, it stays the rule of the training. m = the current minute. Why: some riders have already waited when the group is made, and a vehicle cannot start in the past. Same value as line 6 if the first request is in minute m. Example: rider 1 asks at 08:03, but the only free car is more than 834 m away. At 08:05 rider 2 asks near this car. The car starts at 08:05, takes rider 2 first (planned 08:07) and then rider 1. Check on 3 test dates (Claude's calculation, not the simulator): a rider of the plan had already waited in 2% of all trips (car 2%, shuttle 45%, e-scooter 0%); in all other trips lines 50 and 6 are the same. 76.1% of the riders who ask are served with line 50, 75.9% with line 6 | ✅ AGREED |
| 51 | `J_u = {(v, pos) : s_v = s_u, m < min(Tc(g_v), E(g_v)), pos > number of p with B_p <= m, insert(g_v, pos, u) keeps lines 10-13}`, `(v*, pos*) = the (v, pos) in J_u with the smallest E(insert(g_v, pos, u)) - E(g_v)`, `g_(v*) = insert(g_(v*), pos*, u)` | test: a waiting rider u joins a vehicle that is already driving. Done in every minute before the groups of line 32 are made, one rider after the other in the order of asking. `J_u` = all allowed pairs (v, pos). v = car or shuttle that got a trip in an earlier minute of this step, g_v = all its riders in pickup order (already in the vehicle or picked up later on this trip), s_v = its station, s_u = station of rider u. pos = place of rider u in this pickup order (1 = first). `number of p with B_p <= m` = riders already in the vehicle in minute m (p = a position in the pickup order, B_p = real minute of this pickup). Tc(g_v) = the group closes (lines 4, 5), E(g_v) = arrival at the station before rider u joins. The limits of lines 10-13 are checked for all riders with the real times B (lines 33, 34), not with the planned times A. The vehicle turns at once (line 7). Same minutes: the smallest vehicle number, then the earlier position. No allowed place: the rider stays in `W_m`. Check on 3 test dates (Claude's calculation, not the simulator): 47% of the served riders join this way | ✅ AGREED |
| 52 | `E_v = B_n + dist(o_(u_n), s) / speed_k`, `y_v = s`, `free_v = step + ceil(E_v / 20)`, `km_v = (E_v - start_v) * speed_k`, `battery_v = battery_v - km_v` if `km_v <= battery_v`, else the vehicle and all its riders are stranded | test: the vehicle after its trip, with all riders who joined on the way. E_v = minutes from the start of this step until the arrival. free_v = number of the step when it is free again. start_v = minute when it got the trip. The km are the whole route, because the vehicle drives without a stop. Stranded: as today with one rider; the vehicle is not used any more on this day. Check on 3 test dates (Claude's calculation, not the simulator): minutes * speed = length of the route for every trip, and free_v is the same step as with the rule in the code of today | ✅ AGREED |
| 53 | `served_u = 1 if rider u got a vehicle (line 41 or 51) and is not stranded, else 0`, `SR = sum over u in U of served_u / number of riders in U`, `SR_e = sum over u in U_e of served_u / number of riders in U_e` | test: service rate. U = all riders who ask from 06:00 to 10:00, all test dates together. U_e = those who start in area e (10 deciles and the places without a decile). Every rider counts once and in the own area, also when a trip has riders of different areas. As today, only a trip can now have more than one rider | ✅ AGREED |
| 54 | `rest_v = 20 * ceil(E_v / 20) - E_v`, `y_v = s + m_v` if `pgo_v <= draw_v < pgo_v + prep_v`, else `y_v = s`, with `length(m_v) <= rest_v * speed_k / 60` | test, point 59, only with the switch `reposition_after_trip`; it replaces `y_v = s` of line 52. rest_v = minutes from the end of the trip until vehicle v is free again, in full minutes. pgo_v, prep_v, m_v = answer of the policy at station s with the battery after the trip: share go charge, share reposition, move in km. draw_v = random number between 0 and 1. speed_k = km/h of an empty vehicle. A longer move is made shorter, the direction stays. Then the movement noise is added, as for every reposition. battery_v is lowered by the km of the drive. Example: E_v = 8, rest_v = 12 minutes, car 25 km/h: at most 5 km | ✅ rule, ⬜ details |

Lines 51-53 were written on 2026-12-29. Now all testing lines are written: 1-5 and 7-17 (same rules as in the training), 50 instead of 6, and 31-42, 51-53. Xun Li, 2026-12-29: list them by category, not one by one.
Confirmed by Xun Li for the test, 2026-12-29: 1, 2, 3 (riders), 50, 7, 8, 9 (planned times), 4, 5, 10, 11, 12, 13 (limits), 51 (joining), 14-17 (groups), 32 (list of trips), 31 and 33-42 (matching), 52 (after the trip), 53 (service rate). **The testing formula is complete (2026-12-29).** The letter m stays: the minute in which the test is now, counted from the step start (0-19).

**Explanations.** The new words in lines 31, 33, 38 and 42 (minutes 0-19, no closing minute) were confirmed by Xun Li on 2026-12-29.

### 2.1 The test, minute by minute

Every minute, for the riders who have no vehicle yet:

1. **Join a driving vehicle.** Try every position after the riders already picked up, in every open group to the same station (lines 14, 15). Check
   the seats, the 10 minutes wait and the 5 minutes detour for all riders (lines 10-13). Take the position that adds the least time.
2. **Make groups** of the riders who still wait, once for cars and once for shuttles (lines 14-17, 32).
3. **Give free vehicles** to these groups, all together: first the most riders, then the least vehicle time (lines 33-42). A shuttle needs 4 riders.
4. **Start at once.** Riders can join until 10 minutes after the first request, or until the step ends (lines 4, 5).
5. **No vehicle found:** the rider tries again in the next minute, as long as a pickup within 10 minutes is possible (point 25).

At the step end, the policy decides for the vehicles without a trip (point 31). A vehicle is free at the first step start after its trip (line 52).

| Time | What happens |
|---|---|
| 08:00 | A asks. A free car near A takes A and starts |
| 08:01 | B asks nearby, same station. B joins this car |
| 08:02 | C asks. In this car the detour would be 7 minutes, so C gets another free car or an e-scooter |
| 08:03 | D asks, but no free vehicle is within 834 m. D tries again every minute |
| 08:10 | Nobody can join the car of A any more |

### 2.2 Which vehicle for which group (points 18-23)

The matching of the test is lines 31-42 in Section 2.0. Only these lines count.

Example: 1 shuttle and 2 cars are free, and shuttle groups of 7, 6 and 3 riders are waiting. As car groups, they are 4+3, 4+2 and 3.

| Plan | Riders served |
|---|---|
| Shuttle takes the 7, two cars take the 6 | 13 |
| Shuttle takes the 6, two cars take the 7 | 13 |
| **Shuttle takes the 7, one car takes 4 of the 6, one car takes the 3** | **14** |

### 2.3 The training (points 33 and 36)

The matching of the training is lines 18-30 in Section 2.0. Only these lines count.

| Part | With pooling |
|---|---|
| SR | riders served = trips x n, instead of trips |
| Area SR | the riders of a trip count in the cell, and so in the area, where each rider starts |
| Trip time | drive to the first pickup, all pickups and the ride to the station. No stop time |
| Battery | the km of the planned route |

### 2.4 Settings and code (points 8, 39)

```yaml
fleet:
  types:
    shuttle: {seats: 15, min_group: 4}
    car:     {seats: 4}
    scooter: {seats: 1}
  pooling:
    enabled: true          # point 39; false: one rider per trip, as today
    open_min: 10           # point 11
    max_pickup_min: 10     # point 12
    max_detour_min: 5      # point 13
    # first distance = the matching radius (point 15), no own setting
```

| Place in `adapters/mel_simulator.py` | Change |
|---|---|
| `adapters/mel_riders.py` (new) | the one place that reads the dataset: a class for the old and one for the new data (point 58) |
| `adapters/mel_dataset_spread.py` (new) | the new data, one row per rider (point 57). `mel_dataset.py` is not changed |
| `MelRequestSimulator` | an own minute and point for each rider; `save` also writes them, and all pickups of each trip (point 46) |
| `MelFleetModel.__init__` | demand, start places and riders per area from the spread riders (points 37, 56); the table of the groups (point 33) |
| `MelMatchingProcess.matching` | groups, insertion and the choice of Section 2.2 |
| `MelVehicleSimulator.update_available_vehicles` | trip time and km of the route, riders per trip |
| test summary | count riders served, not trips |
| `MelOptimalTransport` | the matching of Section 2.3, with types |
| `MelFleetModel.train_step` | riders per trip in SR, area SR and trip time |

Checks before any training:
- Both switches off: exactly today's SR in training and test.
- No rider is in two trips, no vehicle has two trips in a step, no trip has more riders than seats.
- Every rider keeps the limits of points 12 and 13.
- The example of Section 2.2 gives 14 riders.

### 2.5 Estimates so far

They are not simulator runs. They use straight lines and ignore the number and the position of the vehicles and the boarding time.

Effect of spreading the riders (old rules: group open 5 minutes, the vehicle starts when it closes), riders per group, 10 test dates:

| Riders placed | Car (4 seats, 25 km/h) | Shuttle (15 seats, 11 km/h) |
|---|---|---|
| Today: copies at one point and minute | 3.4 | 5.3 |
| Points 4 and 5 | 2.8 | 2.6 |

Newest rules (lines 1-42), 3 test dates, vehicle places from an old run without pooling: 76.1% of the riders served, 2.9 riders per car trip, 9.3 per
shuttle trip, average wait 3.3 minutes.

The shuttle column counts all shuttle groups. With the old rules, about 560 of them per morning have 4 or more riders: 5.5 on average, together 47% of the riders.

### 2.6 Papers

| Part | Paper |
|---|---|
| Poisson number of requests | Engelhardt et al. 2020, arXiv 2007.14877 |
| Minute and street point of a trip | Both et al. (AToM demand), arXiv 2111.10061 |
| Single requests from counts per zone and period | Gurumurthy and Kockelman 2018, Computers, Environment and Urban Systems 71 |
| An own point for each trip in a zone | Lovelace et al. 2022, Findings, doi 10.32866/001c.33873 |
| Collect riders for some minutes, then leave | Fan et al. 2025, arXiv 2411.00787 |
| Insert a rider into a route | Ng et al. 2025, arXiv 2509.01883; FleetPy, arXiv 2207.14246 |
| Vehicles to trips: most riders, then least time | Alonso-Mora et al. 2017, as described in the FleetPy paper |
| Probability of sharing, for the training | Paparella et al. 2024, arXiv 2311.06035 |

Differences from the papers:
- Fan chooses the vehicle first and collects riders before it leaves. We choose groups and vehicles together, and the vehicle leaves at once (point 19).
- Fan has no detour limit and tested 4 seats only.
- Ng and FleetPy also add riders while the vehicle drives, as we do (point 17).

## 3. Final check: did we miss something?

Done on 2026-12-29:

| Check | Result |
|---|---|
| One rider, from asking to arriving | complete: number, minute, point, joining, group, vehicle, pickup, station, served or lost |
| One vehicle, from 06:00 to 10:00 | the start place was missing, added as point 56 (agreed) |
| The training, from the demand to the learning | the demand that the policy sees was missing, added in point 56 (agreed) |
| Code places of Section 2.4 | three places added to the table |
| Old text | line 30 said that the area formula is "still to be agreed". Now it says "see line 43" (Xun Li: "yes, change line 30") |
