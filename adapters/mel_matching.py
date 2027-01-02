# Xun Li let Claude modify (2026-12-29): new file, the matching (moved from mel_simulator.py, the logic is not changed).
# Xun Li let Claude modify (2026-12-29): the formulas are written next to the code that calculates them.
# Xun Li let Claude modify (2026-12-29): the matching with groups in the test and in the training (pooling).
"""The matching of vehicles and riders for the fleet. It knows nothing about the simulator.

Test: MelMatchingProcess, once per minute: single vehicles and riders -> the trips of this minute.
Training: MelOptimalTransport, once per 20-minute step: shares of vehicles and riders per cell -> the matched shares.

Both match one rider per vehicle. All places are x, y as shares of the square's side.

Pooling (if the simulator gives the types): a vehicle gets a group of riders, made by mel_pooling.py. In the test riders
also join vehicles that are already driving; the training uses the average groups. The numbers in brackets, such as
(39), are the formula lines of docs/pooling_design.md, section 2.0; mel_pooling.py explains the symbols. Places are in km
there.
"""
from itertools import combinations

import highspy   # Xun Li let Claude modify (2027-01-01): the same solver HiGHS, it can keep its last solution
import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, vstack

import safe_mf.models.matching_simulators as sim
from safe_mf.models.matching_models import OptimalTransport
from safe_mf.utils.utils import cells_to_index, get_neighboring_cells
from adapters.mel_pooling import TINY, Stop, best_place, drive, make_groups, riders_in_order, riders_of


class MelMatchingProcess(sim.GlobalMatchingProcess):
    """GlobalMatchingProcess with the paper's matching unchanged (one request per vehicle, 834 m); it only records, for
    each matched vehicle, its pickup distance and its rider's own trip (for the busy time, drop-off and battery).

    The paper's matching of one minute (super().matching), for each waiting rider u and free vehicle v:
        choose y to minimize  sum over u, v of c_uv * y_uv
        with  y_uv = 0 or 1
              sum over v of y_uv <= 1 for every u,  sum over u of y_uv <= 1 for every v
              sum over u, v of y_uv = min(number of riders, number of vehicles)
              c_uv = dist(o_u, place of v) if this is <= the matching radius (834 m), else 10
    y_uv = 1: vehicle v gets rider u. A chosen pair with c_uv = 10 is too far and is not matched."""

    # Xun Li let Claude modify (2026-12-29): + the minute when the vehicle starts and its number of riders
    trips = []   # the last call: (vehicle id, pickup km, trip km, drop-off x, y, start, riders) per trip that is known
    # Xun Li let Claude modify (2026-12-29): given by the simulator
    dest = None      # each request's destination (x, y), by its id
    side_km = None   # side of the square
    types = None     # the pooling Rules of each vehicle type; None: pooling is off
    # Xun Li let Claude modify (2026-12-29): pooling: vehicle id -> the stops of its trip in this step, first its start
    routes = {}

    # Xun Li let Claude modify (2026-12-29): new method, a new step begins: no vehicle has a trip yet.
    def _simulate_matching(self, requests_simulator, vehicles_simulator):
        self.minute, self.kind = -1, vehicles_simulator.kind
        MelMatchingProcess.routes = {}
        if self.types:   # the grouping assumes the matching radius R as the distance to the first rider (6), (50)
            self.rules = [rules._replace(first_km=self.matching_radius * self.side_km) for rules in self.types]
        return super()._simulate_matching(requests_simulator, vehicles_simulator)

    def matching(self, requests, vehicles):
        self.minute += 1   # Xun Li let Claude modify (2026-12-29)
        if self.types:     # Xun Li let Claude modify (2026-12-29): pooling
            return self.matching_with_groups(requests, vehicles)
        req_ids, veh_ids, pickup = super().matching(requests, vehicles)
        origin = {int(r[0]): r[-2:] for r in requests}
        MelMatchingProcess.trips = []
        for rid, vid, p in zip(req_ids, veh_ids, pickup):
            dest = self.dest[int(rid)]
            # trip km of u = dist(o_u, station of u) * side_km,  pickup km = c_uv * side_km
            trip_km = np.hypot(*(dest - origin[int(rid)])) * self.side_km
            # Xun Li let Claude modify (2026-12-29): + the start minute and 1 rider
            MelMatchingProcess.trips.append((int(vid), p[0] * self.side_km, trip_km, dest[0], dest[1], self.minute, 1))
        return req_ids, veh_ids, pickup

    # Xun Li let Claude modify (2026-12-29): the five methods below are new: one minute of the test with pooling.
    def matching_with_groups(self, requests, vehicles):
        """Minute m: first the waiting riders join vehicles that are already driving, then all other waiting riders and
        all free vehicles are matched together. requests: the riders who asked and have no vehicle yet; vehicles: V_m.

        (31) V_m = V_0 without the vehicles that got a trip in minutes 0 ... m - 1    (V_0: free at the step start)
        (32) W_m = {u : t_u <= m, u has no vehicle yet}"""
        m, ids = self.minute, requests[:, 0].astype(int)
        riders = riders_in_order(ids, requests[:, 1], requests[:, -2:], self.dest[ids], self.side_km)
        joined, waiting = [], []
        for rider in riders:
            (joined if self.join(rider, m) else waiting).append(rider)
        place = {int(v): (x, y) for v, x, y in zip(vehicles[:, 0], *vehicles[:, -2:].T)}
        matched, started, pickup = [], [], []
        for v, trip in self.best_plan(self.allowed_pairs(waiting, vehicles, m)):
            x, y = place[v][0] * self.side_km, place[v][1] * self.side_km
            # (33) B_1 = m + dist(y_v, o_(u_1)) / speed_k,  (34) B_(p+1) = B_p + dist(o_(u_p), o_(u_(p+1))) / speed_k
            self.routes[v] = [Stop(x, y, m)] + drive(x, y, m, trip, self.rules[self.kind[v]])
            matched += trip
            started.append(v)
            first = np.array([trip[0].x, trip[0].y]) / self.side_km
            pickup.append((np.hypot(*(first - place[v])), *first, *place[v]))
        MelMatchingProcess.trips = self.trips_of_step() if m == self.num_rounds - 1 else []
        return (np.array([rider.id for rider in joined + matched], int), np.array(started, int),
                np.array(pickup, float).reshape(-1, 5))

    def join(self, rider, m):
        """Rider u joins a vehicle that got its trip in an earlier minute and drives to the same station. False if there
        is no allowed place.

        (51) J_u = all (v, pos) with s_v = s_u, m < min(Tc(g_v), E(g_v)), pos > number of p with B_p <= m, and
                   insert(g_v, pos, u) keeps (10)-(13) with the real minutes B
             (v*, pos*) = the (v, pos) in J_u with the smallest E(insert(g_v, pos, u)) - E(g_v)
             g_(v*) = insert(g_(v*), pos*, u)"""
        best = None
        for v in sorted(self.routes):   # equally good: the smallest vehicle number
            stops = self.routes[v]
            if (stops[-1].x, stops[-1].y) == rider.station:
                found = best_place(stops, rider, m, self.rules[self.kind[v]])
                if found and (best is None or found[0] < best[0] - TINY):
                    best = found[0], v, found[1]
        if best:
            self.routes[best[1]] = best[2]
        return best is not None

    def allowed_pairs(self, waiting, vehicles, m):
        """P_m: all allowed pairs of a free vehicle v and a trip h = (u_1, ..., u_n), as (v, h, tau_vh).

        (32) trips of type k: the groups of Groups^k(W_m) (14)-(17), (50). A type without a smallest group (car,
             e-scooter) can also take every part of a group, in the same pickup order
        (36) v and h have the same type, and n_h >= least_k (shuttle 4, car 1, e-scooter 1)
        (37), (38) v is near enough to the first rider: within_reach
        (35) tau_vh = B_n + dist(o_(u_n), s) / speed_k - m"""
        pairs = []
        for k, rules in enumerate(self.rules):
            free = vehicles[self.kind[vehicles[:, 0].astype(int)] == k]
            for group in make_groups(waiting, rules, start=m):
                group = riders_of(group)
                whole = rules.least_riders > 1
                for n in range(len(group) if whole else 1, len(group) + 1):
                    if n < rules.least_riders:                                                              # (36)
                        continue
                    for trip in combinations(group, n):
                        # the route from the first rider on, counted from the first pickup: B_p - B_1 and the arrival
                        route = drive(trip[0].x, trip[0].y, 0.0, trip, rules)
                        km = np.hypot(*(free[:, -2:] * self.side_km - (trip[0].x, trip[0].y)).T)
                        first_pickup = m + km / rules.speed                                                 # (33) B_1
                        # Xun Li let Claude modify (2026-12-31): own method for the pickup limit
                        allowed = self.within_reach(km, m, trip, route, rules)                              # (37), (38)
                        pairs += [(int(v), trip, minutes) for v, minutes in
                                  zip(free[allowed, 0], first_pickup[allowed] - m + route[-1].minute)]      # (35)
        return pairs

    # Xun Li let Claude modify (2026-12-31): new method, the only place that decides how far away a vehicle may be.
    def within_reach(self, km, m, trip, route, rules):
        """Which vehicles are near enough for this trip? True or False per vehicle. km: distance of each vehicle to the
        first rider, m: current minute, route: the stops of the trip, counted from the first pickup.

        (37) dist(y_v, o_(u_1)) <= R = 834 m
        (38) B_p - t_(u_p) <= 10 for all p = 1 ... n, with (33) B_1 = m + dist(y_v, o_(u_1)) / speed_k"""
        latest = min(u.asked + rules.longest_wait - stop.minute for u, stop in zip(trip, route))   # for B_1
        return (km <= rules.first_km) & (m + km / rules.speed <= latest + TINY)

    def best_plan(self, pairs):
        """The chosen pairs (v, h): the most riders and, for the same number of riders, the least minutes.

        (39) choose x to maximize  sum over (v, h) in P_m of (n_h - 0.0001 * tau_vh) * x_vh
        (40) sum over h of x_vh <= 1                    for every vehicle v
        (41) sum over (v, h) with u in h of x_vh <= 1   for every rider u, over all types together
        (42) x_vh = 0 or 1"""
        if not pairs:
            return []
        limit = {}   # (40), (41): one row per vehicle and per rider
        entries = [(limit.setdefault(key, len(limit)), column) for column, (v, trip, _) in enumerate(pairs)
                   for key in [('vehicle', v)] + [('rider', u.id) for u in trip]]
        used = coo_matrix((np.ones(len(entries)), np.array(entries).T), shape=(len(limit), len(pairs))).tocsr()
        goal = np.array([len(trip) - 0.0001 * minutes for _, trip, minutes in pairs])
        res = milp(-goal, integrality=np.ones(len(pairs)), bounds=Bounds(0, 1),
                   constraints=LinearConstraint(used, -np.inf, 1), options={'mip_rel_gap': 0})
        if res.status != 0:
            raise RuntimeError(f'the matching with groups failed: {res.message}')
        return [(pairs[c][0], list(pairs[c][1])) for c in np.flatnonzero(res.x > 0.5)]

    def trips_of_step(self):
        """After the last minute nobody can join any more: all trips of the step with their whole route.

        (52) km_v = (E_v - start_v) * speed_k, here in two parts: until the first pickup and from there to the station"""
        trips = []
        for v, stops in self.routes.items():
            riders, speed = riders_of(stops), self.rules[self.kind[v]].speed
            start, arrival = stops[0].minute, stops[-1].minute
            first_pickup = next(stop.minute for stop in stops if stop.rider)
            trips.append((v, (first_pickup - start) * speed, (arrival - first_pickup) * speed, *self.dest[riders[0].id],
                          start, len(riders)))
        return trips


# Xun Li let Claude modify (2026-12-21): fleet_pairs, the trip check in the evaluation matching, removed.


# Xun Li let Claude modify (2026-12-18): the training matching solved by SciPy HiGHS instead of networkx.
class MelOptimalTransport(OptimalTransport):
    """The paper's OptimalTransport with the same problem solved by SciPy's HiGHS linear program instead of networkx's
    min_cost_flow, for the fleet training. The paper's flow graph is the linear program
        (a) choose x to minimize  sum over i, j in N(i) of (d_ij - c) * x_ij
        (b) sum over j in N(i) of x_ij <= mu_i     for every cell i: not more than the available vehicles
        (c) sum over i of x_ij <= rho_j            for every cell j: not more than the riders
        (d) x_ij >= 0
        (e) matched_i = sum over j of x_ij / mu_i  share of the available vehicles of cell i that get a rider
    x_ij = vehicles from cell i that pick up a rider in cell j, mu_i = available vehicles in cell i, rho_j = riders who
    ask in cell j (all three / number of vehicles of the fleet), N(i) = cell i and the cells within
    num_matching_cell_neighbors around it (1: the 8 cells next to it), d_ij = distance of the two cell centres, c =
    cruising_cost (2). HiGHS is compiled code and the constraint matrix is built once, so a call only passes the new mu
    and rho. It is solved in vehicles (times scale, set by main()), since HiGHS tolerances are absolute (about 1e-7),
    and the shares are clipped to [0, 1]. Where two cells are equally far, an equally optimal solution may split the
    matching differently from networkx."""

    scale = 1.0
    types = None   # Xun Li let Claude modify (2026-12-29): the pooling Rules of each vehicle type; None: pooling is off

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        G, n = self.num_intervals, self.num_cells
        rows, cols, cost = [], [], []
        for i in range(G):
            for j in range(G):
                for k, l in get_neighboring_cells((i, j), self.matching_radius, G):
                    rows.append(cells_to_index((i, j), G))
                    cols.append(cells_to_index((k, l), G))
                    d = np.sqrt((self.centers_x[i] - self.centers_x[k]) ** 2 + (self.centers_y[j] - self.centers_y[l]) ** 2)
                    cost.append(d - self.cruising_cost)           # (a) d_ij - c
        self.rows, self.cost, m = np.array(rows), np.array(cost), len(rows)
        self.cols = np.array(cols)   # Xun Li let Claude modify (2026-12-26): for pickup_shares
        self.A = coo_matrix((np.ones(2 * m), (np.r_[self.rows, n + np.array(cols)], np.r_[np.arange(m), np.arange(m)])),
                            shape=(2 * n, m)).tocsr()             # rows 0..n-1: (b), rows n..2n-1: (c)

    def get_matched_proportions(self, mu_available, rho):
        mu = np.asarray(mu_available.detach().cpu() if torch.is_tensor(mu_available) else mu_available, float).ravel()
        rho = np.asarray(rho.detach().cpu() if torch.is_tensor(rho) else rho, float).ravel()
        # solved in vehicles: res.x = scale * x_ij, so mu and rho are multiplied by scale
        res = linprog(self.cost, A_ub=self.A, b_ub=np.clip(np.r_[mu, rho], 0, None) * self.scale, bounds=(0, None),
                      method='highs')
        if res.status != 0:
            raise RuntimeError(f'HiGHS matching failed: {res.message}')
        self.flow = res.x            # Xun Li let Claude modify (2026-12-26): for pickup_shares
        out = np.bincount(self.rows, res.x / self.scale, minlength=self.num_cells)     # sum over j of x_ij
        # (e) matched_i = sum over j of x_ij / mu_i, between 0 and 1; 0 if the cell has no vehicles
        with np.errstate(invalid='ignore', divide='ignore'):
            matched = np.clip(np.where(mu > 0, out / np.where(mu > 0, mu, 1.0), 0.0), 0.0, 1.0)
        if self.weight_matrix is not None:
            matched = matched * self.weight_matrix
        return matched

    # Xun Li let Claude modify (2026-12-26): new method, the cells where the matched vehicles pick up their riders.
    def pickup_shares(self):
        """Share of cell i's matched vehicles whose rider is in cell k, from the last matching; a cell without matched
        vehicles keeps its own row (identity).

        q_ik = x_ik / sum over j of x_ij.  No matched vehicles in cell i: q_ii = 1, all others 0"""
        plan = coo_matrix((self.flow, (self.rows, self.cols)), shape=(self.num_cells, self.num_cells)).toarray()
        per_cell = plan.sum(1, keepdims=True)
        return np.divide(plan, per_cell, out=np.eye(self.num_cells), where=per_cell > 1e-9)

    # Xun Li let Claude modify (2026-12-29): new method, the matching lines of MelFleetModel.train_step, only moved.
    def match_step(self, supply, demand, idle_floor):
        """One training step. Returns the matched share of each cell's available vehicles (1, cells) and
        pickup_shares() (cells, cells).

        matched_i = min(1 - idle_floor, matched_i)"""
        matched = self.get_matched_proportions(supply, demand)
        matched = torch.as_tensor(np.asarray(matched), dtype=torch.float32, device=supply.device).reshape(1, -1)
        # Xun Li let Claude modify (2026-12-23): idle floor: at least idle_floor of each cell's available vehicles is
        # left idle, so the stay / move share and the move x, y get a gradient also where all would be matched.
        matched = torch.clamp(matched, max=1 - idle_floor)
        return matched, torch.as_tensor(self.pickup_shares(), dtype=torch.float32, device=supply.device)

    # Xun Li let Claude modify (2026-12-29): the two methods below are new: the training matching with groups.
    def trip_limits(self, trips):
        """The parts of (23)-(26) that stay the same in every epoch, for one step of mel_pooling.group_table (trips).
        One unknown x^k_ijs per possible trip (type k, first pickup in cell j, station s) and cell i in N(j)."""
        n, stations, count = self.num_cells, trips['demand'].shape[1], len(trips['type'])
        pair, trip = np.array([(p, row) for row, j in enumerate(trips['cell'])
                               for p in np.flatnonzero(self.cols == j)], int).reshape(-1, 2).T
        kind, start = trips['type'][trip], self.rows[pair]                               # k and i of each unknown
        unknown, ones = np.arange(len(pair)), np.ones(len(pair))
        # (21) n^k_js = sum over r of a^k_jrs
        per_trip = np.asarray(trips['riders'].sum(1)).ravel()
        # (23) with the opposite sign, because the solver minimizes: d_ij - 2 * n^k_js.  self.cost = d_ij - 2
        goal = self.cost[pair] + self.cruising_cost - self.cruising_cost * per_trip[trip]
        x_of_trip = coo_matrix((ones, (trip, unknown)), shape=(count, len(pair))).tocsr()     # sum over i of x^k_ijs
        # left side of (24), one row per type and cell
        vehicles = coo_matrix((ones, (kind * n + start, unknown)), shape=(len(self.types) * n, len(pair)))
        # left side of (25), one row per start cell r and station s where a trip has riders
        a = trips['riders'].tocoo()
        riders = coo_matrix((a.data, (a.col * stations + trips['station'][a.row], a.row)), shape=(n * stations, count))
        riders = riders.tocsr() @ x_of_trip
        used = np.flatnonzero(riders.getnnz(1))
        # left side of (26), one row per trip of a type with a smallest group (shuttle)
        whole = np.flatnonzero(np.array([rules.least_riders > 1 for rules in self.types])[trips['type']])
        # Xun Li let Claude modify (2027-01-01): used and groups in place of the right side, the riders can change
        return dict(kind=kind, start=start, trip=trip, goal=goal,
                    left=vstack([vehicles, riders[used], x_of_trip[whole]]).tocsr(),
                    used=used, groups=trips['groups'][whole])                                 # rows of (25), z_js

    # Xun Li let Claude modify (2027-01-01): new method, a faster way to solve (23)-(27); the problem is the same.
    def solve_from_last_solution(self, lp, right):
        """The best x of (23)-(27) for the right sides `right` of (24)-(26). lp: trip_limits of one step. From epoch to
        epoch only F^k_i in (24) changes (and the riders left in (25), when the types are matched in turn), so every
        step keeps its solver, which repairs its last solution until it is
        the best one again (warm start of the simplex method). In the first epoch it starts from zero. Where several x
        are equally good, it may find another one than a start from zero."""
        count, no_limit = len(right), highspy.kHighsInf
        if 'solver' not in lp:
            left = lp['left'].tocsc()
            problem = highspy.HighsLp()
            problem.num_row_, problem.num_col_ = left.shape
            problem.col_cost_ = lp['goal']                                                        # (23)
            problem.col_lower_ = np.zeros(left.shape[1])                                          # (27)
            problem.col_upper_ = np.full(left.shape[1], no_limit)
            problem.row_lower_, problem.row_upper_ = np.full(count, -no_limit), right             # (24)-(26)
            problem.a_matrix_.format_ = highspy.MatrixFormat.kColwise
            problem.a_matrix_.start_, problem.a_matrix_.index_ = left.indptr, left.indices
            problem.a_matrix_.value_ = left.data
            lp['solver'] = highspy.Highs()
            lp['solver'].setOptionValue('output_flag', False)
            lp['solver'].passModel(problem)
        else:
            lp['solver'].changeRowsBounds(count, np.arange(count, dtype=np.int32), np.full(count, -no_limit), right)
        solver, best = lp['solver'], highspy.HighsModelStatus.kOptimal
        solver.run()
        if solver.getModelStatus() != best:              # once more, from zero
            solver.clearSolver()
            solver.run()
        if solver.getModelStatus() != best:
            raise RuntimeError(f'the training matching with groups failed: {solver.getModelStatus()}')
        return np.array(solver.getSolution().col_value)

    def match_trips(self, free, trips, idle_floor, riders_left=None):
        """One training step with pooling: one matching for all vehicle types together. free: F^k_i of (18), (types,
        cells); trips: one step of mel_pooling.group_table with a^k_jrs (20), n^k_js (21), z_js (22) and delta_rs (19).
        Xun Li let Claude modify (2027-01-01): or one type alone, when trips holds only its trips (types in turn). Then
        riders_left = delta^k_rs, the riders who are still there, replaces delta_rs in (25) (docs/in_turn_design.md).

        (23) choose x to maximize  sum over k, i, j in N(i), s of (2 * n^k_js - d_ij) * x^k_ijs
        (24) sum over j in N(i), s of x^k_ijs <= F^k_i                     for every type k and cell i
        (25) sum over k, i, j in N(i) of a^k_jrs * x^k_ijs <= delta_rs     for every start cell r and station s
        (26) sum over i of x^shuttle_ijs <= z_js                           for every cell j and station s
        (27) x^k_ijs >= 0
        (28) matched^k_i = min(1 - idle_floor, sum over j, s of x^k_ijs / F^k_i)     0 without free vehicles
        (29) q^k_ijs = x^k_ijs / (sum over all j2, s2 of x^k_(i,j2,s2))
        x^k_ijs = vehicles of type k from cell i that make the trip from cell j to station s, / vehicles of the fleet.

        Returns matched (types, cells) and q (cells, possible trips); each trip belongs to one type."""
        if 'limits' not in trips:
            trips['limits'] = self.trip_limits(trips)
        lp, F = trips['limits'], np.clip(np.asarray(free.detach().cpu(), float), 0, None)
        # solved in vehicles: solution = scale * x^k_ijs, so the right sides are multiplied by scale
        # Xun Li let Claude modify (2027-01-01): starts from the solution of the epoch before (was linprog, from zero)
        riders = trips['demand'] if riders_left is None else riders_left           # delta_rs, or delta^k_rs in turn
        right = np.r_[F.ravel(), riders.ravel()[lp['used']], lp['groups']]         # (24), (25), (26)
        solution = self.solve_from_last_solution(lp, right * self.scale)
        x, kind, start = np.clip(solution, 0, None), lp['kind'], lp['start']
        per_cell = np.zeros_like(F)                                                # sum over j, s of x^k_ijs
        np.add.at(per_cell, (kind, start), x)
        any_trip = per_cell > 1e-9
        matched = np.divide(per_cell, F * self.scale, out=np.zeros_like(F), where=any_trip)              # (28)
        q = np.zeros((self.num_cells, len(trips['type'])))
        q[start, lp['trip']] = np.where(any_trip, 1 / np.where(any_trip, per_cell, 1), 0)[kind, start] * x   # (29)
        as_tensor = lambda values: torch.as_tensor(values, dtype=torch.float32, device=free.device)
        return as_tensor(np.minimum(matched, 1 - idle_floor)), as_tensor(q)
