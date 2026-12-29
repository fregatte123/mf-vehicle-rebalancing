# Xun Li let Claude modify (2026-12-29): new file, the matching (moved from mel_simulator.py, the logic is not changed).
"""The matching of vehicles and riders for the fleet. It knows nothing about the simulator.

Test: MelMatchingProcess, once per minute: single vehicles and riders -> the trips of this minute.
Training: MelOptimalTransport, once per 20-minute step: shares of vehicles and riders per cell -> the matched shares.
"""
import numpy as np
import torch
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

import safe_mf.models.matching_simulators as sim
from safe_mf.models.matching_models import OptimalTransport
from safe_mf.utils.utils import cells_to_index, get_neighboring_cells


class MelMatchingProcess(sim.GlobalMatchingProcess):
    """GlobalMatchingProcess with the paper's matching unchanged (one request per vehicle, 834 m); it only records, for
    each matched vehicle, its pickup distance and its rider's own trip (for the busy time, drop-off and battery)."""

    trips = []   # the last call: (vehicle id, pickup km, trip km, drop-off x, y) per matched vehicle
    # Xun Li let Claude modify (2026-12-29): given by the simulator
    dest = None      # each request's destination (x, y), by its id
    side_km = None   # side of the square

    def matching(self, requests, vehicles):
        req_ids, veh_ids, pickup = super().matching(requests, vehicles)
        origin = {int(r[0]): r[-2:] for r in requests}
        MelMatchingProcess.trips = []
        for rid, vid, p in zip(req_ids, veh_ids, pickup):
            dest = self.dest[int(rid)]
            trip_km = np.hypot(*(dest - origin[int(rid)])) * self.side_km
            MelMatchingProcess.trips.append((int(vid), p[0] * self.side_km, trip_km, dest[0], dest[1]))
        return req_ids, veh_ids, pickup


# Xun Li let Claude modify (2026-12-21): fleet_pairs, the trip check in the evaluation matching, removed.


# Xun Li let Claude modify (2026-12-18): the training matching solved by SciPy HiGHS instead of networkx.
class MelOptimalTransport(OptimalTransport):
    """The paper's OptimalTransport with the same problem solved by SciPy's HiGHS linear program instead of networkx's
    min_cost_flow, for the fleet training. The paper's flow graph is the linear program
        min sum_ij (d_ij - c) x_ij   s.t.   sum_j x_ij <= mu_i,   sum_i x_ij <= rho_j,   x >= 0
    (i a supply cell, j a demand cell within num_matching_cell_neighbors of i, d_ij the distance between the cell
    centres, c the cruising cost), and cell i's matched share is sum_j x_ij / mu_i. HiGHS is compiled code and the
    constraint matrix is built once, so a call only passes the new mu and rho. It is solved in vehicles (times scale,
    set by main()), since HiGHS tolerances are absolute (about 1e-7), and the shares are clipped to [0, 1]. Where two
    cells are equally far, an equally optimal solution may split the matching differently from networkx."""

    scale = 1.0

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
                    cost.append(d - self.cruising_cost)
        self.rows, self.cost, m = np.array(rows), np.array(cost), len(rows)
        self.cols = np.array(cols)   # Xun Li let Claude modify (2026-12-26): for pickup_shares
        self.A = coo_matrix((np.ones(2 * m), (np.r_[self.rows, n + np.array(cols)], np.r_[np.arange(m), np.arange(m)])),
                            shape=(2 * n, m)).tocsr()             # rows 0..n-1: supply cells, n..2n-1: demand cells

    def get_matched_proportions(self, mu_available, rho):
        mu = np.asarray(mu_available.detach().cpu() if torch.is_tensor(mu_available) else mu_available, float).ravel()
        rho = np.asarray(rho.detach().cpu() if torch.is_tensor(rho) else rho, float).ravel()
        res = linprog(self.cost, A_ub=self.A, b_ub=np.clip(np.r_[mu, rho], 0, None) * self.scale, bounds=(0, None),
                      method='highs')
        if res.status != 0:
            raise RuntimeError(f'HiGHS matching failed: {res.message}')
        self.flow = res.x            # Xun Li let Claude modify (2026-12-26): for pickup_shares
        out = np.bincount(self.rows, res.x / self.scale, minlength=self.num_cells)
        with np.errstate(invalid='ignore', divide='ignore'):
            matched = np.clip(np.where(mu > 0, out / np.where(mu > 0, mu, 1.0), 0.0), 0.0, 1.0)
        if self.weight_matrix is not None:
            matched = matched * self.weight_matrix
        return matched

    # Xun Li let Claude modify (2026-12-26): new method, the cells where the matched vehicles pick up their riders.
    def pickup_shares(self):
        """Share of cell i's matched vehicles whose rider is in cell k, from the last matching; a cell without matched
        vehicles keeps its own row (identity)."""
        plan = coo_matrix((self.flow, (self.rows, self.cols)), shape=(self.num_cells, self.num_cells)).toarray()
        per_cell = plan.sum(1, keepdims=True)
        return np.divide(plan, per_cell, out=np.eye(self.num_cells), where=per_cell > 1e-9)

    # Xun Li let Claude modify (2026-12-29): new method, the matching lines of MelFleetModel.train_step, only moved.
    def match_step(self, supply, demand, idle_floor):
        """One training step. Returns the matched share of each cell's available vehicles (1, cells) and
        pickup_shares() (cells, cells)."""
        matched = self.get_matched_proportions(supply, demand)
        matched = torch.as_tensor(np.asarray(matched), dtype=torch.float32, device=supply.device).reshape(1, -1)
        # Xun Li let Claude modify (2026-12-23): idle floor: at least idle_floor of each cell's available vehicles is
        # left idle, so the stay / move share and the move x, y get a gradient also where all would be matched.
        matched = torch.clamp(matched, max=1 - idle_floor)
        return matched, torch.as_tensor(self.pickup_shares(), dtype=torch.float32, device=supply.device)
