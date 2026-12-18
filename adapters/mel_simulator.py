# Xun Li let Claude modify (2026-12-15): new file, replaces adapters/mel_run.py and adapters/mel_simulators.py. One
# request simulator that only replaces GlobalRequestSimulator.init_requests, so every simulated day replays a real date.
"""Melbourne request simulator: GlobalRequestSimulator with only init_requests replaced, so every simulated day
replays one real date of days.npz (adapters/mel_dataset.py).

Usage, from the repo root, in the env that runs safe_mf/main.py:

    PYTHONPATH=. python adapters/mel_simulator.py --config configs/training/<name>.yaml      # training dates
    PYTHONPATH=. python adapters/mel_simulator.py --config configs/evaluation/<name>.yaml    # test dates

The environment creates one request simulator per simulated step, so the n-th one is step n % T of day n // T.
A day takes the next date (of --dates, or a random order of all dates, seeded) and draws each record's number of
requests, Poisson(lam). The requests of step t are the step's records, each repeated by its count, at the record's
origin point and at the minute of its start time (the matching round). Everything else is the paper's: the policy is
given the average demand (demand_matrix.npy), and matched vehicles move by the average OD matrix.

An evaluation also writes request_records<k>.npz next to its requests<k>.npy: record (runs, T, rows), the row of
days.npz each request row of requests<k>.npy comes from (-1 = padding), and dates (runs,), the date of each run.

Fleet training (docs/heterogeneous_fleet_design.html, no pooling): a training config with a fleet: section trains one
policy for three vehicle types (shuttle, car, e-scooter with a battery). MelFleetModel is called by the hook line at
the top of VehicleRepositioningSimultaneous.step and reuses the paper's helpers once per population layer;
MelFleetPolicy is the paper's MFPolicy with the type and battery layer in each state and a go-swap output.

Fleet ratio and mix (fleet configs): --fleet_ratio k sets the fleet to L = k x fleet.peak_requests vehicles (vehicles
per peak-step request), --fleet_mix the share of each type (in fleet.types order, summing to 1; without it the
config's mix is kept), and --checkpoint picks the trained policy an evaluation uses. The config is then written to
<config folder>/generated/<config name>[_k<100 k>][_mix<% per type>][_from-...].yaml, with a header naming the source
config and the flags; commit it with the results it produced. It is self-contained (running it without flags gives the
same run; the demand the fleet model sees is rescaled from the data's L to this L), and every fleet (and policy) gets
its own results folder. --write_config only writes it:

    PYTHONPATH=. python adapters/mel_simulator.py --config configs/training/<fleet>_run1.yaml --fleet_ratio 0.5 \
        --fleet_mix 0.1 0.5 0.4 --write_config
    PYTHONPATH=. python adapters/mel_simulator.py --config configs/training/generated/<fleet>_run1_k050_mix10-50-40.yaml
    PYTHONPATH=. python adapters/mel_simulator.py --config configs/evaluation/<fleet>.yaml --fleet_ratio 0.5 \
        --fleet_mix 0.1 0.5 0.4 --checkpoint mel_mfc_training/<fleet>_run1_k050_mix10-50-40_<run_id>/checkpoints/policy/policy_final.pt

Every run (with or without these flags) also writes <its results folder>/config.yaml: the config it used, with the
command on top.
"""
# Xun Li let Claude modify (2026-12-16): the docstring above adds the fleet training; imports for it.
# Xun Li let Claude modify (2026-12-18): the docstring above adds --fleet_ratio, --fleet_mix, --checkpoint, --write_config
# and the config.yaml kept in each results folder.
import argparse
import json
import re  # Xun Li let Claude modify (2026-12-18): for --checkpoint (the policy's fleet ratio in its run name)
import runpy
import sys
import time  # Xun Li let Claude modify (2026-12-18): to find a run folder named by its start time
from datetime import date  # Xun Li let Claude modify (2026-12-18): the date in a generated config's header
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from scipy.spatial.distance import cdist
# Xun Li let Claude modify (2026-12-18): imports for the HiGHS training matching (MelOptimalTransport).
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

import safe_mf.alg.safe_mf_marl as marl
import safe_mf.envs.vehicle_repositioning_simultaneous as envmod
import safe_mf.models.gradient_descent as gd
import safe_mf.models.matching_simulators as sim
from safe_mf.models.matching_models import OptimalTransport  # Xun Li let Claude modify (2026-12-18)
from safe_mf.models.policy import MFPolicy
from safe_mf.utils.data import normalize_distributions
from safe_mf.utils.entropy import js_divergence
from safe_mf.utils.utils import cells_to_index, get_neighboring_cells  # Xun Li let Claude modify (2026-12-18)


class MelRequestSimulator(sim.GlobalRequestSimulator):
    """GlobalRequestSimulator whose requests come from real dates (days.npz) instead of draws from rho."""

    @classmethod
    def load(cls, folder, dates=None, seed=0, keep=False):
        """Read the days.npz of a config's input folder; keep=True keeps each request's record for save().
        Returns the most requests a step can get (busiest expected step plus Poisson headroom)."""
        folder = Path(folder)
        z = np.load(folder.parent / 'days.npz')
        cls.z = {k: z[k] for k in z.files}
        meta = json.load(open(folder.parent / 'meta.json'))
        sq = meta['square']
        cls.x0, cls.y0, cls.side = sq['center_x'] - sq['side_m'] / 2, sq['center_y'] - sq['side_m'] / 2, sq['side_m']
        cls.T, cls.step_min = meta['horizon_T'], meta['step_min']
        cls.grid = sq['grid']   # Xun Li let Claude modify (2026-12-16): kept for the fleet training.
        cls.fleet_L = meta['fleet_size_L']   # Xun Li let Claude modify (2026-12-18): the L the data's demand is divided by.
        cls.by_step = [np.flatnonzero(cls.z['step'] == t) for t in range(cls.T)]
        cls.rng = np.random.default_rng(seed)
        known = list(cls.z['dates'])
        cls.order = np.array([known.index(d) for d in dates]) if dates else cls.rng.permutation(len(known))
        cls.keep, cls.calls, cls.days, cls.records = keep, 0, [], []
        busiest = max(np.bincount(cls.z['step'], w, cls.T).max() for w in cls.z['lam'][np.unique(cls.order)])
        return int(np.ceil(busiest + 6 * np.sqrt(busiest)))

    def init_requests(self, rho):
        cls = MelRequestSimulator
        day, t = divmod(cls.calls, cls.T)
        cls.calls += 1
        if t == 0:                                          # a new day: the next date and each record's request count
            cls.days.append(int(cls.order[day % len(cls.order)]))
            cls.counts = cls.rng.poisson(cls.z['lam'][cls.days[-1]])
        rec = np.repeat(cls.by_step[t], cls.counts[cls.by_step[t]])
        if cls.keep:
            cls.records.append(rec)
        x = (cls.z['origin_x'][rec] - cls.x0) / cls.side
        y = (cls.z['origin_y'][rec] - cls.y0) / cls.side
        request_round = cls.z['minute'][rec] * self.num_rounds // cls.step_min
        self.num_requests = len(rec)
        self.pending = np.ones(self.num_requests, dtype=bool)
        self.requests = np.column_stack((np.arange(self.num_requests), request_round, x, y))
        self.matched = np.column_stack((np.zeros(self.num_requests), request_round, -1 * np.ones(self.num_requests), x, y))
        if 'dest_x' in cls.z:   # Xun Li let Claude modify (2026-12-16): each request's own destination, row = request id.
            cls.dest = np.column_stack(((cls.z['dest_x'][rec] - cls.x0) / cls.side, (cls.z['dest_y'][rec] - cls.y0) / cls.side))

    @classmethod
    def save(cls, folder, k):
        """request_records<k>.npz next to requests<k>.npy (an evaluation's (runs, T, rows, 5) requests)."""
        req = np.load(folder / f'requests{k}.npy')
        runs, T, rows = req.shape[:3]
        if len(cls.records) != runs * T:
            raise SystemExit(f'{len(cls.records)} request simulators for {runs} runs x {T} steps')
        record = np.full((runs, T, rows), -1)
        for i, rec in enumerate(cls.records):
            r, t = divmod(i, T)
            record[r, t, :len(rec)] = rec
            if not np.allclose(req[r, t, :len(rec), 3], (cls.z['origin_x'][rec] - cls.x0) / cls.side):
                raise SystemExit(f'run {r} step {t}: the saved requests are not those of the records')
        np.savez_compressed(folder / f'request_records{k}.npz', record=record, dates=cls.z['dates'][cls.days])
        print(f'saved {folder / f"request_records{k}.npz"}: {sum(map(len, cls.records)):,} requests, {runs} runs')


# Xun Li let Claude modify (2026-12-16): new classes, the fleet training model (docs/heterogeneous_fleet_design.html).
class MelFleetModel:
    """Training model of the three-population fleet, without pooling (one rider per trip). Called by the hook line at
    the top of VehicleRepositioningSimultaneous.step in training; reuses the paper's helpers once per population layer
    (_step_probabilistic, the OD move, the optimal-transport matching).

    Layers: one per type, or one per battery layer b = 0..B-1 (b*R/B to (b+1)*R/B km) for a type with a battery
    (battery: true, range_km > 0). mu[l] (1, cells) is the share of the type's fleet in service on layer l; swap[k][w-1]
    the share w steps before the end of its swap (at a station). One step:
      the policy gives every layer's representative points a move a, a go-swap probability and a reposition
      probability; a move is a fraction of the type's maximum distance (r_k * a / max(1, |a|)); a scooter at or below
      its reserve layer b_min(z) always goes to swap (hard rule);
      matching: the paper's optimal transport of all types' available vehicles (times trips_per_step) to the demand;
      each cell's matched share applies to every type in the cell;
      moves: repositioned mass spreads from the moved points, matched mass follows the OD matrix, idle mass gets the
      noise; a battery layer drops by the distance (mass split between the two nearest layers); swaps count down and
      come back full at the station;
      reward: 1/2 (riders served / riders - JS(available vehicles || riders) + 1 + lambda_S beta_S + lambda_B beta_B),
      with the seat-coverage barrier beta_S (one seat per vehicle without pooling) and the battery-reserve barrier
      beta_B. As in the paper, the matching result is held fixed in the gradient."""

    current = None

    def __init__(self, cfg, num_vehicles, num_rounds=20):
        R = MelRequestSimulator
        self.names = list(cfg['types'])
        t = [cfg['types'][n] for n in self.names]
        self.L = np.array([x['vehicles'] for x in t], float)
        if self.L.sum() != num_vehicles:
            raise SystemExit(f'fleet.types has {self.L.sum():.0f} vehicles, real_world_matching_cfg.num_vehicles is {num_vehicles}')
        self.share = self.L / self.L.sum()                               # L_k / L
        # Xun Li let Claude modify (2026-12-18): the data's demand is requests / its L; x this gives requests / this
        # fleet's L (--fleet_ratio). 1 when the fleet is the data's, so nothing changes without the flag.
        self.demand_scale = R.fleet_L / self.L.sum()
        self.v0 = np.array([x['speed_empty'] for x in t], float)         # km/h
        self.range = np.array([x.get('range_km', 0) for x in t], float)  # km; 0 = battery not tracked
        self.battery = cfg.get('battery', True)
        self.B, self.tau_s, self.trips = cfg.get('battery_layers', 6), cfg.get('swap_steps', 1), cfg.get('trips_per_step', 1)
        cov, res = cfg.get('coverage', {}), cfg.get('battery_reserve', {})
        self.kappa, self.eta, self.margin = cov.get('kappa', 1.0), cov.get('eta', 0.25), cov.get('margin', 0.05)
        self.lam_S, self.eps, self.lam_B = cov.get('weight', 1.0), res.get('epsilon', 0.05), res.get('weight', 1.0)
        G, self.side_km, self.step_h = R.grid, R.side / 1000, R.step_min / 60
        self.G, n = G, G * G
        self.reach = self.v0 * self.step_h / self.side_km                # r_k: maximum move in one step, share of the side
        self.tracked = [k for k in range(len(self.names)) if self.battery and self.range[k] > 0]
        self.layers = [(k, b) for k in range(len(self.names)) for b in (range(self.B) if k in self.tracked else [None])]
        self.mu_dim = len(self.layers) * n
        lm = ~R.z['fm']                                                  # stations: the origin of every last-mile record
        st = np.unique(np.round(np.c_[(R.z['origin_x'][lm] - R.x0) / R.side, (R.z['origin_y'][lm] - R.y0) / R.side], 6), axis=0)
        c = (np.arange(G) + 0.5) / G
        centres = np.array([(a, b) for a in c for b in c])               # cell index = x_idx * G + y_idx
        d = cdist(centres, st)
        near = st[d.argmin(1)]
        station_cell = np.clip((near[:, 0] * G).astype(int), 0, G - 1) * G + np.clip((near[:, 1] * G).astype(int), 0, G - 1)
        self.to_station = torch.zeros(n, n)
        self.to_station[np.arange(n), station_cell] = 1.0                # mass of cell z -> its nearest station's cell
        dst_km = d.min(1) * self.side_km
        self.cell_km = torch.tensor(cdist(centres, centres) * self.side_km, dtype=torch.float32)
        self.b_min, self.countdown = {}, {}
        for k in self.tracked:                                           # reserve layer and swap countdown, per cell
            self.b_min[k] = np.ceil(dst_km * self.B / self.range[k]).astype(int)
            self.countdown[k] = np.ceil(dst_km / (self.v0[k] * self.step_h)).astype(int) + self.tau_s - 1
        # Xun Li let Claude modify (2026-12-16): for the fleet evaluation: loaded speed, each cell's nearest station
        # point, the matching rounds (busy time is counted in rounds) and the log.
        self.v1 = np.array([x.get('speed_loaded', x['speed_empty']) for x in t], float)   # km/h with riders
        self.cell_station_xy, self.cell_dst_km = near, dst_km
        self.num_rounds, self.round_min = num_rounds, R.step_min / num_rounds
        self.log = []
        MelFleetModel.current = self

    @staticmethod
    def split(q, device):
        """Battery layers used, q (cells,) >= 0, as (drop, weight (1, cells)) pairs: drop floor(q) with weight 1 - frac
        and floor(q) + 1 with weight frac, so the mean drop is exact."""
        f = np.floor(q).astype(int)
        frac = q - f
        out = {}
        for d in np.unique(f):
            on = (f == d).astype(np.float32)
            out[d] = out.get(d, 0) + on * (1 - frac)
            out[d + 1] = out.get(d + 1, 0) + on * frac
        return [(d, torch.tensor(w, dtype=torch.float32, device=device).reshape(1, -1)) for d, w in out.items() if np.any(w)]

    # Xun Li let Claude modify (2026-12-18): faster spreading, the same math as env._step_probabilistic.
    @staticmethod
    def spread(env, next_states, mu):
        """env._step_probabilistic with the same result: next_mu[i*G + j] = sum_a mu[a] p0[a, i] p1[a, j], computed as
        one (G, n) x (n, G) product instead of a (n, n) matrix filled by G slice writes (in the backward pass each
        slice write copies the whole matrix; the fleet makes 22 calls per step)."""
        p0 = env._apply_truncated_cdf(next_states[:, 0:1])
        p1 = env._apply_truncated_cdf(next_states[:, 1:2])
        return (p0.T @ (mu.reshape(-1, 1) * p1)).reshape(1, -1)

    @staticmethod
    def barrier(x, flat):
        """log(x) (flat: log(min(1, x))), and -10 where x <= 0, as the paper's code does for a violated constraint."""
        x_safe = torch.clamp(x, min=1e-12)
        value = torch.log(torch.clamp(x_safe, max=1.0)) if flat else torch.log(x_safe)
        return torch.where(x > 0, value, torch.full_like(value, -10.0))

    def train_step(self, env, policy, step, exploration, policy_optimization, train_matching_model):
        dev, n = env.device, env.num_cells
        T = env.demand_matrix.shape[0]
        if step == 0:                                    # a new episode: every type at mu_0, scooters full, no swaps
            # Xun Li let Claude modify (2026-12-16): the fixed tables follow the environment's device (cpu or mps).
            self.to_station, self.cell_km = self.to_station.to(dev), self.cell_km.to(dev)
            self.kernel = torch.ones(1, 1, 3, 3, device=dev)
            self.points = env.perturb_cell_centers(env.cell_centers)
            self.mu = [env.mu.clone() if b in (None, self.B - 1) else torch.zeros_like(env.mu) for k, b in self.layers]
            self.swap = {k: [torch.zeros_like(env.mu) for _ in range(max(1, self.countdown[k].max()))] for k in self.tracked}
        # Xun Li let Claude modify (2026-12-18): x demand_scale, requests / this fleet's L (--fleet_ratio).
        demand = env.demand_matrix[step] * self.demand_scale             # (1, cells): requests / L
        od = env.origin_destination_matrix[step]
        # the policy: every layer's representative points, with the type (one-hot) and the battery layer
        rows = []
        for k, b in self.layers:
            onehot = torch.zeros(n, len(self.names), device=dev)
            onehot[:, k] = 1.0
            level = torch.full((n, 1), 1.0 if b is None else b / (self.B - 1), device=dev)
            rows.append(torch.cat([self.points, onehot, level], 1))
        actions = policy(torch.cat(rows), torch.cat(self.mu, 1), demand, exploration, step)   # move x, move y, go-swap, p
        index = {lb: i for i, lb in enumerate(self.layers)}
        parts, available = [], torch.zeros(1, n, device=dev)
        for i, (k, b) in enumerate(self.layers):
            a = actions[i * n:(i + 1) * n]
            move = a[:, :2] / torch.clamp(a[:, :2].norm(dim=1, keepdim=True), min=1.0)
            nxt = torch.clamp(self.points + self.reach[k] * move, 0.0, 1.0)  # a fraction of the maximum distance
            p_rep = a[:, 3].reshape(1, -1)
            if b is None:
                p_swap = torch.zeros_like(p_rep)
            else:
                p_swap = ((a[:, 2] + 1) / 2).reshape(1, -1)
                forced = torch.tensor(b <= self.b_min[k], device=dev).reshape(1, -1)   # hard rule
                p_swap = torch.where(forced, torch.ones_like(p_swap), p_swap)
            mu = self.mu[i]
            m_rep, m_av, m_swap = (1 - p_swap) * p_rep * mu, (1 - p_swap) * (1 - p_rep) * mu, p_swap * mu
            available = available + self.share[k] * m_av
            parts.append((k, b, nxt, m_rep, m_av, m_swap))
        # matching: the paper's optimal transport, all types' available vehicles (trips per step each) to the demand
        supply = self.trips * available
        matched = env.mf_matching.get_matched_proportions(supply, demand)
        matched = torch.as_tensor(np.asarray(matched), dtype=torch.float32, device=dev).reshape(1, -1)
        # moves
        new = [torch.zeros(1, n, device=dev) for _ in self.layers]
        rep_next, mat_next, idle_next = (torch.zeros(1, n, device=dev) for _ in range(3))
        trip_km = (od * self.cell_km).sum(1).cpu().numpy()                     # mean trip length from each cell (km)
        for k, b, nxt, m_rep, m_av, m_swap in parts:
            i, w = index[(k, b)], self.share[k]
            m_mat, m_idle = matched * m_av, (1 - matched) * m_av
            if b is None:
                # Xun Li let Claude modify (2026-12-18): self.spread (same math, faster) instead of env._step_probabilistic.
                r_, t_, s_ = self.spread(env, nxt, m_rep), m_mat @ od, self.spread(env, self.points, m_idle)
                new[i] = new[i] + r_ + t_ + s_
            else:
                q_rep = ((nxt - self.points).norm(dim=1) * self.side_km * self.B / self.range[k]).detach().cpu().numpy()
                r_, t_ = 0, 0
                for drop, wt in self.split(q_rep, dev):        # repositioned: drop by the move length
                    x = self.spread(env, nxt, wt * m_rep)  # Xun Li let Claude modify (2026-12-18): self.spread
                    j = index[(k, max(b - drop, 0))]
                    new[j], r_ = new[j] + x, r_ + x
                for drop, wt in self.split(trip_km * self.B / self.range[k], dev):   # matched: by the mean trip length
                    x = (wt * m_mat) @ od
                    j = index[(k, max(b - drop, 0))]
                    new[j], t_ = new[j] + x, t_ + x
                s_ = self.spread(env, self.points, m_idle)  # Xun Li let Claude modify (2026-12-18): self.spread
                new[i] = new[i] + s_
            rep_next, mat_next, idle_next = rep_next + w * r_, mat_next + w * t_, idle_next + w * s_
        for k in self.tracked:                           # swaps: count down, then the new ones go to the nearest station
            top, old = index[(k, self.B - 1)], self.swap[k]
            fresh = [torch.zeros(1, n, device=dev) for _ in old]
            new[top] = new[top] + old[0]                 # countdown reaches 0: full, in service at the station
            for w_ in range(1, len(old)):
                fresh[w_ - 1] = fresh[w_ - 1] + old[w_]
            sent = sum(m_swap for kk, b, _, _, _, m_swap in parts if kk == k)
            for c_ in np.unique(self.countdown[k]):
                moved = (sent * torch.tensor(self.countdown[k] == c_, dtype=torch.float32, device=dev).reshape(1, -1)) @ self.to_station
                if c_ == 0:
                    new[top] = new[top] + moved
                else:
                    fresh[c_ - 1] = fresh[c_ - 1] + moved
            self.swap[k] = fresh
        self.mu = new
        env.mu = sum(self.share[k] * m for (k, b), m in zip(self.layers, self.mu)) + \
            sum(self.share[k] * s for k in self.tracked for s in self.swap[k])
        # reward: riders served / riders - JS(available vehicles || riders), and the two barriers
        served = (matched * supply).sum() / demand.sum()
        js = js_divergence(normalize_distributions(available), normalize_distributions(demand)).squeeze()
        reward = 0.5 * (served - js + 1)
        nxt_demand = env.demand_matrix[min(step + 1, T - 1)] * self.demand_scale  # Xun Li let Claude modify (2026-12-18)
        in_service = torch.zeros(1, n, device=dev)       # next step's vehicles in service, scooters at the reserve left out
        phi = torch.zeros((), device=dev)
        for (k, b), m in zip(self.layers, self.mu):
            ok = torch.ones(1, n, device=dev) if b is None else torch.tensor(b > self.b_min[k], dtype=torch.float32, device=dev).reshape(1, -1)
            in_service = in_service + self.share[k] * ok * m
            if b is not None:
                phi = phi + ((1 - ok) * m).sum() / len(self.tracked)
        near = torch.nn.functional.conv2d(in_service.reshape(1, 1, self.G, self.G), self.kernel, padding=1).reshape(1, -1)
        coverage = torch.minimum(nxt_demand, near / self.kappa).sum() / nxt_demand.sum()   # g_t
        beta_s = self.barrier((coverage - (1 - self.eta)) / self.margin, flat=True)
        barriers = self.lam_S * beta_s
        if self.tracked:
            barriers = barriers + self.lam_B * self.barrier(1 - phi / self.eps, flat=False)
        lifted = 0.5 * (reward + barriers)
        self.last = {name: float(v) for name, v in dict(served=served, js=js, coverage=coverage, phi=phi, beta_s=beta_s,
                                                       barriers=barriers, reward=lifted,
                                                       available=available.sum(), swapping=sum(s.sum() for k in self.tracked for s in self.swap[k])).items()}
        if policy_optimization:
            return lifted
        mu_rep = sum(self.share[k] * m_rep for k, b, _, m_rep, _, _ in parts)
        mu_mat = sum(self.share[k] * matched * m_av for k, b, _, _, m_av, _ in parts)
        mu_idle = sum(self.share[k] * (1 - matched) * m_av for k, b, _, _, m_av, _ in parts)
        return None, None, None, mu_rep, mu_mat, mu_idle, rep_next, mat_next, idle_next, matched, lifted

    # Xun Li let Claude modify (2026-12-16): the fleet evaluation, called by hooks A, B and C in the evaluation part of
    # VehicleRepositioningSimultaneous.step. Each vehicle's type, battery (km), swap countdown and the rounds it is still
    # busy with a trip are kept in the order of the environment's ra_states.
    def cell_of(self, xy):
        G = self.G
        return np.clip((xy[:, 0] * G).astype(int), 0, G - 1) * G + np.clip((xy[:, 1] * G).astype(int), 0, G - 1)

    def layer_of(self):
        """Each vehicle's battery layer 0..B-1 from its km left; -1 for a type without a tracked battery."""
        R = self.range[self.kind]
        on = np.isin(self.kind, self.tracked)
        return np.where(on, np.clip(np.floor(self.soc * self.B / np.where(R > 0, R, 1)), 0, self.B - 1), -1).astype(int)

    def eval_policy(self, env, step, policy):
        """Hook A: the policy the paper's step calls. A MelFleetPolicy gets each vehicle's position, type and battery
        layer, and mu per layer counted from the vehicles in service; its move is scaled to the vehicle's maximum
        distance and its go-swap is drawn here. Another policy (no rebalancing) is used as it is and never sends a scooter
        to swap; the hard rule still does."""
        n_veh = env.ra_states.shape[0]
        if step == 0:                                    # a new day: types in blocks, full batteries, nothing pending
            self.kind = np.repeat(np.arange(len(self.names)), self.L.astype(int))
            self.soc, self.wait, self.busy = self.range[self.kind].copy(), np.zeros(n_veh, int), np.zeros(n_veh, int)
            env.get_matched_states = lambda states, od: states   # matched vehicles stay at their rider's drop-off
        self.swap_draw = np.zeros(n_veh, bool)
        if not isinstance(policy, MelFleetPolicy):
            return policy
        fleet = self

        def act(states, mu, demand, exploration=None, step_=None):
            dev, n = states.device, env.num_cells
            layer, cells, in_service = fleet.layer_of(), fleet.cell_of(states.cpu().numpy()), fleet.wait == 0
            onehot = torch.zeros(n_veh, len(fleet.names), device=dev)
            onehot[torch.arange(n_veh), torch.from_numpy(fleet.kind)] = 1.0
            level = torch.tensor(np.where(layer < 0, 1.0, layer / (fleet.B - 1)), dtype=torch.float32, device=dev).reshape(-1, 1)
            mu_in = []
            for k, b in fleet.layers:                    # share of type k's fleet in service on each layer, per cell
                on = in_service & (fleet.kind == k) & ((layer == b) if b is not None else True)
                mu_in.append(np.bincount(cells[on], minlength=n) / fleet.L[k])
            mu_in = torch.tensor(np.concatenate(mu_in), dtype=torch.float32, device=dev).reshape(1, -1)
            # Xun Li let Claude modify (2026-12-18): x demand_scale, requests / this fleet's L (--fleet_ratio).
            a = policy(torch.cat([states, onehot, level], 1), mu_in, demand * fleet.demand_scale, exploration, step_)
            move = a[:, :2] / torch.clamp(a[:, :2].norm(dim=1, keepdim=True), min=1.0)
            move = move * torch.tensor(fleet.reach[fleet.kind], dtype=torch.float32, device=dev).reshape(-1, 1)
            fleet.swap_draw = np.random.random(n_veh) < ((a[:, 2] + 1) / 2).cpu().numpy() * (layer >= 0)
            return torch.cat([move, a[:, 3:4]], 1)       # the paper's format: move, reposition probability

        return act

    def before_matching(self, env, step, ra_states, mask_controlled, rep_next):
        """Hook B: a scooter at or below its reserve layer b_min(z), or drawn by go-swap, goes to swap; vehicles in a swap
        or still on a trip are not repositioned; only the vehicles in service go on through the paper's step."""
        xy = ra_states.cpu().numpy().astype(float)
        cell, layer = self.cell_of(xy), self.layer_of()
        b_min = np.full(len(xy), -1)
        for k in self.tracked:
            on = self.kind == k
            b_min[on] = self.b_min[k][cell[on]]
        self.go = (layer >= 0) & (self.wait == 0) & (self.busy == 0) & ((layer <= b_min) | self.swap_draw)
        out = (self.wait > 0) | self.go
        mc = mask_controlled.cpu().numpy() & ~out & (self.busy == 0)
        rep = rep_next.cpu().numpy().astype(float)
        keep = ~out
        self.xy, self.out_idx = xy, np.flatnonzero(out)
        self.rep_idx, self.avail = np.flatnonzero(keep & mc), np.flatnonzero(keep & ~mc)
        self.rep_km = np.linalg.norm(rep - xy, axis=1) * self.side_km
        self.avail_kind, self.avail_busy, self.avail_soc = self.kind[self.avail], self.busy[self.avail], self.soc[self.avail]
        k = torch.from_numpy(keep).to(ra_states.device)
        return (ra_states[k], torch.from_numpy(mc[keep]).to(mask_controlled.device),
                torch.from_numpy(rep[keep]).type(rep_next.dtype).to(rep_next.device))

    def after_step(self, env, step, mask_controlled, matched_mask):
        """Hook C: battery used, trips that run past the step end, swap countdowns (full again at 0), the newly sent
        scooters placed at their nearest station, the vehicles out of service put back into ra_states and mu."""
        vs, K, n = MelVehicleSimulator.current, len(self.names), len(self.kind)
        m = matched_mask.cpu().numpy()
        km = np.zeros(n)
        km[self.rep_idx] = self.rep_km[self.rep_idx]
        km[self.avail] += vs.km
        tracked = np.isin(self.kind, self.tracked)
        self.soc[tracked] -= km[tracked]
        busy = np.zeros(n, int)
        busy[self.avail] = np.maximum(0, np.ceil(vs.free_at - self.num_rounds)).astype(int)
        cell = self.cell_of(self.xy)
        wait, waiting = self.wait.copy(), self.wait > 0
        wait[waiting] -= 1
        for k in self.tracked:                           # the decision step is the first drive step
            on = self.go & (self.kind == k)
            wait[on] = self.countdown[k][cell[on]]
        done = (waiting | self.go) & (wait == 0)
        self.soc[done] = self.range[self.kind][done]     # swap done: full
        out_xy = self.xy[self.out_idx].copy()
        went = self.go[self.out_idx]
        out_xy[went] = self.cell_station_xy[cell[self.out_idx][went]]   # sent to swap: now at the nearest station
        if len(self.out_idx):
            t = torch.from_numpy(out_xy).type(env.ra_states.dtype).to(env.ra_states.device)
            env.ra_states = torch.cat([env.ra_states, t])
            env.mu = env.mu + env.mf_deterministic_step(t)
        per = lambda idx, w=None: np.bincount(self.kind[idx], w, minlength=K)
        self.log.append(dict(in_service=per(np.flatnonzero(~((self.wait > 0) | self.go))), out=per(self.out_idx),
                             swaps=per(np.flatnonzero(self.go)), matched=per(self.avail[vs.trips > 0]),
                             trips=per(self.avail, vs.trips), km=per(np.arange(n), km),
                             soc_min=np.array([self.soc[tracked].min() if tracked.any() else np.nan])))
        order = np.r_[self.rep_idx, self.avail[m], self.avail[~m], self.out_idx]   # the order of the new ra_states
        self.kind, self.soc, self.wait, self.busy = self.kind[order], self.soc[order], wait[order], busy[order]

    def save(self, folder, k):
        """fleet<k>.npz next to requests<k>.npy: per run, step and type the vehicles in service, out of service (in a
        swap), sent to swap, matched, trips and km; the lowest scooter battery (km) per run and step."""
        runs, T = np.load(folder / f'requests{k}.npy', mmap_mode='r').shape[:2]
        if len(self.log) != runs * T:
            raise SystemExit(f'{len(self.log)} fleet steps for {runs} runs x {T} steps')
        a = {key: np.array([s[key] for s in self.log]).reshape(runs, T, -1) for key in self.log[0]}
        np.savez_compressed(folder / f'fleet{k}.npz', types=np.array(self.names), vehicles=self.L, **a)
        print(f'saved {folder / f"fleet{k}.npz"}')
        for i, name in enumerate(self.names):
            L = self.L[i]
            print(f'  {name:8s} {L:5.0f} vehicles: {a["trips"][..., i].sum() / runs / L:5.1f} trips, {a["km"][..., i].sum() / runs / L:5.1f} km,'
                  f' {a["swaps"][..., i].sum() / runs / L:4.2f} swaps per vehicle per day; at most {a["out"][..., i].max() / L:.1%} in a swap at once')


class MelVehicleSimulator(sim.GlobalVehicleSimulator):
    """GlobalVehicleSimulator whose vehicles have a type and are busy for their trip time (fleet evaluation). Replaces
    ra_init_vehicles (adds each vehicle's type and the round it is free from), get_available_vehicles (free = its trip
    has ended) and update_available_vehicles (a matched vehicle moves to its rider's drop-off and is busy for
    pickup / empty speed + trip / loaded speed, then free again, also within the step). A scooter below its reserve
    (layer b_min(z) at its position) takes no more trips; it swaps at the next step (hard rule)."""

    current = None

    def ra_init_vehicles(self, ra_states, num_available):
        super().ra_init_vehicles(ra_states, num_available)
        f = MelFleetModel.current
        self.kind, self.free_at, self.round = f.avail_kind, f.avail_busy.astype(float), 0
        self.km, self.trips = np.zeros(num_available), np.zeros(num_available, int)
        self.soc0, self.tracked = f.avail_soc.copy(), np.isin(self.kind, f.tracked)   # km left at the step start
        MelVehicleSimulator.current = self

    def km_left(self):
        return self.soc0 - self.km

    def reserve_km(self):
        """Each vehicle's reserve at its position, (b_min(z) + 1) * R / B km; -inf without a tracked battery."""
        f = MelFleetModel.current
        cell, r = f.cell_of(self.vehicles[:, -2:]), np.full(len(self.vehicles), -np.inf)
        for k in f.tracked:
            on = self.kind == k
            r[on] = (f.b_min[k][cell[on]] + 1) * f.range[k] / f.B
        return r

    def get_available_vehicles(self):
        free = self.free_at <= self.round
        if self.tracked.any():                           # a scooter below its reserve takes no more trips this step
            free &= ~self.tracked | (self.km_left() > self.reserve_km())
        return self.vehicles[free]

    def update_available_vehicles(self, matched_ids, round):
        super().update_available_vehicles(matched_ids, round)
        f = MelFleetModel.current
        for j, pick_km, trip_km, x, y in MelMatchingProcess.trips:
            k = self.kind[j]
            minutes = 60 * (pick_km / f.v0[k] + trip_km / f.v1[k])
            self.free_at[j] = round + max(1, np.ceil(minutes / f.round_min))
            self.vehicles[j, -2:] = (x, y)
            self.km[j] += pick_km + trip_km
            self.trips[j] += 1
        self.round = round + 1


class MelMatchingProcess(sim.GlobalMatchingProcess):
    """GlobalMatchingProcess with the paper's matching unchanged (one request per vehicle, 834 m); it only records, for
    each matched vehicle, its pickup distance and its rider's own trip (for the busy time, drop-off and battery)."""

    trips = []   # the last call: (vehicle id, pickup km, trip km, drop-off x, y) per matched vehicle

    def matching(self, requests, vehicles):
        req_ids, veh_ids, pickup = super().matching(requests, vehicles)
        f, R = MelFleetModel.current, MelRequestSimulator
        origin = {int(r[0]): r[-2:] for r in requests}
        MelMatchingProcess.trips = []
        for rid, vid, p in zip(req_ids, veh_ids, pickup):
            dest = R.dest[int(rid)]
            trip_km = np.hypot(*(dest - origin[int(rid)])) * f.side_km
            MelMatchingProcess.trips.append((int(vid), p[0] * f.side_km, trip_km, dest[0], dest[1]))
        return req_ids, veh_ids, pickup


def fleet_pairs(requests, vehicles):
    """The pairs the fleet allows, for the hook in GlobalMatchingProcess.matching: a scooter takes a request only if it
    can drive the pickup and the trip and then still reach the nearest station from the drop-off."""
    vs, f, R = MelVehicleSimulator.current, MelFleetModel.current, MelRequestSimulator
    vid = vehicles[:, 0].astype(int)
    ok = np.ones((len(requests), len(vehicles)), bool)
    scooter = vs.tracked[vid]
    if len(requests) == 0 or not scooter.any():
        return ok
    dest = R.dest[requests[:, 0].astype(int)]
    trip_km = np.hypot(*(dest - requests[:, -2:]).T) * f.side_km
    to_station = f.cell_dst_km[f.cell_of(dest)]
    pickup_km = cdist(requests[:, -2:], vehicles[scooter][:, -2:]) * f.side_km
    ok[:, scooter] = pickup_km + (trip_km + to_station)[:, None] <= vs.km_left()[vid[scooter]][None, :]
    return ok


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
        self.A = coo_matrix((np.ones(2 * m), (np.r_[self.rows, n + np.array(cols)], np.r_[np.arange(m), np.arange(m)])),
                            shape=(2 * n, m)).tocsr()             # rows 0..n-1: supply cells, n..2n-1: demand cells

    def get_matched_proportions(self, mu_available, rho):
        mu = np.asarray(mu_available.detach().cpu() if torch.is_tensor(mu_available) else mu_available, float).ravel()
        rho = np.asarray(rho.detach().cpu() if torch.is_tensor(rho) else rho, float).ravel()
        res = linprog(self.cost, A_ub=self.A, b_ub=np.clip(np.r_[mu, rho], 0, None) * self.scale, bounds=(0, None),
                      method='highs')
        if res.status != 0:
            raise RuntimeError(f'HiGHS matching failed: {res.message}')
        out = np.bincount(self.rows, res.x / self.scale, minlength=self.num_cells)
        with np.errstate(invalid='ignore', divide='ignore'):
            matched = np.clip(np.where(mu > 0, out / np.where(mu > 0, mu, 1.0), 0.0), 0.0, 1.0)
        if self.weight_matrix is not None:
            matched = matched * self.weight_matrix
        return matched


class MelFleetPolicy(MFPolicy):
    """The paper's MFPolicy for the three-population fleet; its network and forward are kept. Changes: each row's state
    also holds the vehicle type (one-hot) and its battery layer; one more output, go-swap (in [-1, 1], used as
    (x + 1) / 2); and mu (all layers) with the demand enters through one linear layer computed once per step. The
    first layer is then W_s s + W_e (E [mu; demand]), the same functions as the paper's W [s; mu; demand], but cheap
    for 8 x 625 rows."""

    def __init__(self, state_dim, num_cells, action_dim, hidden_dims, state_space, action_space,
                 non_stationary=False, device=torch.device('cpu')):
        super().__init__(state_dim, num_cells, action_dim, hidden_dims, state_space, action_space, non_stationary, device)
        f = MelFleetModel.current
        h = hidden_dims[0]
        self.action_dim = action_dim + 1                 # move x, move y, go-swap; the next output is p (reposition)
        self.encoder = nn.Linear(f.mu_dim + num_cells, h, bias=False)
        self.model[0] = nn.Linear(state_dim + len(f.names) + 1 + h + (1 if non_stationary else 0), h)
        self.model[-2] = nn.Linear(hidden_dims[-1], self.action_dim + 1)
        self.reset_weights()

    def forward(self, states, mu, demand, exploration=None, step=None):
        z = self.encoder(torch.cat([mu, demand], 1))     # the fleet and the demand, once per step
        return super().forward(states, z, demand[:, :0], exploration, step)


# Xun Li let Claude modify (2026-12-18): new function, the config for --fleet_ratio, --fleet_mix and --checkpoint.
def fleet_ratio_config(cfg, folder, k, mix, checkpoint, config_path):
    """The config with the fleet set to L = k x fleet.peak_requests vehicles (k: vehicles per peak-step request; without
    k, the config's fleet size), split by the shares mix (in fleet.types order; without mix, the config's mix) and
    rounded by largest remainder so the types sum to L; num_vehicles = L and, for an evaluation, num_agents = L; and the
    checkpoint replaced. Written as <config name>[_k<100 k>][_mix<% per type>][_from-...].yaml in a generated/ folder
    next to the config (a header names the source config and the flags); main.py names the run after the config file,
    so each fleet and policy gets its own results folder. The file is self-contained: running it without flags gives the
    same run. An existing file with the same settings is left as it is. Returns its path."""
    name = Path(config_path).stem
    if k is not None or mix:
        fleet = cfg.get('fleet') or {}
        names = list(fleet.get('types', {}))
        if not names:
            raise SystemExit('--fleet_ratio and --fleet_mix need a config with a fleet: section')
        base = np.array([fleet['types'][n]['vehicles'] for n in names], float)
        L = int(base.sum())
        if k is not None:
            if k <= 0 or 'peak_requests' not in fleet:
                raise SystemExit('--fleet_ratio needs k > 0 and a fleet: section with peak_requests (the training '
                                 'data\'s meta.json requests_per_step.peak)')
            peak = json.load(open(folder.parent / 'meta.json'))['requests_per_step']['peak']
            if cfg['exec_type'] != 'eval' and abs(peak - fleet['peak_requests']) > 1:
                print(f"warning: fleet.peak_requests {fleet['peak_requests']} is not this training data's peak {peak}")
            L = int(np.floor(k * fleet['peak_requests'] + 0.5))
            name += f'_k{int(round(k * 100)):03d}'
        if mix:
            if len(mix) != len(names) or min(mix) <= 0 or abs(sum(mix) - 1) > 1e-3:
                raise SystemExit(f'--fleet_mix needs {len(names)} shares > 0 summing to 1, in the order {names} '
                                 '(to drop a type, remove it from fleet.types)')
            base = np.array(mix, float)
            name += '_mix' + '-'.join(f'{round(100 * x, 1):g}'.replace('.', 'p') for x in mix)
        exact = L * base / base.sum()
        counts = np.floor(exact).astype(int)
        for i in np.argsort(counts - exact)[:L - counts.sum()]:   # largest remainders get the missing vehicles
            counts[i] += 1
        if counts.min() == 0:
            raise SystemExit(f'the fleet {dict(zip(names, counts.tolist()))} has a type with no vehicles')
        for n, c in zip(names, counts):
            fleet['types'][n]['vehicles'] = int(c)
        cfg['model']['real_world_matching_cfg']['num_vehicles'] = L
        if cfg['exec_type'] == 'eval':
            cfg['model']['num_agents'] = L
    if checkpoint:
        cfg['model']['optimizer_cfg']['checkpoint'] = checkpoint
        run = Path(checkpoint).parents[2].name if len(Path(checkpoint).parents) > 2 else Path(checkpoint).stem
        tags = re.findall(r'_(k\d{3}|mix[0-9p]+(?:-[0-9p]+)*)(?=_)', run)   # the policy's own fleet, else its run id
        name += '_from-' + ('-'.join(tags) if tags else run.rsplit('_', 1)[-1])
    src = Path(config_path)
    out = (src.parent if src.parent.name == 'generated' else src.parent / 'generated') / f'{name}.yaml'
    body = yaml.safe_dump(cfg, sort_keys=False)
    if out.exists() and out.read_text().split('\n', 2)[-1] == body:   # the same settings: keep the file (and its date)
        return out
    flags = ([f'--fleet_ratio {k:g}'] if k is not None else []) + \
            (['--fleet_mix ' + ' '.join(f'{x:g}' for x in mix)] if mix else []) + \
            ([f'--checkpoint {checkpoint}'] if checkpoint else [])
    if out.exists():
        print(f'note: {out} is rewritten with other settings')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f'# Generated by adapters/mel_simulator.py on {date.today()} from {src.as_posix()}\n'
                   f'# with {" ".join(flags)}. Regenerate rather than edit.\n' + body)
    return out


# Xun Li let Claude modify (2026-12-18): new function, every run keeps the config it used and the command.
def keep_run_config(cfg, config_path, command, evaluating, started=None):
    """<results folder>/config.yaml: the config file the run used, with the command that started it on top. The
    folder is <logdir or eval_logdir>/<config name>_<run_id>, as safe_mf/main.py names it; without a run_id main.py
    adds its start time, so the newest such folder made since `started` is used (call after the run)."""
    logdir = cfg.get('eval_logdir' if evaluating else 'logdir')
    if not logdir:
        return None
    root, stem = Path(logdir.split('/')[-1]), Path(config_path).stem
    if cfg.get('run_id') is not None:
        run_dir = root / f"{stem}_{cfg['run_id']}"
    else:
        found = [p for p in root.glob(f'{stem}_*') if started is not None and p.is_dir() and p.stat().st_mtime >= started]
        if not found:
            return None
        run_dir = max(found, key=lambda p: p.stat().st_mtime)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'config.yaml').write_text(f'# Run by: python {command}\n# Config file: {Path(config_path).as_posix()}\n'
                                         + Path(config_path).read_text())
    return run_dir / 'config.yaml'


def main():
    ap = argparse.ArgumentParser(description='Run a training or evaluation config, replaying real dates.')
    ap.add_argument('--config', required=True, help='a training (exec_type: train) or evaluation (exec_type: eval) config')
    ap.add_argument('--dates', nargs='*', default=None, help='dates (YYYY-MM-DD) the days take in turn (default: random order)')
    ap.add_argument('--seed', type=int, default=0, help='seed of the date order and request counts')
    # Xun Li let Claude modify (2026-12-18): --fleet_ratio, --fleet_mix and --checkpoint (see the docstring); without them
    # nothing changes.
    ap.add_argument('--fleet_ratio', type=float, default=None,
                    help='fleet configs: fleet size L = k x fleet.peak_requests (vehicles per peak-step request), mix kept')
    ap.add_argument('--fleet_mix', type=float, nargs='+', default=None,
                    help='fleet configs: share of each type, in fleet.types order, > 0 and summing to 1')
    ap.add_argument('--checkpoint', default=None, help="the trained policy an evaluation uses instead of the config's")
    # Xun Li let Claude modify (2026-12-18): --write_config, only write the generated config.
    ap.add_argument('--write_config', action='store_true',
                    help='only write the config of --fleet_ratio / --fleet_mix / --checkpoint to generated/, do not run')
    args = ap.parse_args()
    command = ' '.join(['adapters/mel_simulator.py'] + sys.argv[1:])  # Xun Li let Claude modify (2026-12-18): for config.yaml
    cfg = yaml.safe_load(open(args.config))
    folder = Path(cfg['model']['input_data_path'])
    evaluating = cfg['exec_type'] == 'eval'
    config_path = args.config  # Xun Li let Claude modify (2026-12-18): the config main.py runs
    if args.fleet_ratio is not None or args.fleet_mix or args.checkpoint:
        config_path = str(fleet_ratio_config(cfg, folder, args.fleet_ratio, args.fleet_mix, args.checkpoint, args.config))
        print(f"config {config_path}: {cfg['model']['real_world_matching_cfg']['num_vehicles']} vehicles"
              + (f", types {({n: t['vehicles'] for n, t in cfg['fleet']['types'].items()})}" if cfg.get('fleet') else ''))
    elif args.write_config:
        raise SystemExit('--write_config needs --fleet_ratio, --fleet_mix or --checkpoint')
    if args.write_config:   # Xun Li let Claude modify (2026-12-18): written, not run
        return

    marl.REQUEST_ROWS = MelRequestSimulator.load(folder, args.dates, args.seed, keep=evaluating)
    sim.GlobalRequestSimulator = MelRequestSimulator
    # Xun Li let Claude modify (2026-12-16): a config with a fleet: section trains or evaluates the three-population fleet.
    if cfg.get('fleet'):
        rw = cfg['model']['real_world_matching_cfg']
        MelFleetModel(cfg['fleet'], rw['num_vehicles'], rw['num_rounds'])
        envmod.FLEET = MelFleetModel.current
        gd.MFPolicy = MelFleetPolicy
        # torch.save pickles the policy by its class's module; runpy replaces __main__, so name this file mel_simulator
        sys.modules.setdefault('mel_simulator', sys.modules[__name__])
        MelFleetPolicy.__module__ = 'mel_simulator'
        if not evaluating:
            # Xun Li let Claude modify (2026-12-18): the training matching by HiGHS (the same problem, faster), in vehicles.
            envmod.OptimalTransport = MelOptimalTransport
            MelOptimalTransport.scale = rw['num_vehicles']
        if evaluating:
            sim.GlobalVehicleSimulator = MelVehicleSimulator
            envmod.GlobalMatchingProcess = MelMatchingProcess
            sim.PAIR_FILTER = fleet_pairs                # a scooter is not matched to a trip beyond its battery
    # Xun Li let Claude modify (2026-12-18): config_path (the --fleet_ratio / --checkpoint config) instead of args.config;
    # the run's results folder keeps the config it used and the command (before the run when its name is known).
    started = time.time()
    kept = keep_run_config(cfg, config_path, command, evaluating) if cfg.get('run_id') is not None else None
    sys.argv = ['safe_mf/main.py', '--config', config_path]
    runpy.run_path('safe_mf/main.py', run_name='__main__')
    kept = kept or keep_run_config(cfg, config_path, command, evaluating, started)
    if kept:
        print(f'config kept in {kept}')

    if evaluating:
        results = Path(cfg['eval_logdir'].split('/')[-1]) / f"{Path(config_path).stem}_{cfg['run_id']}" / folder.parent.name / folder.name
        # Xun Li let Claude modify (2026-12-16): k kept for fleet<k>.npz as well.
        k = max(int(p.stem[len('requests'):]) for p in results.glob('requests*.npy'))
        MelRequestSimulator.save(results, k)
        if cfg.get('fleet'):
            MelFleetModel.current.save(results, k)
    else:
        print(f'{MelRequestSimulator.calls} request steps on {len(MelRequestSimulator.days)} replayed training dates')


if __name__ == '__main__':
    main()
