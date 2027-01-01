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
import csv  # Xun Li let Claude modify (2026-12-19): to read a type's charging sites
import re  # Xun Li let Claude modify (2026-12-18): for --checkpoint (the policy's fleet ratio in its run name)
import runpy
import sys
import time  # Xun Li let Claude modify (2026-12-18): to find a run folder named by its start time
from datetime import date  # Xun Li let Claude modify (2026-12-18): the date in a generated config's header
from pathlib import Path
from types import SimpleNamespace  # Xun Li let Claude modify (2027-01-01): the result of a training matching

import numpy as np
import torch
import torch.nn as nn
import yaml
from scipy.spatial.distance import cdist

import safe_mf.alg.safe_mf_marl as marl
import safe_mf.envs.vehicle_repositioning_simultaneous as envmod
import safe_mf.models.gradient_descent as gd
import safe_mf.models.matching_simulators as sim
from safe_mf.models.policy import MFPolicy
# Xun Li let Claude modify (2026-12-21): normalize_distributions and js_divergence no longer imported (JS left the score).
# Xun Li let Claude modify (2026-12-29): the matching and the dataset
from adapters.mel_matching import MelMatchingProcess, MelOptimalTransport
from adapters.mel_pooling import Rules, group_table  # Xun Li let Claude modify (2026-12-29): pooling
from adapters.mel_riders import open_dataset, read_meta

# Xun Li let Claude modify (2026-12-21): the countdown of a stranded vehicle: never back in service in the window.
STRANDED_WAIT = 10 ** 9


class MelRequestSimulator(sim.GlobalRequestSimulator):
    """GlobalRequestSimulator whose requests come from real dates (days.npz) instead of draws from rho."""

    @classmethod
    def load(cls, folder, dates=None, seed=0, keep=False):
        """Opens the dataset of a config's input folder; keep=True keeps each request's record for save().
        Returns the most requests a step can get."""
        # Xun Li let Claude modify (2026-12-29): the dataset is read in mel_riders.py only
        cls.rng = np.random.default_rng(seed)
        cls.data = open_dataset(folder, cls.rng)
        cls.T, cls.first_step = cls.data.T, 0               # the window's steps; the window's first step
        known = list(cls.data.dates)
        cls.order = np.array([known.index(d) for d in dates]) if dates else cls.rng.permutation(len(known))
        cls.keep, cls.calls, cls.days, cls.records = keep, 0, [], []
        return cls.data.most_riders(cls.order)

    def init_requests(self, rho):
        cls = MelRequestSimulator
        day, t = divmod(cls.calls, cls.T)
        cls.calls += 1
        if t == 0:   # Xun Li let Claude modify (2026-12-29): a new day: the next date and its riders
            cls.days.append(int(cls.order[day % len(cls.order)]))
            cls.today = cls.data.riders_of_date(cls.days[-1])
        t = cls.first_step + t                          # Xun Li let Claude modify (2026-12-19): step in the data
        # Xun Li let Claude modify (2026-12-29): the riders of this step
        riders = {name: column[cls.today['step'] == t] for name, column in cls.today.items()}
        if cls.keep:
            cls.records.append(riders['row'])
        x, y = riders['origin'].T
        request_round = riders['minute'] * self.num_rounds // cls.data.step_min
        self.num_requests = len(x)
        self.pending = np.ones(self.num_requests, dtype=bool)
        self.requests = np.column_stack((np.arange(self.num_requests), request_round, x, y))
        self.matched = np.column_stack((np.zeros(self.num_requests), request_round, -1 * np.ones(self.num_requests), x, y))
        # Xun Li let Claude modify (2026-12-16, 2026-12-29): each request's own destination, by id, for the matching.
        MelMatchingProcess.dest = riders.get('dest')
        # Xun Li let Claude modify (2026-12-29): pooling: a rider waits in the list until 10 minutes after asking, not 5.
        if MelMatchingProcess.types:
            self.waiting_rounds = int(MelMatchingProcess.types[0].longest_wait) + 1

    @classmethod
    def save(cls, folder, k):
        """request_records<k>.npz next to requests<k>.npy (an evaluation's (runs, T, rows, 5) requests)."""
        req = np.load(folder / f'requests{k}.npy')
        runs, T, rows = req.shape[:3]
        if len(cls.records) != runs * T:
            raise SystemExit(f'{len(cls.records)} request simulators for {runs} runs x {T} steps')
        record = np.full((runs, T, rows), -1)
        origin = cls.data.average_riders()['origin']   # Xun Li let Claude modify (2026-12-29): through the dataset class
        for i, rec in enumerate(cls.records):
            r, t = divmod(i, T)
            record[r, t, :len(rec)] = rec
            if not np.allclose(req[r, t, :len(rec), 3], origin[rec, 0]):
                raise SystemExit(f'run {r} step {t}: the saved requests are not those of the records')
        np.savez_compressed(folder / f'request_records{k}.npz', record=record, dates=cls.data.dates[cls.days])
        print(f'saved {folder / f"request_records{k}.npz"}: {sum(map(len, cls.records)):,} requests, {runs} runs')


# Xun Li let Claude modify (2026-12-16): new classes, the fleet training model (docs/heterogeneous_fleet_design.html).
class MelFleetModel:
    """Training model of the three-population fleet, without pooling (one rider per trip). Called by the hook line at
    the top of VehicleRepositioningSimultaneous.step in training; reuses the paper's helpers once per population layer
    (_step_probabilistic, the OD move, the optimal-transport matching).

    Layers (Xun Li let Claude modify (2026-12-18)): one per type, or one per battery band b of a type with a
    battery (band b: band_edges_km[b] to [b + 1] km). mu[l] (1, cells) is the share of the type's fleet in service on
    layer l; swap[k][w-1]
    the share w steps before the end of its swap (at a station). One step:
      the policy gives every layer's representative points a move a, a go-swap probability and a reposition
      probability; a move is a fraction of the type's maximum distance (r_k * a / max(1, |a|)); who goes to charge:
      the rule (charging: rule, at or below rule_band) or the policy's go-swap (charging: policy) (no trip or move
      check any more, Xun Li let Claude modify (2026-12-21));
      matching: the paper's optimal transport of all types' available vehicles (times trips_per_step) to the demand;
      each cell's matched share applies to every type in the cell;
      moves: repositioned mass spreads from the moved points, matched mass follows the OD matrix, idle mass gets the
      noise; a battery band drops by the km driven (bands_after_drive); swaps and charges count down; go-charge is
      decided each step (bands_after_charge_step);
      reward: SR - lambda_E E + lambda_S beta_S + lambda_B beta_B, SR = riders served / riders over the window, added
      step by step, E = 1 - km with a rider / all km over the window, subtracted at its last step
      (Xun Li let Claude modify (2026-12-21); was 1/2 (riders served / riders of the step + 1 + barriers));
      with the seat-coverage barrier beta_S (one seat per vehicle without pooling) and the battery barrier beta_B on
      phi, the share of the fleet stranded (Xun Li let Claude modify (2026-12-21); was: at the reserve band). As in
      the paper, the matching result is held fixed in the gradient."""

    current = None

    def __init__(self, cfg, num_vehicles, num_rounds=20):
        R = MelRequestSimulator
        # Xun Li let Claude modify (2026-12-29): data: the dataset class; average: its table of mean riders
        data, average = R.data, R.data.average_riders()
        self.names = list(cfg['types'])
        self.read_turn_settings(cfg)                     # Xun Li let Claude modify (2027-01-01)
        t = [cfg['types'][n] for n in self.names]
        self.L = np.array([x['vehicles'] for x in t], float)
        if self.L.sum() != num_vehicles:
            raise SystemExit(f'fleet.types has {self.L.sum():.0f} vehicles, real_world_matching_cfg.num_vehicles is {num_vehicles}')
        self.share = self.L / self.L.sum()                               # L_k / L
        # Xun Li let Claude modify (2026-12-18): the data's demand is requests / its L; x this gives requests / this
        # fleet's L (--fleet_ratio). 1 when the fleet is the data's, so nothing changes without the flag.
        self.demand_scale = data.fleet_L / self.L.sum()
        self.v0 = np.array([x['speed_empty'] for x in t], float)         # km/h
        self.range = np.array([x.get('range_km', 0) for x in t], float)  # km; 0 = battery not tracked
        # Xun Li let Claude modify (2026-12-18): charging for every type with a battery. charge: {kwh, kw} plugs in
        # up to charge_to; no charge: swaps (back full). charging: rule = the simulator sends a vehicle at its rule band;
        # charging: policy = the policy's go-swap does. battery: false turns batteries off.
        charge_specs = [x.get('charge') or {} for x in t]
        self.full_charge_hours = np.array([spec.get('kwh', 0) / spec.get('kw', 1) for spec in charge_specs], float)   # 0 = swap
        self.charge_at, self.charge_to = cfg.get('charge_at', 0.2), cfg.get('charge_to', 0.8)
        self.threshold_width = cfg.get('threshold_width', 0.03)   # Xun Li let Claude modify (2026-12-21): tau
        # Xun Li let Claude modify (2026-12-22): the softmax over stay, reposition and go-charge: the reposition share
        # it starts at.
        self.reposition_start = cfg.get('reposition_start', 0.15)
        # Xun Li let Claude modify (2026-12-23): the training matched share is kept at most 1 - idle_floor (training
        # only; 0 = off).
        self.idle_floor = cfg.get('idle_floor', 0.0)
        self.charging = cfg.get('charging', 'policy')   # Xun Li let Claude modify (2026-12-21): no reserve_km
        if self.charging not in ('rule', 'policy'):
            raise SystemExit(f"fleet.charging is {self.charging!r}: use rule or policy")
        self.policy_charges = self.charging == 'policy'
        self.battery = cfg.get('battery', True)
        # Xun Li let Claude modify (2026-12-24): test switch, the most steps a trip holds its vehicle (None: no limit)
        self.max_trip_steps = cfg.get('max_trip_steps')
        # Xun Li let Claude modify (2026-12-31): test switch, the policy decides again for a vehicle after its trip (54)
        self.reposition_after_trip = cfg.get('reposition_after_trip', False)
        self.B, self.tau_s, self.trips = cfg.get('battery_layers', 6), cfg.get('swap_steps', 1), cfg.get('trips_per_step', 1)
        # Xun Li let Claude modify (2026-12-18): bands per type.
        self.num_bands = np.array([x.get('battery_layers', self.B) for x in t], int)
        cov, res = cfg.get('coverage', {}), cfg.get('battery_reserve', {})
        self.kappa, self.eta, self.margin = cov.get('kappa', 1.0), cov.get('eta', 0.25), cov.get('margin', 0.05)
        self.lam_S, self.eps, self.lam_B = cov.get('weight', 1.0), res.get('epsilon', 0.05), res.get('weight', 1.0)
        self.lam_E = cfg.get('objective', {}).get('lambda_E', 0.5)   # Xun Li let Claude modify (2026-12-21): E's weight
        G, self.side_km, self.step_h = data.grid, data.side / 1000, data.step_min / 60
        self.G, n = G, G * G
        self.pickup_km = self.side_km / G   # Xun Li let Claude modify (2026-12-18, 2026-12-21): training pickup, for E
        self.reach = self.v0 * self.step_h / self.side_km                # r_k: maximum move in one step, share of the side
        if cfg.get('reach_km'):   # Xun Li let Claude modify (2026-12-24): test switch, every type moves up to reach_km
            self.reach = np.full(len(self.v0), cfg['reach_km'] / self.side_km)
        # Xun Li let Claude modify (2026-12-26): training only: (1 - lambda_F) SR + lambda_F fairness + the barriers.
        # Fairness: Group DRO (Sagawa et al., ICLR 2020) on the SR of the 11 areas (IRSD deciles, no decile).
        self.lam_F = cfg.get('objective', {}).get('lambda_F', 0.0)
        if self.lam_F:
            self.area_weights = torch.ones(11) / 11                      # equal at the start, kept between epochs
            self.weight_step = cfg['objective'].get('weight_step', 1.0)  # eta: how fast the weights change
            # Xun Li let Claude modify (2026-12-26): penalty on every area with an SR below min_sr (0: off)
            self.min_sr = cfg['objective'].get('min_sr', 0.0)                   # x
            self.penalty_weight = cfg['objective'].get('penalty_weight', 10.0)  # beta
            area = np.nan_to_num(average['decile'], nan=11).astype(int) - 1   # Xun Li let Claude modify (2026-12-29)
            self.area_riders = np.zeros((data.T, n, 11))                 # mean riders per step, cell and area
            np.add.at(self.area_riders, (average['step'], self.cell_of(average['origin']), area), average['riders'])
        self.tracked = [k for k in range(len(self.names)) if self.battery and self.range[k] > 0]
        # Xun Li let Claude modify (2026-12-18): band edges per type (battery_edges_km, else equal bands).
        self.band_edges_km = {}
        for k in self.tracked:
            edges = np.array(t[k].get('battery_edges_km') or np.linspace(0, self.range[k], self.num_bands[k] + 1), float)
            if len(edges) < 3 or edges[0] != 0 or abs(edges[-1] - self.range[k]) > 1e-6 or np.any(np.diff(edges) <= 0):
                raise SystemExit(f'fleet.types.{self.names[k]}.battery_edges_km must go up from 0 to range_km '
                                 f'({self.range[k]:g}) with at least 2 bands: {edges.tolist()}')
            self.band_edges_km[k], self.num_bands[k] = edges, len(edges) - 1
        # Xun Li let Claude modify (2026-12-18): bands per type.
        self.layers = [(k, b) for k in range(len(self.names))
                       for b in (range(self.num_bands[k]) if k in self.tracked else [None])]
        # Xun Li let Claude modify (2027-01-01): for the methods that work on one type: its layers, band 0 first
        self.layers_of = [[i for i, (layer_type, _) in enumerate(self.layers) if layer_type == k]
                          for k in range(len(self.names))]
        self.mu_dim = len(self.layers) * n
        # Xun Li let Claude modify (2026-12-29)
        lm = ~average['first_mile']                                      # stations: the origin of every last-mile record
        station_xy = average['origin'][lm]
        if not lm.any():   # Xun Li let Claude modify (2026-12-25): first mile only, the stations are the trip ends
            station_xy = average['dest']
        rail = np.unique(np.round(np.vstack((station_xy, data.more_stations)), 6), axis=0)
        c = (np.arange(G) + 0.5) / G
        centres = np.array([(a, b) for a in c for b in c])               # cell index = x_idx * G + y_idx
        self.cell_km = torch.tensor(cdist(centres, centres) * self.side_km, dtype=torch.float32)
        # Xun Li let Claude modify (2026-12-23): the 8 destination tables removed (the move is x, y).
        # Xun Li let Claude modify (2026-12-19): each type's sites (charge_sites CSV, else the rail stations) and, per
        # cell, its nearest site: position, km, the whole trip there (to_nearest_site), one step towards it (one_step_*).
        self.to_nearest_site, self.nearest_site_km_t, self.nearest_site_xy, self.nearest_site_km = {}, {}, {}, {}
        self.one_step_to_site, self.one_step_km, self.charge_share_of_step = {}, {}, {}
        to_cell = lambda xy: np.clip((xy[:, 0] * G).astype(int), 0, G - 1) * G + np.clip((xy[:, 1] * G).astype(int), 0, G - 1)
        # Xun Li let Claude modify (2026-12-26): first mile only, for the training: the cells with a station and the
        # station's position (two stations in a cell: the one with more riders).
        self.station_cell = []
        if not lm.any():
            ends = np.round(station_xy, 6)                               # Xun Li let Claude modify (2026-12-29)
            stations, which = np.unique(ends, axis=0, return_inverse=True)
            riders = np.bincount(which.ravel(), average['riders'])
            stations = stations[np.argsort(-riders)]                     # most riders first
            self.station_cell, first = np.unique(to_cell(stations), return_index=True)
            self.station_xy = torch.tensor(stations[first], dtype=torch.float32)
        for k in range(len(self.names)):
            sites = rail
            if t[k].get('charge_sites'):
                with open(t[k]['charge_sites'], encoding='utf-8') as site_file:
                    rows = list(csv.DictReader(line for line in site_file if not line.startswith('#')))
                # Xun Li let Claude modify (2026-12-29)
                sites = data.to_square(*np.array([(float(row['x']), float(row['y'])) for row in rows]).T)
            dist_to_sites = cdist(centres, sites)
            nearest_xy, nearest_km = sites[dist_to_sites.argmin(1)], dist_to_sites.min(1) * self.side_km
            self.to_nearest_site[k] = torch.zeros(n, n)
            self.to_nearest_site[k][np.arange(n), to_cell(nearest_xy)] = 1.0   # cell z -> its nearest site's cell
            self.nearest_site_km_t[k] = torch.tensor(nearest_km, dtype=torch.float32)
            self.nearest_site_xy[k], self.nearest_site_km[k] = nearest_xy, nearest_km
            step_km = self.v0[k] * self.step_h
            one_step_xy = centres + (nearest_xy - centres) * np.minimum(1.0, step_km / np.maximum(nearest_km, 1e-9))[:, None]
            self.one_step_to_site[k] = torch.zeros(n, n)
            self.one_step_to_site[k][np.arange(n), to_cell(one_step_xy)] = 1.0
            self.one_step_km[k], self.charge_share_of_step[k] = (np.minimum(nearest_km, step_km),   # 0: not arrived
                                                                 np.clip(1 - nearest_km / step_km, 0, 1))
        # Xun Li let Claude modify (2026-12-18): per type and cell: rule_band (charging: rule sends at or below it),
        # band_level (policy input), countdown (drive + charge or swap steps - 1) and back_band (the band after a charge
        # or swap). (Xun Li let Claude modify (2026-12-21): b_min, the safety band, removed.)
        self.rule_band, self.band_level, self.countdown, self.back_band = {}, {}, {}, {}
        self.band_mid_share = {}                          # Xun Li let Claude modify (2026-12-21): band middle / range
        for k in self.tracked:
            edges, range_km, num_bands = self.band_edges_km[k], self.range[k], self.num_bands[k]
            nearest_km = self.nearest_site_km[k]                # Xun Li let Claude modify (2026-12-19): per type
            band_low_km, band_mid_km = edges[:-1], (edges[:-1] + edges[1:]) / 2
            self.band_mid_share[k] = band_mid_km / range_km     # Xun Li let Claude modify (2026-12-21)
            # Xun Li let Claude modify (2026-12-21): the rule sends at charge_at x range (no reserve_km).
            rule_band = np.searchsorted(band_low_km, self.charge_at * range_km - 1e-9) - 1
            self.rule_band[k] = np.full(len(nearest_km), rule_band)
            self.band_level[k] = (band_mid_km - band_mid_km[0]) / (band_mid_km[-1] - band_mid_km[0])
            drive_steps = np.ceil(nearest_km / (self.v0[k] * self.step_h)).astype(int)
            if self.full_charge_hours[k] > 0:                   # plug in
                charge_hours = np.clip(self.charge_to - band_mid_km / range_km, 0, None) * self.full_charge_hours[k]
                self.countdown[k] = (drive_steps[None, :]
                                     + np.ceil(charge_hours / self.step_h - 1e-9).astype(int)[:, None] - 1)
                self.back_band[k] = int(np.searchsorted(band_low_km, self.charge_to * range_km + 1e-9, side='right')) - 1
            else:                                               # swap
                self.countdown[k] = np.repeat(drive_steps[None, :] + self.tau_s - 1, num_bands, 0)
                self.back_band[k] = num_bands - 1
        # Xun Li let Claude modify (2026-12-16): for the fleet evaluation: loaded speed, each cell's nearest station
        # point, the matching rounds (busy time is counted in rounds) and the log.
        self.v1 = np.array([x.get('speed_loaded', x['speed_empty']) for x in t], float)   # km/h with riders
        # Xun Li let Claude modify (2026-12-26): training, late trips: a trip of m minutes, asked at any moment of its
        # step, misses m / step_min step starts on average (1.3: 70% miss 1, 30% miss 2). late_share[k][s]: the share
        # of type k's trips from cell to cell that misses s. max_trip_steps: 1 = every trip ends within its step.
        missed = [(self.pickup_km / v0 + self.cell_km / v1) / self.step_h for v0, v1 in zip(self.v0, self.v1)]
        if self.max_trip_steps:
            missed = [torch.clamp(m, max=self.max_trip_steps - 1) for m in missed]
        most = int(np.ceil(max(float(m.max()) for m in missed)))
        self.late_share = [torch.stack([torch.clamp(1 - (m - s).abs(), min=0) for s in range(most + 1)]) for m in missed]
        self.missed_starts = [len(share) for share in self.late_share]   # Xun Li let Claude modify (2026-12-29)
        # Xun Li let Claude modify (2026-12-18): the battery after a charge or swap.
        self.km_after_charge = np.where(self.full_charge_hours > 0, self.charge_to, 1.0) * self.range
        # Xun Li let Claude modify (2026-12-19): go-charge decided each step (plug-in types, charging: policy): drive
        # towards the nearest site, charge for the rest of the step, decide again next step.
        self.charge_each_step = [k for k in self.tracked if self.policy_charges and self.full_charge_hours[k] > 0]
        self.charge_km_per_step = np.where(self.full_charge_hours > 0, self.range * self.step_h
                                           / np.where(self.full_charge_hours > 0, self.full_charge_hours, 1), 0)
        self.charge_band_weights = {(k, b): self.bands_after_charge_step(k, b)
                                    for k in self.charge_each_step for b in range(self.num_bands[k])}
        # Xun Li let Claude modify (2026-12-19): policy groups (policy_groups: shares of the range, snapped to band
        # edges); the bands of a group share one policy row, whose input is the group's middle as a share of the range.
        group_shares = cfg.get('policy_groups')
        self.band_group, self.group_level, self.group_edges_km = {}, {}, {}
        for k in self.tracked:
            edges = self.band_edges_km[k]
            if group_shares:
                group_edges = np.unique(edges[np.searchsorted(edges, np.asarray(group_shares, float) * self.range[k] + 1e-9,
                                                              side='right') - 1])
                group_edges = np.unique(np.r_[0.0, group_edges, edges[-1]])
                self.band_group[k] = np.searchsorted(group_edges, edges[:-1], side='right') - 1
                self.group_level[k] = (group_edges[:-1] + group_edges[1:]) / 2 / self.range[k]
                self.group_edges_km[k] = group_edges
            else:
                self.band_group[k], self.group_level[k], self.group_edges_km[k] = (np.arange(self.num_bands[k]),
                                                                                   self.band_level[k], edges)
        self.groups = [(k, group) for k in range(len(self.names))
                       for group in (range(len(self.group_level[k])) if k in self.tracked else [None])]
        # Xun Li let Claude modify (2026-12-19): time_window ['HH:MM', 'HH:MM'], the steps simulated (default: the
        # whole day); init_battery [low, high], the start battery as shares of the range (default: full).
        window = cfg.get('time_window')
        to_minutes = lambda clock: int(str(clock).split(':')[0]) * 60 + int(str(clock).split(':')[1])
        self.first_step, self.num_steps = 0, data.T
        if window:   # Xun Li let Claude modify (2026-12-29)
            first_step, end_step = ((to_minutes(window[0]) - data.start_min) / data.step_min,
                                    (to_minutes(window[1]) - data.start_min) / data.step_min)
            if first_step != int(first_step) or end_step != int(end_step) or not 0 <= first_step < end_step <= data.T:
                raise SystemExit(f'fleet.time_window {window}: on the {data.step_min}-min grid inside the data\'s '
                                 f'window, from {data.start_min // 60:02d}:{data.start_min % 60:02d} for {data.T} steps')
            self.first_step, self.num_steps = int(first_step), int(end_step - first_step)
            R.first_step, R.T = self.first_step, self.num_steps   # the request replay uses the window
        low, high = cfg.get('init_battery') or (1.0, 1.0)
        if not 0 <= low <= high <= 1:
            raise SystemExit(f'fleet.init_battery {[low, high]}: 0 <= low <= high <= 1 (shares of the range)')
        self.init_battery, self.init_band_share = (low, high), {}
        for k in self.tracked:
            edges_share = self.band_edges_km[k] / self.range[k]
            if high > low:
                band_share = np.clip(np.minimum(edges_share[1:], high) - np.maximum(edges_share[:-1], low), 0, None) / (high - low)
            else:
                band_share = np.zeros(self.num_bands[k])
                band_share[min(int(np.searchsorted(edges_share, low, side='right')) - 1, self.num_bands[k] - 1)] = 1.0
            self.init_band_share[k] = band_share
        self.group_index = {(k, b): self.groups.index((k, None if b is None else int(self.band_group[k][b])))
                            for k, b in self.layers}
        self.num_rounds, self.round_min = num_rounds, data.step_min / num_rounds
        self.log = []
        # Xun Li let Claude modify (2026-12-29): pooling: enabled: true gives the two matchings the settings of each
        # type; the other keys of pooling: replace the 10, 10 and 5 minutes of Rules.
        pooling = dict(cfg.get('pooling') or {})
        self.pooling, self.stops = pooling.pop('enabled', False), []
        if self.pooling:
            if not average['first_mile'].all() or self.round_min != 1 or (self.v0 != self.v1).any():
                raise SystemExit('fleet.pooling needs first-mile riders only, matching rounds of 1 minute and the same '
                                 'speed with and without riders')
            MelMatchingProcess.types = [Rules(x['seats'], x['speed_empty'] / 60, x.get('least_riders', 1), **pooling)
                                        for x in t]
            MelOptimalTransport.types = MelMatchingProcess.types
        MelFleetModel.current = self

    # Xun Li let Claude modify (2026-12-29): new method, the average groups for the training with pooling.
    def make_trips(self):
        """Makes the table of the possible trips (mel_pooling.group_table) from the riders of all training dates, once
        before the first epoch, and adds per vehicle type what train_step needs."""
        if self.trips != 1 or self.max_trip_steps:
            raise SystemExit('fleet.pooling: the training needs trips_per_step: 1 and no max_trip_steps')
        stations, self.trip_table = group_table(MelRequestSimulator.data, MelMatchingProcess.types, self.cell_of,
                                                self.L.sum())
        number = lambda values: torch.tensor(values, dtype=torch.float32)
        station_cell, types = self.cell_of(stations), range(len(self.names))
        for trips in self.trip_table:
            count = len(trips['type'])
            end = np.zeros((count, self.G * self.G))                     # 1 for the cell of the trip's station s
            end[np.arange(count), station_cell[trips['station']]] = 1
            trips['of_type'] = [np.flatnonzero(trips['type'] == k) for k in types]
            trips['end_cell'] = [number(end[own]) for own in trips['of_type']]
            # late^k_js(theta) of (44) and the cell of station s together: (theta, trips of type k, cells)
            trips['late_end'] = [number(trips['late'][own].T[:, :, None] * end[own]) for own in trips['of_type']]
            trips['riders_from'] = number(trips['riders'].toarray())     # a^k_jrs (20)
            # Xun Li let Claude modify (2027-01-01): the trips of each type alone, for match_conditional
            trips['alone'] = [dict({name: trips[name][own] for name in ('type', 'cell', 'station', 'groups', 'riders')},
                                   demand=trips['demand']) for own in trips['of_type']]
        self.missed_starts = [self.trip_table[0]['late'].shape[1]] * len(self.names)

    # Xun Li let Claude modify (2026-12-18): replaces split (equal bands only), the same result for equal bands.
    def bands_after_drive(self, k, b, drive_km, device):
        """Band b of type k, its mass spread evenly over the band, after driving drive_km (cells,): a list of
        (band, weight (1, cells)), the share of each cell's mass that lands on that band; band -1: below 0 km, stranded
        (Xun Li let Claude modify (2026-12-21); was counted in band 0)."""
        edges = self.band_edges_km[k]
        low_km, high_km = edges[b] - drive_km, edges[b + 1] - drive_km
        landed = []
        for band in range(b + 1):
            weight = ((np.minimum(high_km, edges[band + 1]) - np.maximum(low_km, edges[band]))
                      / (edges[b + 1] - edges[b]))
            weight = np.clip(weight, 0, None)
            if np.any(weight > 0):
                landed.append((band, torch.tensor(weight, dtype=torch.float32, device=device).reshape(1, -1)))
        # Xun Li let Claude modify (2026-12-21): the share below 0 km, stranded.
        ran_out = np.clip(np.minimum(high_km, 0) - low_km, 0, None) / (edges[b + 1] - edges[b])
        if np.any(ran_out > 0):
            landed.append((-1, torch.tensor(ran_out, dtype=torch.float32, device=device).reshape(1, -1)))
        return landed

    # Xun Li let Claude modify (2027-01-01): new method, bands_after_drive for several bands with the same drive.
    def bands_after_same_drive(self, k, bands, drive_km, device):
        """bands_after_drive for all bands of a policy group at once: they have the same drive_km (cells,). Returns the
        bands they land on, the weights (bands, bands they land on, cells), and the share below 0 km (bands, cells)."""
        edges = self.band_edges_km[k]
        low_km, high_km = edges[bands][:, None] - drive_km, edges[bands + 1][:, None] - drive_km
        width_km = (edges[bands + 1] - edges[bands])[:, None]
        lowest = max(0, np.searchsorted(edges, low_km.min(), side='right') - 1)
        land_on = np.arange(lowest, bands.max() + 1)
        weights = np.clip(np.minimum(high_km[:, None], edges[land_on + 1][:, None])
                          - np.maximum(low_km[:, None], edges[land_on][:, None]), 0, None) / width_km[:, None]
        ran_out = np.clip(np.minimum(high_km, 0) - low_km, 0, None) / width_km
        as_tensor = lambda values: torch.tensor(values, dtype=torch.float32, device=device)
        return torch.as_tensor(land_on, device=device), as_tensor(weights), as_tensor(ran_out)

    # Xun Li let Claude modify (2026-12-19): new method, the bands after one go-charge step (Section 4e).
    def bands_after_charge_step(self, k, b):
        """Band b of type k, its mass spread evenly over the band, after one go-charge step from each cell: + the km
        charged (up to charge_to x range), - the km driven. Returns (bands, weights (bands, cells)); a cell's weights
        sum to 1; band -1: below 0 km, stranded (Xun Li let Claude modify (2026-12-21); was counted in band 0)."""
        edges, cap_km = self.band_edges_km[k], self.charge_to * self.range[k]
        gained_km = (self.charge_km_per_step[k] * self.charge_share_of_step[k] if edges[b] < cap_km
                     else 0 * self.charge_share_of_step[k])
        net_km = gained_km - self.one_step_km[k]
        top_km = cap_km if edges[b] < cap_km else edges[b + 1]
        top_band = min(int(np.searchsorted(edges, top_km, side='right')) - 1, self.num_bands[k] - 1)   # holds the top
        low_km, high_km = edges[b] + net_km, edges[b + 1] + net_km
        bands, weights = [], []
        for band in range(top_band + 1):
            overlap = np.clip((high_km if band == top_band else np.minimum(high_km, edges[band + 1]))
                              - np.maximum(low_km, edges[band]), 0, None)
            if np.any(overlap > 0):
                bands.append(band)
                weights.append(overlap / (edges[b + 1] - edges[b]))
        ran_out = np.clip(np.minimum(high_km, 0) - low_km, 0, None)   # Xun Li let Claude modify (2026-12-21)
        if np.any(ran_out > 0):
            bands.append(-1)
            weights.append(ran_out / (edges[b + 1] - edges[b]))
        return np.array(bands), np.array(weights)

    # Xun Li let Claude modify (2026-12-18): faster spreading, the same math as env._step_probabilistic.
    # Xun Li let Claude modify (2027-01-01): was spread, one product per battery band; now one matrix for all bands.
    @staticmethod
    def landing_matrix(env, points):
        """Movement noise of the paper (env._step_probabilistic) as a matrix (from cell, to cell): the share of the
        vehicles of cell a that land in cell (column i, row j) when they go to points[a]: p0[a, i] * p1[a, j].
        masses (bands, cells) @ landing_matrix = where they are at the next step, all battery bands at once."""
        p0 = env._apply_truncated_cdf(points[:, 0:1])
        p1 = env._apply_truncated_cdf(points[:, 1:2])
        return (p0[:, :, None] * p1[:, None, :]).reshape(len(points), -1)

    # Xun Li let Claude modify (2026-12-23): arrive (the mass into the 8 destination cells) removed: the move is x, y.

    # Xun Li let Claude modify (2027-01-01): action_shares split into go_share (before the matching) and
    # reposition_share (after the matching); the formulas are the same.
    def go_share(self, model, k, t, level, can_charge):
        """Share with the action go charge/swap: sigmoid((limit - battery level) / threshold_width), limit = the type's
        threshold at window step t (learned, kept in [0, charge_to]), the level a share of the range; 0 where can_charge
        is False (also with charging: rule, whose rule sends first)."""
        with torch.no_grad():
            model.charge_threshold.clamp_(0.0, self.charge_to)
        go_logit = (model.charge_threshold[k, t] - level) / self.threshold_width
        go_logit = torch.where(torch.as_tensor(can_charge, device=go_logit.device), go_logit,
                               torch.full_like(go_logit, -torch.inf))
        return torch.sigmoid(go_logit)

    @staticmethod
    def reposition_share(answer):
        """Share of the vehicles without a trip that reposition, the others are idle: sigmoid(r - s), s = score of idle
        (answer[:, -2]), r = score of reposition (answer[:, -1], see MelFleetPolicy.forward)."""
        return torch.sigmoid(answer[:, -1] - answer[:, -2])

    def action_shares(self, policy, k, t, level, answer, can_charge):
        """Test: the shares of idle, go charge/swap and reposition of each vehicle; they sum to 1."""
        p_go, p_reposition = self.go_share(policy, k, t, level, can_charge), self.reposition_share(answer)
        return (1 - p_go) * (1 - p_reposition), p_go, (1 - p_go) * p_reposition

    # Xun Li let Claude modify (2026-12-23): new method, the move x, y as before the 8 destinations (2026-12-22).
    @staticmethod
    def move_of(actions):
        """The move x, y (actions[:, :2]) kept within the unit disk; times a type's reach, a share of the map side."""
        return actions[:, :2] / torch.clamp(actions[:, :2].norm(dim=1, keepdim=True), min=1.0)

    @staticmethod
    def barrier(x, flat):
        """flat (coverage): log(min(1, x)), and -10 where x <= 0, as the paper's code does for a violated constraint.
        Not flat (the battery; Xun Li let Claude modify (2026-12-21), was log(x) and -10): log x above 0.1, then the
        straight line log 0.1 + (x - 0.1) / 0.1, so fewer stranded always scores better, also past the limit."""
        if not flat:
            return torch.where(x > 0.1, torch.log(torch.clamp(x, min=0.1)), np.log(0.1) + (x - 0.1) / 0.1)
        x_safe = torch.clamp(x, min=1e-12)
        value = torch.log(torch.clamp(x_safe, max=1.0))
        return torch.where(x > 0, value, torch.full_like(value, -10.0))

    # Xun Li let Claude modify (2026-12-18): new method, what the policy sees of mu (charging: rule hides the battery).
    def mu_seen_by_policy(self, mus):
        """mu per layer as the policy sees it: all of it (charging: policy), or each type's total on its top band
        (charging: rule hides the battery)."""
        if self.policy_charges:
            return mus
        type_total = [sum(mass for (layer_type, _), mass in zip(self.layers, mus) if layer_type == k)
                      for k in range(len(self.names))]
        return [type_total[k] if b is None or b == self.num_bands[k] - 1 else 0 * mass
                for (k, b), mass in zip(self.layers, mus)]

    # Xun Li let Claude modify (2027-01-01): step 1 of docs/in_turn_code_plan.md. train_step was one long method; its
    # parts are now the methods below, for one vehicle type each. The results are the same. The methods for deciding
    # in turn that do not exist yet are empty: they only stop the program.
    def read_turn_settings(self, cfg):
        """The parameters of deciding in turn: fleet.in_turn and fleet.policy_model (docs/in_turn_code_plan.md). Without
        them everything is as before. The program stops at a value whose method is still empty."""
        before = dict(vehicle_type_order=self.names, matching_of_types='joint', types_decide_in_turn=False,
                      cells_decide_in_turn=False, cell_groups='fixed_pattern', demand_for_policy='average',
                      policy_model='shared')
        # Xun Li let Claude modify (2027-01-01): step 2, types in turn: these values work too, and any order of types
        new = dict(matching_of_types='conditional', types_decide_in_turn=True)
        asked = dict(cfg.get('in_turn') or {}, policy_model=cfg.get('policy_model', 'shared'))
        # Xun Li let Claude modify (2027-01-01): the word random: a new order of the types in every step. Alone: of all
        # types; in the list, as in [random, random, scooter]: of the types that are not in the list, in these places
        order = asked.get('vehicle_type_order', self.names)
        order = ['random'] * len(self.names) if order == 'random' else list(order)
        self.random_places = [place for place, name in enumerate(order) if name == 'random']
        not_in_list = [name for name in self.names if name not in order]
        if len(order) != len(self.names) or len(not_in_list) != len(self.random_places):
            raise SystemExit(f'fleet.in_turn: vehicle_type_order: {order} must have each of {self.names} one time, or '
                             f'the word random in its place')
        for place, name in zip(self.random_places, not_in_list):
            order[place] = name
        for name, value in asked.items():
            if name == 'vehicle_type_order':
                continue
            if name not in before or value not in (before[name], new.get(name, before[name])):
                raise SystemExit(f'fleet: {name}: {value} is not coded yet (docs/in_turn_code_plan.md)')
        self.turn = {**before, **asked}
        self.types_in_turn = any(self.turn[name] == value for name, value in new.items())
        if self.types_in_turn and not (cfg.get('pooling') or {}).get('enabled'):
            raise SystemExit('fleet.in_turn needs fleet.pooling: enabled: true')
        self.type_order = [self.names.index(name) for name in order]

    # Xun Li let Claude modify (2027-01-01): new method, the random order of the types
    def draw_type_order(self):
        """A new order of the types for one step: the types in the places with the word random change places, every order
        with the same chance; the other types keep their place. With a fixed order nothing changes."""
        if self.random_places:
            types = [self.type_order[place] for place in self.random_places]
            for place, drawn in zip(self.random_places, torch.randperm(len(types)).tolist()):
                self.type_order[place] = types[drawn]

    def train_step(self, env, policy, step, exploration, policy_optimization, train_matching_model):
        """One training step: go charge/swap, then the matching, then the decisions of each type (idle or reposition,
        and where to), then the reward. Returns the reward, or the masses per action if not policy_optimization."""
        if step == 0:
            self.start_day(env)
        # Xun Li let Claude modify (2026-12-18): x demand_scale, requests / this fleet's L (--fleet_ratio).
        demand = env.demand_matrix[step] * self.demand_scale             # (1, cells): requests / L
        types = range(len(self.names))
        self.draw_type_order()                           # Xun Li let Claude modify (2027-01-01): same for 1. and 2.
        # go charge/swap, before the matching
        in_service, to_charge = zip(*[self.go_charge(policy.of_type(k), k, step) for k in types])
        # (18) F^k_i = w^k * sum over b of (1 - pgo_(k,b,i)) * mu^k_(b,i)
        free = torch.cat([self.share[k] * sum(in_service[k]) for k in types])              # (types, cells)
        # 1. the matching
        match = self.match_types(env, step, free, demand)
        # 2. the decisions, type by type
        seen, new = self.mu, [torch.zeros_like(env.mu) for _ in self.layers]   # maps the policy sees, next maps
        reward, per_area, phi, masses = {}, {}, {}, {}
        for k in self.type_order:
            model = policy.of_type(k)
            remaining, trip_finished = self.after_matching(env, k, step, match, in_service[k], to_charge[k], new)
            if self.turn['cells_decide_in_turn']:
                self.cells_decide_in_turn(env, model, k, step, remaining, seen, new)
            else:
                riders = self.demand_seen_by_policy(k, demand, seen, new)
                decision = self.decide_cells(env, model, k, step, seen, riders, exploration)
                masses[k] = (*self.map_after_reposition(env, k, remaining, decision, new), trip_finished)
            seen = self.maps_seen_by_next_type(k, seen, new)
            reward[k], per_area[k] = self.reward_of_type(k, step, free, match)
            phi[k] = self.constraint_of_type(k)
        self.mu = new
        env.mu = sum(self.share[k] * m for (k, b), m in zip(self.layers, self.mu)) + \
            sum(self.share[k] * s for k in self.tracked for s in self.swap[k]) + \
            sum(self.share[k] * trips.sum((0, 1)).reshape(1, -1) for k, trips in enumerate(self.on_trip)) + \
            sum(self.share[k] * s for k, s in self.stranded.items())   # Xun Li let Claude modify (2026-12-21)
        lifted = self.total_reward(env, step, reward, per_area, phi, free, match)
        # Xun Li let Claude modify (2026-12-19): charging: sent to go-charge
        self.last['charging'] = sum(float(self.share[k] * sum(to_charge[k]).sum()) for k in self.charge_each_step)
        if policy_optimization:
            return lifted
        mu_mat = (free * match.matched).sum(0, keepdim=True)
        mu_rep, rep_next, idle_next, mat_next = (sum(self.share[k] * mass for k, mass in zip(masses, kind))
                                                 for kind in zip(*masses.values()))
        mu_idle = free.sum(0, keepdim=True) - mu_mat - mu_rep
        return None, None, None, mu_rep, mu_mat, mu_idle, rep_next, mat_next, idle_next, match.of_all_types, lifted

    def start_day(self, env):
        """Step 0: the vehicles and batteries of the morning, and the counters. Only moved from train_step."""
        dev, n, T = env.device, env.num_cells, env.demand_matrix.shape[0]
        # Xun Li let Claude modify (2026-12-16): the fixed tables follow the environment's device (cpu or mps).
        self.cell_km = self.cell_km.to(dev)
        # Xun Li let Claude modify (2026-12-26): late trips, per type (starts missed, layers, cells)
        self.late_share = [share.to(dev) for share in self.late_share]
        self.on_trip = [torch.zeros(starts, len(self.layers_of[k]), n, device=dev)
                        for k, starts in enumerate(self.missed_starts)]   # Xun Li let Claude modify (2026-12-29)
        # Xun Li let Claude modify (2026-12-19): the site tables and charge band weights too.
        for table in (self.to_nearest_site, self.nearest_site_km_t, self.one_step_to_site):
            table.update({k: v.to(dev) for k, v in table.items()})
        self.charge_band_weights = {key: (bands, torch.as_tensor(weights, dtype=torch.float32, device=dev))
                                    for key, (bands, weights) in self.charge_band_weights.items()}
        self.kernel = torch.ones(1, 1, 3, 3, device=dev)
        self.points = env.perturb_cell_centers(env.cell_centers)
        # Xun Li let Claude modify (2026-12-26): first-mile trips end at the station, so the vehicles of a station's
        # cell stand there, as in the evaluation (was: at a random point of the cell, as in the other cells).
        if len(self.station_cell):
            self.points[self.station_cell] = self.station_xy.to(dev)
        self.landing_from_start = self.landing_matrix(env, self.points)   # Xun Li let Claude modify (2027-01-01)
        # Xun Li let Claude modify (2026-12-18, 2026-12-19): per band, by init_battery (default: top band).
        self.mu = [env.mu.clone() if b is None else env.mu * float(self.init_band_share[k][b])
                   for k, b in self.layers]
        self.swap = {k: [torch.zeros_like(env.mu) for _ in range(max(1, self.countdown[k].max()))] for k in self.tracked}
        # Xun Li let Claude modify (2026-12-21): the window's riders, for SR.
        self.window_riders = float(env.demand_matrix.sum()) * self.demand_scale
        if self.pooling:   # Xun Li let Claude modify (2026-12-29): (30) sum over the steps, r, s of delta_rs
            self.window_riders = sum(self.trip_table[self.first_step + t]['demand'].sum() for t in range(T))
        # Xun Li let Claude modify (2026-12-21): the window's km by kind, for E.
        self.km_driven = dict(ride=0.0, pickup=0.0, reposition=0.0, charge=0.0)
        self.served_per_area = 0.0   # Xun Li let Claude modify (2026-12-26): for fairness
        # Xun Li let Claude modify (2026-12-21): stranded mass per type (battery ran out), for phi.
        self.stranded = {k: torch.zeros_like(env.mu) for k in self.tracked}

    def go_charge(self, model, k, step):
        """Type k before the matching. Returns, per battery band, the vehicles that enter the matching and those with
        the action go charge/swap: sent by the policy, or by the rule with charging: rule."""
        in_service, to_charge = [], []
        for i in self.layers_of[k]:
            b, mu = self.layers[i][1], self.mu[i]
            if b is None:                                # no battery
                go = torch.zeros((), device=mu.device)
            elif self.policy_charges:
                go = self.go_share(model, k, step, float(self.band_mid_share[k][b]), True)
            else:
                go = torch.tensor(b <= self.rule_band[k], dtype=torch.float32, device=mu.device).reshape(1, -1)
            in_service.append((1 - go) * mu)
            to_charge.append(go * mu)
        return in_service, to_charge

    def match_types(self, env, step, free, demand):
        """The matching of the vehicle types (fleet.in_turn.matching_of_types). free: F^k_i of (18)."""
        if self.turn['matching_of_types'] == 'joint':
            return self.match_joint(env, step, free, demand)
        return self.match_conditional(env, step, free, demand)

    def match_joint(self, env, step, free, demand):
        """All types in one matching. Returns matched: matched^k_i, share of the free vehicles (types, cells), and
        of_all_types: the same for all types together; with pooling also trips (the possible trips of the step), q and
        on_trips, without pooling pickup_shares, od and mean_trip_km."""
        # Xun Li let Claude modify (2026-12-29): the matching itself is in mel_matching.py
        if self.pooling:
            trips = self.trip_table[self.first_step + step]
            matched, q = env.mf_matching.match_trips(free, trips, self.idle_floor)   # (23)-(29)
            return self.vehicles_on_trips(free, trips, matched, q)
        # the paper's optimal transport, all types' available vehicles (trips per step each) to the demand
        supply = self.trips * free.sum(0, keepdim=True)
        matched, pickup_shares = env.mf_matching.match_step(supply, demand, self.idle_floor)
        # Xun Li let Claude modify (2026-12-26): a trip starts in the rider's cell (was: the vehicle's cell).
        od = pickup_shares @ env.origin_destination_matrix[step]
        return SimpleNamespace(matched=matched.expand(len(self.names), -1), of_all_types=matched,
                               pickup_shares=pickup_shares, od=od, mean_trip_km=(od * self.cell_km).sum(1))

    @staticmethod
    def vehicles_on_trips(free, trips, matched, q):
        """The result of a matching with pooling, for the joint and for the conditional matching."""
        # vehicles on each trip (k, j, s) = sum over i of F^k_i * matched^k_i * q^k_ijs, / vehicles of the fleet
        on_trips = (q * (free * matched)[trips['type']].T).sum(0)
        of_all_types = (free * matched).sum(0, keepdim=True) / torch.clamp(free.sum(0, keepdim=True), min=1e-12)
        return SimpleNamespace(matched=matched, of_all_types=of_all_types, trips=trips, q=q, on_trips=on_trips)

    # Xun Li let Claude modify (2027-01-01): step 2, change 1 of docs/in_turn_design.md (was empty)
    def match_conditional(self, env, step, free, demand):
        """Type by type in the order of the step, each with the riders who are left. Returns the same as match_joint.
        (23) for type k: choose x^k to maximize  sum over i, j in N(i), s of (2 * n^k_js - d_ij) * x^k_ijs
        (25) sum over i, j in N(i) of a^k_jrs * x^k_ijs <= delta^k_rs            for every start cell r and station s
        (25b) first type: delta^k_rs = delta_rs; every other type: delta^k_rs of the type before - its served^k_rs
              served^k_rs = sum over i, j in N(i) of F^k_i * matched^k_i * q^k_ijs * a^k_jrs"""
        trips = self.trip_table[self.first_step + step]
        matched, q = torch.zeros_like(free), free.new_zeros(env.num_cells, len(trips['type']))
        riders_left = trips['demand']                                                         # (25b), first type
        for k in self.type_order:
            own = trips['of_type'][k]
            if not len(own):                             # no possible trip for this type in this step
                continue
            matched_all, q_own = env.mf_matching.match_trips(free, trips['alone'][k], self.idle_floor, riders_left)
            matched[k], q[:, own] = matched_all[k], q_own
            on_trips = (q_own * (free[k] * matched[k]).detach().reshape(-1, 1)).sum(0).cpu().numpy()
            to_station = np.eye(riders_left.shape[1])[trips['station'][own]]                  # (trips, stations)
            served = trips['alone'][k]['riders'].T @ (on_trips.reshape(-1, 1) * to_station)   # served^k_rs
            riders_left = np.clip(riders_left - served, 0, None)                              # (25b)
        return self.vehicles_on_trips(free, trips, matched, q)

    def after_matching(self, env, k, step, match, in_service, to_charge, new):
        """Type k after the matching, before it repositions. Adds to new (next maps) the vehicles whose trip is finished
        and those with more battery. Returns remaining (the vehicles without a trip, per battery band) and the mass of
        the finished trips per cell."""
        matched = match.matched[k:k + 1]
        remaining = [(1 - matched) * mass for mass in in_service]
        trip_finished = self.finish_trips(env, k, step, match, [matched * mass for mass in in_service], new)
        if k in self.tracked:
            self.refill_batteries(k, to_charge, new)
        return remaining, trip_finished

    def finish_trips(self, env, k, step, match, matched_mass, new):
        """Type k: the vehicles matched in this step (matched_mass, per battery band) start their trip. A vehicle whose
        trip runs past the step start stays on it, and is free at the station at the first step start after its trip."""
        own, dev = self.layers_of[k], env.device
        if self.pooling:   # Xun Li let Claude modify (2026-12-29)
            # per trip: sum over i of F^k_(b,i) * matched^k_i * q^k_ijs of (48), here / w^k as mu; km^k_js (46)
            trips = match.trips
            q_of_type = match.q[:, trips['of_type'][k]]
            matched_mass = [mass @ q_of_type for mass in matched_mass]
            trip_km, trip_end = trips['km'][trips['of_type'][k]], trips['end_cell'][k]
        else:
            trip_km, trip_end = match.mean_trip_km.cpu().numpy(), match.od
        riding = matched_mass                            # per battery band after the trip
        if k in self.tracked:
            riding = [torch.zeros_like(mass) for mass in matched_mass]
            for b, mass in enumerate(matched_mass):
                # Xun Li let Claude modify (2026-12-29): with pooling weight = drop^k_js(b, band) (47)
                for band, weight in self.bands_after_drive(k, b, trip_km, dev):
                    if band < 0:                         # Xun Li let Claude modify (2026-12-21): ran out, stranded
                        self.stranded[k] = self.stranded[k] + (weight * mass) @ trip_end
                    else:
                        riding[band] = riding[band] + weight * mass
        if self.pooling:   # Xun Li let Claude modify (2026-12-29)
            # (45), (48) land^k_(s,b2,step)(theta) = sum over the trips to s of (vehicles in band b2 after it) *
            #            late^k_js(theta) + land^k_(s,b2,step-1)(theta + 1), here per cell and / w^k as mu
            landed = torch.cat(riding) @ trips['late_end'][k] + self.on_trip[k]
        else:
            landed = torch.cat(riding) @ match.pickup_shares @ (env.origin_destination_matrix[step]
                                                                * self.late_share[k]) + self.on_trip[k]
        for row, i in enumerate(own):
            new[i] = new[i] + landed[0, row:row + 1]     # free at the next step; pooling: (49)
        self.on_trip[k] = torch.cat([landed[1:], torch.zeros_like(landed[:1])])   # one start less to miss
        return landed[0].sum(0, keepdim=True)

    def refill_batteries(self, k, to_charge, new):
        """Type k: the vehicles with the action go charge/swap (to_charge, per battery band). Xun Li let Claude modify
        (2026-12-18): swaps and charges count down per band sent; back on back_band."""
        own, old, dev = self.layers_of[k], self.swap[k], to_charge[0].device
        # Xun Li let Claude modify (2026-12-21): km to a site, for E.
        to_site_km = (torch.as_tensor(self.one_step_km[k], dtype=torch.float32, device=dev)
                      if k in self.charge_each_step else self.nearest_site_km_t[k])
        back_layer, fresh = own[self.back_band[k]], [torch.zeros_like(mass) for mass in old]
        new[back_layer] = new[back_layer] + old[0]       # countdown done: back in service at the site
        for steps_left in range(1, len(old)):
            fresh[steps_left - 1] = fresh[steps_left - 1] + old[steps_left]
        for b, sent_mass in enumerate(to_charge):
            self.km_driven['charge'] = self.km_driven['charge'] + self.share[k] * (sent_mass * to_site_km).sum()
            # Xun Li let Claude modify (2026-12-19): one step towards the site, charged for the rest of it.
            if k in self.charge_each_step:
                bands, weights = self.charge_band_weights[(k, b)]
                charged = (weights * sent_mass) @ self.one_step_to_site[k]
                for row, band in enumerate(bands):
                    if band < 0:                         # Xun Li let Claude modify (2026-12-21): ran out, stranded
                        self.stranded[k] = self.stranded[k] + charged[row:row + 1]
                    else:
                        new[own[band]] = new[own[band]] + charged[row:row + 1]
                continue
            countdown = self.countdown[k][b]
            for steps_left in np.unique(countdown):
                sent = torch.tensor(countdown == steps_left, dtype=torch.float32, device=dev).reshape(1, -1)
                at_site = (sent_mass * sent) @ self.to_nearest_site[k]
                if steps_left == 0:
                    new[back_layer] = new[back_layer] + at_site
                else:
                    fresh[steps_left - 1] = fresh[steps_left - 1] + at_site
        self.swap[k] = fresh

    def demand_seen_by_policy(self, k, demand, seen, new):
        """The demand that the policy gets as input (fleet.in_turn.demand_for_policy)."""
        if self.turn['demand_for_policy'] == 'average':
            return demand                                # average riders who ask in this step
        return self.demand_left(k, demand, seen, new)

    def demand_left(self, k, demand, seen, new):
        """EMPTY, step 4: the average riders of the next step that no vehicle covers yet (3.13)-(3.15)."""
        raise NotImplementedError('demand_left comes in step 4')

    def decide(self, model, k, places, level, site_share, maps, demand, exploration, step):
        """Asks the policy. The only place, for the training and for the test. model: policy.of_type(k); places: where
        the vehicles of type k stand (rows, 2); level, site_share: their battery level and the share of a full battery
        needed to reach the nearest site (rows, 1); maps (1, layers x cells) and demand (1, cells): what the policy
        sees of the fleet and of the riders; step: of the clock. Returns per row: x, y of the move, s, r."""
        type_one_hot = torch.zeros(len(places), len(self.names), device=places.device)
        type_one_hot[:, k] = 1.0
        return model(torch.cat([places, type_one_hot, level, site_share], 1), maps, demand, exploration, step)

    def decide_cells(self, env, model, k, step, seen, demand, exploration):
        """Training: the decision of type k, all cells at once. Returns for each battery band the share that repositions
        (1, cells) and the target point per cell (cells, 2)."""
        # Xun Li let Claude modify (2026-12-19): one row per policy group; each band uses its group's action.
        n, dev, tracked = env.num_cells, env.device, k in self.tracked
        group_of_band = self.band_group[k] if tracked else [0]
        groups = len(self.group_level[k]) if tracked else 1
        group_mass = [torch.zeros(1, n, device=dev) for _ in range(groups)]
        for i, group in zip(self.layers_of[k], group_of_band):
            group_mass[group] = group_mass[group] + seen[i].detach()
        # Xun Li let Claude modify (2026-12-18, 2026-12-19): the group's level; 1 with charging: rule.
        levels = self.group_level[k] if tracked and self.policy_charges else np.ones(groups)
        level = torch.tensor(levels, dtype=torch.float32, device=dev).repeat_interleave(n).reshape(-1, 1)
        # Xun Li let Claude modify (2026-12-19): + the share of a full battery needed to reach the nearest site.
        site_share = self.nearest_site_km_t[k] / self.range[k] if tracked else torch.zeros(n, device=dev)
        places, site_share = self.points.repeat(groups, 1), site_share.repeat(groups).reshape(-1, 1)
        # Xun Li let Claude modify (2026-12-19): the policy runs only on rows with vehicles (eval mode: rows are
        # independent); empty rows get zeros (Xun Li let Claude modify (2026-12-22): they carry no mass).
        rows = (torch.cat(group_mass, 1) > 0).reshape(-1).nonzero().squeeze(1)
        answer = self.decide(model, k, places[rows], level[rows], site_share[rows],
                             torch.cat(self.mu_seen_by_policy(seen), 1), demand, exploration, self.first_step + step)
        answers = torch.zeros(groups * n, answer.shape[1], device=dev).index_put((rows,), answer).reshape(groups, n, -1)
        # Xun Li let Claude modify (2026-12-23): the target point: the move x, y times the type's reach, on the map
        decision = [(self.reposition_share(a).reshape(1, -1),
                     torch.clamp(self.points + self.reach[k] * self.move_of(a), 0.0, 1.0)) for a in answers]
        return [decision[group] for group in group_of_band]

    def cells_decide_in_turn(self, env, model, k, step, remaining, seen, new):
        """EMPTY, step 4: group by group: demand_seen_by_policy, decide_cells and map_after_reposition for the cells of
        one group, with the newest map of type k (change 3,4)."""
        raise NotImplementedError('cells_decide_in_turn comes in step 4')

    def groups_fixed_pattern(self):
        """EMPTY, step 4: cell_groups: fixed_pattern, 25 groups, neighbours in different groups (3.1, A)."""
        raise NotImplementedError('groups_fixed_pattern comes in step 4')

    def groups_random(self):
        """EMPTY, step 4: cell_groups: random, 20 random groups (3.1, B)."""
        raise NotImplementedError('groups_random comes in step 4')

    def map_after_reposition(self, env, k, remaining, decision, new):
        """Carries out the decision of type k: adds to new (next maps) the vehicles that reposition, around their target
        point, and the idle vehicles, both with the movement noise. remaining: the vehicles without a trip, per battery
        band. Returns the mass that repositions per start cell, and where the repositioned and the idle vehicles are.
        Xun Li let Claude modify (2027-01-01): the bands of a policy group have the same target point, so their landing
        is calculated once, as a matrix (was: once per band). The formula is the same."""
        own, mass = self.layers_of[k], torch.cat(remaining)                      # (bands, cells)
        share = torch.cat([share for share, _ in decision])
        leaving, idle = mass * share, mass * (1 - share)
        idle_next = idle @ self.landing_from_start
        repositioned_next = torch.zeros_like(mass)
        group_of_band = np.asarray(self.band_group[k]) if k in self.tracked else np.zeros(1, int)
        for group in np.unique(group_of_band):
            bands = np.flatnonzero(group_of_band == group)
            leaving_group, target = leaving[bands], decision[bands[0]][1]
            # Xun Li let Claude modify (2026-12-23): the km to the target point, for E and for the battery
            drive_km = (target - self.points).norm(dim=1) * self.side_km
            driven = (leaving_group * drive_km).sum()
            self.km_driven['reposition'] = self.km_driven['reposition'] + self.share[k] * driven
            landing = self.landing_matrix(env, target)
            land_on = torch.as_tensor(bands, device=env.device)
            # Xun Li let Claude modify (2026-12-18): the battery drops by the km driven.
            if k in self.tracked:
                land_on, weights, ran_out = self.bands_after_same_drive(k, bands, drive_km.detach().cpu().numpy(),
                                                                        env.device)
                # Xun Li let Claude modify (2026-12-21): ran out, stranded
                self.stranded[k] = self.stranded[k] + (ran_out * leaving_group).sum(0, keepdim=True) @ landing
                leaving_group = (weights * leaving_group[:, None]).sum(0)        # per band after the drive
            repositioned_next = repositioned_next.index_add(0, land_on, leaving_group @ landing)
        for i, band_map in zip(own, (idle_next + repositioned_next).split(1)):
            new[i] = new[i] + band_map
        return tuple(masses.sum(0, keepdim=True) for masses in (leaving, repositioned_next, idle_next))

    def maps_seen_by_next_type(self, k, seen, new):
        """The maps that the next type sees, after the turn of type k (fleet.in_turn.types_decide_in_turn)."""
        if not self.turn['types_decide_in_turn']:
            return seen                                  # every type sees the maps of the step start
        return self.maps_after_turn(k, seen, new)

    # Xun Li let Claude modify (2027-01-01): step 2, change 2 of docs/in_turn_design.md (was empty)
    def maps_after_turn(self, k, seen, new):
        """seen, with mu^k_(t+1) in place of mu^k_t for type k. So the next type sees where type k will stand."""
        return [new[i] if layer_type == k else seen[i] for i, (layer_type, _) in enumerate(self.layers)]

    def reward_of_type(self, k, step, free, match):
        """reward^k: riders served by type k in this step, / riders who ask in the morning; and the riders served per
        area (None without fairness). The sum over the types is (30), and (43) per area."""
        if self.pooling:
            # (30) for type k: sum over i of F^k_i * matched^k_i * (sum over j, s of q^k_ijs * n^k_js)
            own = match.trips['of_type'][k]
            on_trips, riders_from = match.on_trips[own], match.trips['riders_from'][own]
            served = (on_trips * riders_from.sum(1)).sum()   # per trip (21) n^k_js = sum over r of a^k_jrs
        else:
            matched_vehicles = match.matched[k:k + 1] * self.trips * free[k:k + 1]
            served = matched_vehicles.sum()
        per_area = None
        if self.lam_F:   # Xun Li let Claude modify (2026-12-26): riders served per area, by their pickup cell
            riders = torch.as_tensor(self.area_riders[self.first_step + step], dtype=torch.float32, device=free.device)
            area_shares = riders / torch.clamp(riders.sum(1, keepdim=True), min=1e-12)
            # Xun Li let Claude modify (2026-12-29): pooling, area_shares = phi_re:
            # (43) served_e = sum over r of phi_re * (sum over k, i, j, s of F^k_i * matched^k_i * q^k_ijs * a^k_jrs)
            per_area = (on_trips[None] @ riders_from if self.pooling else
                        matched_vehicles @ match.pickup_shares) @ area_shares
        return served / self.window_riders, per_area

    def constraint_of_type(self, k):
        """phi^k = w^k * stranded^k: the stranded vehicles of type k until now, / vehicles of the whole fleet."""
        return self.share[k] * self.stranded[k].sum() if k in self.tracked else 0.0

    def total_reward(self, env, step, reward, per_area, phi, free, match):
        """The reward of the step: reward = sum over k of reward^k, phi = sum over k of phi^k, one barrier of phi; the
        fairness and E at the last step. Keeps the numbers of the step in self.last."""
        dev, T = free.device, env.demand_matrix.shape[0]
        served = sum(reward.values())                    # Xun Li let Claude modify (2026-12-21): part of SR
        phi = torch.zeros((), device=dev) + sum(phi.values())
        nxt_demand = env.demand_matrix[min(step + 1, T - 1)] * self.demand_scale  # Xun Li let Claude modify (2026-12-18)
        # Xun Li let Claude modify (2026-12-21): next step's vehicles in service, all bands (the safety band removed).
        in_service = sum(self.share[k] * m for (k, b), m in zip(self.layers, self.mu))
        near = torch.nn.functional.conv2d(in_service.reshape(1, 1, self.G, self.G), self.kernel, padding=1).reshape(1, -1)
        coverage = torch.minimum(nxt_demand, near / self.kappa).sum() / nxt_demand.sum()   # g_t
        beta_s = self.barrier((coverage - (1 - self.eta)) / self.margin, flat=True)
        barriers = self.lam_S * beta_s
        if self.tracked:
            barriers = barriers + self.lam_B * self.barrier(1 - phi / self.eps, flat=False)
        # Xun Li let Claude modify (2026-12-21): SR + barriers; was 1/2 (1/2 (served + 1) + barriers).
        lifted = (1 - self.lam_F) * served + barriers   # Xun Li let Claude modify (2026-12-26): x (1 - lambda_F)
        if self.lam_F:
            self.served_per_area = self.served_per_area + sum(per_area.values())
        # Xun Li let Claude modify (2026-12-21): km with a rider and to a pickup (one cell); E at the last step.
        # Xun Li let Claude modify (2026-12-29): pooling: km^k_js (46) without the drive to the first rider
        first_km = MelMatchingProcess.types[0].first_km if self.pooling else self.pickup_km
        matched_vehicles = self.trips * (free * match.matched).sum(0)
        ride_km = ((match.on_trips * torch.as_tensor(match.trips['km'] - first_km, dtype=torch.float32, device=dev)).sum()
                   if self.pooling else (matched_vehicles * match.mean_trip_km).sum())
        self.km_driven['ride'] = self.km_driven['ride'] + ride_km
        self.km_driven['pickup'] = self.km_driven['pickup'] + matched_vehicles.sum() * first_km
        if step == T - 1:
            empty_share = 1 - self.km_driven['ride'] / (sum(self.km_driven.values()) + 1e-9)
            lifted = lifted - self.lam_E * empty_share
            if self.lam_F:   # Xun Li let Claude modify (2026-12-26): Group DRO, a low SR gives an area more weight
                asked = self.area_riders[self.first_step:self.first_step + T].sum((0, 1)) / self.L.sum()
                self.area_sr = self.served_per_area[0] / torch.as_tensor(asked, dtype=torch.float32, device=dev)
                weights = self.area_weights.to(dev) * torch.exp(self.weight_step * (1 - self.area_sr.detach()))
                self.area_weights = weights / weights.sum()
                fairness = (self.area_weights * self.area_sr).sum()
                # The reward shows the lowest SR (to keep the best epoch); the gradient is the weighted sum's.
                fairness = fairness + (self.area_sr.min() - fairness).detach()
                lifted = lifted + self.lam_F * fairness
                # Xun Li let Claude modify (2026-12-26): squared, so an area far below min_sr is pushed more
                gap = torch.clamp(self.min_sr - self.area_sr, min=0)
                lifted = lifted - self.penalty_weight * gap.square().sum()
        swapping = sum(queued.sum() for k in self.tracked for queued in self.swap[k])
        self.last = {name: float(v) for name, v in dict(served=served, coverage=coverage, phi=phi, beta_s=beta_s,
                                                       barriers=barriers, reward=lifted, available=free.sum(),
                                                       swapping=swapping).items()}
        if self.pooling:   # Xun Li let Claude modify (2026-12-29): trips and riders of the step, per type and date
            for k, name in enumerate(self.names):
                self.last[f'trips_{name}'] = float(match.on_trips[match.trips['of_type'][k]].sum() * self.L.sum())
                self.last[f'riders_{name}'] = float(reward[k] * self.window_riders * self.L.sum())
        return lifted

    # Xun Li let Claude modify (2026-12-16): the fleet evaluation, called by hooks A, B and C in the evaluation part of
    # VehicleRepositioningSimultaneous.step. Each vehicle's type, battery (km), swap countdown and the rounds it is still
    # busy with a trip are kept in the order of the environment's ra_states.
    def cell_of(self, xy):
        G = self.G
        return np.clip((xy[:, 0] * G).astype(int), 0, G - 1) * G + np.clip((xy[:, 1] * G).astype(int), 0, G - 1)

    # Xun Li let Claude modify (2026-12-19): new method.
    def nearest_site_km_of(self, cells, kind=None):
        """km from cells[i] to the nearest site of vehicle i's type (default self.kind); 0 without a battery."""
        kind = self.kind if kind is None else kind
        km = np.zeros(len(cells))
        for k in self.tracked:
            is_type = kind == k
            km[is_type] = self.nearest_site_km[k][cells[is_type]]
        return km

    def layer_of(self, soc=None):
        """Each vehicle's battery band from its km left; -1 without a battery."""
        soc = self.soc if soc is None else soc           # Xun Li let Claude modify (2026-12-31): also after a trip (54)
        band = np.full(len(self.kind), -1)               # Xun Li let Claude modify (2026-12-18): from the band edges
        for k in self.tracked:
            is_type = self.kind == k
            band[is_type] = np.clip(np.searchsorted(self.band_edges_km[k], soc[is_type], side='right') - 1,
                                    0, self.num_bands[k] - 1)
        return band

    # Xun Li let Claude modify (2027-01-01): new method, the two places of the test that ask the policy use it.
    def decide_vehicles(self, policy, kind, places, band, maps, demand, exploration, step):
        """Test: the decision of single vehicles, asked type by type (decide). kind, band: type and battery band of each
        vehicle; places: where they stand (vehicles, 2). Returns per vehicle: x, y of the move, s, r."""
        # Xun Li let Claude modify (2026-12-18, 2026-12-19): its policy group's level; 1 with charging: rule.
        level = np.ones(len(kind))
        for k in (self.tracked if self.policy_charges else []):
            level[kind == k] = self.group_level[k][self.band_group[k][band[kind == k]]]
        # Xun Li let Claude modify (2026-12-19): + the share of a full battery needed to reach the nearest site.
        cells = self.cell_of(places.cpu().numpy())
        site_share = self.nearest_site_km_of(cells, kind) / np.where(self.range > 0, self.range, 1)[kind]
        as_column = lambda values: torch.tensor(values, dtype=torch.float32, device=places.device).reshape(-1, 1)
        level, site_share = as_column(level), as_column(site_share)
        answer = torch.zeros(len(kind), 4, device=places.device)
        for k in np.unique(kind):
            own = torch.from_numpy(np.flatnonzero(kind == k)).to(places.device)
            answer[own] = self.decide(policy.of_type(k), k, places[own], level[own], site_share[own], maps, demand,
                                      exploration, step)
        return answer

    def eval_policy(self, env, step, policy):
        """Hook A: the policy the paper's step calls. A MelFleetPolicy gets each vehicle's position, type and battery
        layer, and mu per layer counted from the vehicles in service; one draw per vehicle picks go-charge,
        reposition or stay; a vehicle with no trip in the step moves at its end by its move x, y scaled to its maximum
        distance, in after_step (Xun Li let Claude modify (2026-12-22): match first, before the matching; Xun Li let
        Claude modify (2026-12-23): the move x, y again, was the destination's cell offset). Another policy (no
        rebalancing) is used as it is and never
        sends a scooter to swap; the hard rule still does."""
        n_veh = env.ra_states.shape[0]
        if step == 0:                                    # a new day: types in blocks, full batteries, nothing pending
            self.kind = np.repeat(np.arange(len(self.names)), self.L.astype(int))
            self.soc, self.wait, self.busy = self.range[self.kind].copy(), np.zeros(n_veh, int), np.zeros(n_veh, int)
            self.number = np.arange(n_veh)       # Xun Li let Claude modify (2026-12-29): the vehicle's own number
            low, high = self.init_battery                # Xun Li let Claude modify (2026-12-19): drawn per vehicle
            self.soc *= np.random.uniform(low, high, n_veh)
            env.get_matched_states = lambda states, od: states   # matched vehicles stay at their rider's drop-off
        self.swap_draw = np.zeros(n_veh, bool)
        # Xun Li let Claude modify (2026-12-22): match first: nobody repositions unless the fleet policy draws it.
        self.reposition_draw, self.reposition_move = np.zeros(n_veh, bool), np.zeros((n_veh, 2))
        self.policy_of_step = None                       # Xun Li let Claude modify (2026-12-31): for (54)
        if not isinstance(policy, MelFleetPolicy):
            return policy
        fleet = self

        def act(states, mu, demand, exploration=None, step_=None):
            dev, n = states.device, env.num_cells
            layer, cells = fleet.layer_of(), fleet.cell_of(states.cpu().numpy())
            # Xun Li let Claude modify (2026-12-26): without the vehicles on a trip, as in the training (was: with them).
            in_service = (fleet.wait == 0) & (fleet.busy == 0)
            mu_in = []
            for k, b in fleet.layers:                    # share of type k's fleet in service on each layer, per cell
                on = in_service & (fleet.kind == k) & ((layer == b) if b is not None else True)
                mu_in.append(np.bincount(cells[on], minlength=n) / fleet.L[k])
            mu_in = torch.tensor(np.concatenate(fleet.mu_seen_by_policy(mu_in)), dtype=torch.float32,
                                 device=dev).reshape(1, -1)
            # Xun Li let Claude modify (2026-12-18): x demand_scale, requests / this fleet's L (--fleet_ratio).
            step_inputs = (mu_in, demand * fleet.demand_scale, exploration,
                           None if step_ is None else fleet.first_step + step_)   # Xun Li let Claude modify (2026-12-19)
            # Xun Li let Claude modify (2027-01-01): decide_vehicles, the same inputs of the policy in one place
            a = fleet.decide_vehicles(policy, fleet.kind, states, layer, *step_inputs)
            # Xun Li let Claude modify (2026-12-31): kept for the vehicles that end a trip in this step (54)
            fleet.policy_of_step = policy, step_inputs
            # Xun Li let Claude modify (2026-12-18): x policy_charges (charging: rule, the policy sends nobody).
            # Xun Li let Claude modify (2026-12-22): the shares with each vehicle's own battery and cell: go-charge
            # (masked with charging: rule, whose rule sends in before_matching), each destination, stay.
            share = torch.tensor(fleet.soc / np.where(fleet.range > 0, fleet.range, 1)[fleet.kind], dtype=torch.float32,
                                 device=dev)
            can_charge = torch.from_numpy((layer >= 0) & fleet.policy_charges).to(dev)
            # Xun Li let Claude modify (2026-12-23): one reposition share (was the 8 destination shares, on the map).
            p_stay, p_go, p_rep = fleet.action_shares(policy, torch.from_numpy(fleet.kind).to(dev), step, share, a,
                                                      can_charge)
            # Xun Li let Claude modify (2026-12-22): one draw per vehicle: go-charge, then destination 1..8, then stay
            # Xun Li let Claude modify (2026-12-23): go-charge, then reposition, then stay.
            draw = np.random.random(n_veh)
            go_share, rep_share = p_go.detach().cpu().numpy(), p_rep.detach().cpu().numpy()
            fleet.swap_draw = draw < go_share                                      # go-charge
            reposition = (go_share <= draw) & (draw < go_share + rep_share)       # reposition
            # Xun Li let Claude modify (2026-12-23): the move x, y times the vehicle's own reach (share of the side).
            move = fleet.move_of(a).detach().cpu().numpy() * fleet.reach[fleet.kind].reshape(-1, 1)
            # Xun Li let Claude modify (2026-12-22): match first: the draw is kept; a vehicle with no trip this step
            # moves at its end (after_step). The paper's step repositions nobody before the matching (flag 0; was: the
            # destination's offset and flag 1).
            fleet.reposition_draw = reposition
            fleet.reposition_move = np.where(reposition[:, None], move, 0.0)   # Xun Li let Claude modify (2026-12-23)
            return torch.zeros(n_veh, 3, device=dev)   # the paper's format: move x, y and the reposition flag

        return act

    def before_matching(self, env, step, ra_states, mask_controlled, rep_next):
        """Hook B: a vehicle sent by the rule (charging: rule) or its go-swap draw (charging: policy) goes to charge or
        swap; vehicles charging or on a trip are not repositioned; only the vehicles in service go on through the
        paper's step (the move check removed, Xun Li let Claude modify (2026-12-21))."""
        xy = ra_states.cpu().numpy().astype(float)
        cell, layer = self.cell_of(xy), self.layer_of()
        rule_band = np.full(len(xy), -1)                 # Xun Li let Claude modify (2026-12-18)
        for k in self.tracked:
            on = self.kind == k
            rule_band[on] = self.rule_band[k][cell[on]]
        # Xun Li let Claude modify (2026-12-18): sent by the policy (charging: policy) or the rule (charging: rule).
        sent = self.swap_draw if self.policy_charges else (layer <= rule_band)
        self.go = (layer >= 0) & (self.wait == 0) & (self.busy == 0) & sent
        self.band_when_sent = layer                      # Xun Li let Claude modify (2026-12-18)
        out = (self.wait > 0) | self.go
        mc = mask_controlled.cpu().numpy() & ~out & (self.busy == 0)
        rep = rep_next.cpu().numpy().astype(float)
        self.rep_km = np.linalg.norm(rep - xy, axis=1) * self.side_km
        # Xun Li let Claude modify (2026-12-21): the move check removed.
        keep = ~out
        self.xy, self.out_idx = xy, np.flatnonzero(out)
        self.rep_idx, self.avail = np.flatnonzero(keep & mc), np.flatnonzero(keep & ~mc)
        self.avail_kind, self.avail_busy, self.avail_soc = self.kind[self.avail], self.busy[self.avail], self.soc[self.avail]
        k = torch.from_numpy(keep).to(ra_states.device)
        return (ra_states[k], torch.from_numpy(mc[keep]).to(mask_controlled.device),
                torch.from_numpy(rep[keep]).type(rep_next.dtype).to(rep_next.device))

    # Xun Li let Claude modify (2026-12-31): new method, a vehicle may reposition right after its trip.
    def move_after_trip(self, env, step, matched, km):
        """The policy decides again for every vehicle v whose trip ended at a station s in this step (point 59).

        (54) rest_v = 20 * ceil(E_v / 20) - E_v: minutes from the end of the trip until v is free again
             y_v = s + m_v if pgo_v <= draw_v < pgo_v + prep_v, else y_v = s, with length(m_v) <= rest_v * speed_k / 60
        pgo_v, prep_v, m_v: go charge, reposition and the move, for the place s and the battery after the trip; the other
        inputs of the policy are those of this step. matched: per vehicle of self.avail; km: km of every vehicle in this
        step, the km of these moves are added. Returns the numbers of the vehicles that moved."""
        vs, dev = MelVehicleSimulator.current, env.ra_states.device
        after_trip = np.flatnonzero(matched & (vs.trips > 0))                    # without the stranded vehicles
        if self.policy_of_step is None or not len(after_trip):
            return np.zeros(0, int)
        # the rows of the matched vehicles in ra_states come after the repositioned ones, in the order of self.avail
        rows = torch.from_numpy(len(self.rep_idx) + np.cumsum(matched)[after_trip] - 1).to(dev)
        ids, station = self.avail[after_trip], env.ra_states[rows]
        kind, soc, battery_range = self.kind[ids], self.soc - km, np.where(self.range > 0, self.range, 1)
        band = self.layer_of(soc)[ids]
        policy, step_inputs = self.policy_of_step
        with torch.no_grad():
            # Xun Li let Claude modify (2027-01-01): decide_vehicles, the same inputs of the policy in one place
            answer = self.decide_vehicles(policy, kind, station, band, *step_inputs)
            battery = torch.tensor(soc[ids] / battery_range[kind], dtype=torch.float32, device=dev)
            can_charge = torch.from_numpy((band >= 0) & self.policy_charges).to(dev)
            _, go, rep = self.action_shares(policy, torch.from_numpy(kind).to(dev), step, battery, answer, can_charge)
        go, rep, draw = go.cpu().numpy(), rep.cpu().numpy(), np.random.random(len(ids))
        move = self.move_of(answer).cpu().numpy() * self.reach[kind][:, None]    # m_v, share of the side of the map
        longest = vs.held_min[after_trip] / 60 * self.v0[kind] / self.side_km    # rest_v * speed_k / 60, the same unit
        move *= np.minimum(1, longest / np.maximum(np.linalg.norm(move, axis=1), 1e-9))[:, None]
        moves = (go <= draw) & (draw < go + rep) & (longest > 0)
        ids, rows, start = ids[moves], rows[torch.from_numpy(moves).to(dev)], station[torch.from_numpy(moves).to(dev)]
        if len(ids):
            step_to = torch.from_numpy(move[moves]).type(start.dtype).to(dev)
            end = env.add_noise_to_states(torch.clamp(start + step_to, env.state_space[0], env.state_space[1]))
            env.mu = env.mu - env.mf_deterministic_step(start) + env.mf_deterministic_step(end)
            env.ra_states[rows] = end
            km[ids] += (torch.linalg.norm(end - start, dim=1) * self.side_km).cpu().numpy()
        return ids

    def after_step(self, env, step, mask_controlled, matched_mask):
        """Hook C: battery used, trips that run past the step end, swap countdowns (full again at 0), the newly sent
        scooters placed at their nearest station, the vehicles out of service put back into ra_states and mu.
        Xun Li let Claude modify (2026-12-22): first, the idle vehicles that drew reposition move to their destination
        cell (match first). Xun Li let Claude modify (2026-12-23): by their move x, y (was the destination cell)."""
        vs, K, n = MelVehicleSimulator.current, len(self.names), len(self.kind)
        m = matched_mask.cpu().numpy()
        km = np.zeros(n)
        km[self.rep_idx] = self.rep_km[self.rep_idx]
        km[self.avail] += vs.km
        # Xun Li let Claude modify (2026-12-22): match first: a vehicle free at the step's start, in service and with
        # no trip in it, that drew reposition moves by its move now (with the movement noise; Xun Li let Claude modify
        # (2026-12-23): the move x, y, was the destination cell). Its row
        # in ra_states: after the repositioned and the matched ones, in the order of self.avail[~m].
        idle = self.avail[~m]
        moves = self.reposition_draw[idle] & (self.busy[idle] == 0)
        self.moved_idx = idle[moves]
        if len(self.moved_idx):
            rows = torch.from_numpy(len(self.rep_idx) + int(m.sum()) + np.flatnonzero(moves)).to(env.ra_states.device)
            start = torch.from_numpy(self.xy[self.moved_idx]).type(env.ra_states.dtype).to(env.ra_states.device)
            step_to = torch.from_numpy(self.reposition_move[self.moved_idx]).type(start.dtype).to(start.device)
            end = env.add_noise_to_states(torch.clamp(start + step_to, env.state_space[0], env.state_space[1]))
            env.mu = env.mu - env.mf_deterministic_step(env.ra_states[rows]) + env.mf_deterministic_step(end)
            env.ra_states[rows] = end
            km[self.moved_idx] += (torch.linalg.norm(end - start, dim=1) * self.side_km).cpu().numpy()
        # Xun Li let Claude modify (2026-12-31): the vehicles after a trip (54)
        moved_after_trip = self.move_after_trip(env, step, m, km) if self.reposition_after_trip else np.zeros(0, int)
        tracked = np.isin(self.kind, self.tracked)
        self.soc[tracked] -= km[tracked]
        busy = np.zeros(n, int)
        busy[self.avail] = np.maximum(0, np.ceil(vs.free_at - self.num_rounds)).astype(int)
        cell = self.cell_of(self.xy)
        wait, waiting = self.wait.copy(), self.wait > 0
        wait[waiting] -= 1
        # Xun Li let Claude modify (2026-12-19): each vehicle's nearest site; where a go-charge vehicle ends the step.
        site_xy, end_xy, charged_this_step = np.zeros((n, 2)), self.xy.copy(), np.zeros(n, bool)
        charge_km = np.zeros(n)                          # Xun Li let Claude modify (2026-12-21): to a site, for E
        for k in self.tracked:                           # the decision step is the first drive step
            on = self.go & (self.kind == k)
            site_xy[self.kind == k] = self.nearest_site_xy[k][cell[self.kind == k]]
            # Xun Li let Claude modify (2026-12-19): one step towards the site, charged for the rest of it (up to
            # charge_to), back in service next step.
            if k in self.charge_each_step:
                site_km = np.linalg.norm(site_xy[on] - self.xy[on], axis=1) * self.side_km
                step_km = self.v0[k] * self.step_h
                drive_km = np.minimum(site_km, step_km)
                charge_km[on] = drive_km                 # Xun Li let Claude modify (2026-12-21)
                end_xy[on] = self.xy[on] + (site_xy[on] - self.xy[on]) * (drive_km / np.maximum(site_km, 1e-9))[:, None]
                cap_km, km_before = self.charge_to * self.range[k], self.soc[on]
                gained_km = self.charge_km_per_step[k] * np.clip(1 - site_km / step_km, 0, 1) * (km_before < cap_km)
                self.soc[on] = np.minimum(km_before - drive_km + gained_km, np.maximum(cap_km, km_before - drive_km))
                charged_this_step |= on
                continue
            # Xun Li let Claude modify (2026-12-18): the countdown of the band it was sent from.
            wait[on] = self.countdown[k][self.band_when_sent[on], cell[on]]
            # Xun Li let Claude modify (2026-12-21): km to the site.
            charge_km[on] = np.linalg.norm(site_xy[on] - self.xy[on], axis=1) * self.side_km
        # Xun Li let Claude modify (2026-12-21): a battery that ran out: stranded where the step leaves it, out of
        # service for the rest of the window.
        ran_out = tracked & (self.soc < 0)
        wait[ran_out], busy[ran_out], self.soc[ran_out] = STRANDED_WAIT, 0, 0.0
        done = (waiting | (self.go & ~charged_this_step)) & (wait == 0)   # Xun Li let Claude modify (2026-12-19)
        self.soc[done] = self.km_after_charge[self.kind][done]           # Xun Li let Claude modify (2026-12-18)
        out_xy = self.xy[self.out_idx].copy()
        went = self.go[self.out_idx]
        out_xy[went] = site_xy[self.out_idx][went]       # sent: now at its site (Xun Li let Claude modify (2026-12-19))
        stepped = charged_this_step[self.out_idx]        # Xun Li let Claude modify (2026-12-19)
        out_xy[stepped] = end_xy[self.out_idx][stepped]
        if len(self.out_idx):
            t = torch.from_numpy(out_xy).type(env.ra_states.dtype).to(env.ra_states.device)
            env.ra_states = torch.cat([env.ra_states, t])
            env.mu = env.mu + env.mf_deterministic_step(t)
        per = lambda idx, w=None: np.bincount(self.kind[idx], w, minlength=K)
        # Xun Li let Claude modify (2026-12-29): pooling: every stop of every trip: the start, points where the vehicle
        # turned, the pickups and the station. Detour = own ride minus the direct ride.
        for v, stops in MelMatchingProcess.routes.items() if self.pooling else ():
            station, j = stops[-1], self.avail[v]
            for stop in stops:
                rider, asked, detour = -1, np.nan, np.nan
                if stop.rider:
                    direct = np.hypot(station.x - stop.x, station.y - stop.y) / (self.v0[self.kind[j]] / 60)
                    rider, asked, detour = stop.rider.id, stop.rider.asked, station.minute - stop.minute - direct
                self.stops.append((len(self.log), self.number[j], self.kind[j], stop.x / self.side_km,
                                   stop.y / self.side_km, stop.minute, rider, asked, detour, vs.riders_stranded[v] > 0))
        self.log.append(dict(in_service=per(np.flatnonzero(~((self.wait > 0) | self.go))), out=per(self.out_idx),
                             swaps=per(np.flatnonzero(self.go)), matched=per(self.avail[vs.trips > 0]),
                             trips=per(self.avail, vs.trips), km=per(np.arange(n), km),
                             riders=per(self.avail, vs.riders),   # Xun Li let Claude modify (2026-12-29)
                             soc_min=np.array([self.soc[tracked].min() if tracked.any() else np.nan]),
                             # Xun Li let Claude modify (2026-12-18): each type's lowest battery, share of its range
                             charge_min=np.array([(self.soc[self.kind == k] / self.range[k]).min() if k in self.tracked
                                                  and (self.kind == k).any() else np.nan for k in range(K)]),
                             # Xun Li let Claude modify (2026-12-21): stranded vehicles so far, riders this step
                             stranded=per(np.flatnonzero(wait >= STRANDED_WAIT // 2)),
                             riders_stranded=per(self.avail, vs.riders_stranded),
                             # Xun Li let Claude modify (2026-12-21): km with a rider and to a site
                             km_ride=per(self.avail, vs.km_ride), km_charge=per(np.arange(n), charge_km),
                             # Xun Li let Claude modify (2026-12-24): real trip minutes and minutes held after trips
                             trip_min=per(self.avail, vs.trip_min), held_min=per(self.avail, vs.held_min),
                             moved_after_trip=per(moved_after_trip)))   # Xun Li let Claude modify (2026-12-31): (54)
        order = np.r_[self.rep_idx, self.avail[m], self.avail[~m], self.out_idx]   # the order of the new ra_states
        self.kind, self.soc, self.wait, self.busy = self.kind[order], self.soc[order], wait[order], busy[order]
        self.number = self.number[order]                 # Xun Li let Claude modify (2026-12-29)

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
                  # Xun Li let Claude modify (2026-12-18): every type with a battery
                  f' {a["swaps"][..., i].sum() / runs / L:4.2f} swaps or charges per vehicle per day; at most {a["out"][..., i].max() / L:.1%} out at once')
        # Xun Li let Claude modify (2026-12-21): SR, E, km per rider served, stranded, all runs.
        # Xun Li let Claude modify (2026-12-29): riders served, not trips: with pooling a trip has several riders.
        # (53) served_u = 1 if rider u got a vehicle (41), (51) and is not stranded,  SR = sum of served_u / riders in U
        riders, served = sum(map(len, MelRequestSimulator.records)), a['riders'].sum()
        km_all = a['km'].sum() + a['km_charge'].sum()
        empty = 1 - a['km_ride'].sum() / max(km_all, 1e-9)
        print(f'  riders served {served / max(riders, 1):.1%} (SR); km without a rider {empty:.1%} (E); '
              f'{km_all / max(served, 1):.2f} km per rider served; per run {a["stranded"][:, -1].sum() / runs:.1f} '
              f'vehicles and {a["riders_stranded"].sum() / runs:.1f} riders stranded')
        # Xun Li let Claude modify (2026-12-24): the real time of the trips and the time held after them, per run.
        # Xun Li let Claude modify (2026-12-29): held minutes per trip, not per rider.
        trip_h, held_h = a['trip_min'].sum() / runs / 60, a['held_min'].sum() / runs / 60
        print(f'  per run: trips {trip_h:,.0f} vehicle-h real, {held_h:,.0f} vehicle-h held after trips '
              f'({60 * held_h / max(a["trips"].sum() / runs, 1):.1f} min per trip)')
        # Xun Li let Claude modify (2026-12-29): pooling: all stops in stops<k>.npz, and the numbers of each type.
        if self.pooling:
            names = ('step', 'vehicle', 'type', 'x', 'y', 'minute', 'request', 'asked', 'detour', 'stranded')
            stops = dict(zip(names, np.array(self.stops, float).reshape(-1, len(names)).T))
            for name in ('step', 'vehicle', 'type', 'request', 'stranded'):
                stops[name] = stops[name].astype(int)
            stops['run'], stops['step'] = np.divmod(stops['step'], T)
            np.savez_compressed(folder / f'stops{k}.npz', types=np.array(self.names), **stops)
            print(f'saved {folder / f"stops{k}.npz"}')
            pickup = (stops['request'] >= 0) & (stops['stranded'] == 0)
            for i, name in enumerate(self.names):
                on, trips = pickup & (stops['type'] == i), a['trips'][..., i].sum()
                print(f'  {name:8s} {trips / runs:6.0f} trips per run with {on.sum() / max(trips, 1):.2f} riders; a '
                      f'rider waits {(stops["minute"] - stops["asked"])[on].mean():.1f} min for the pickup and rides '
                      f'{stops["detour"][on].mean():.1f} min longer than the direct way')


class MelVehicleSimulator(sim.GlobalVehicleSimulator):
    """GlobalVehicleSimulator whose vehicles have a type and are busy for their trip time (fleet evaluation). Replaces
    ra_init_vehicles (adds each vehicle's type and the round it is free from), get_available_vehicles (free = its trip
    has ended) and update_available_vehicles (a matched vehicle moves to its rider's drop-off and is busy for
    pickup / empty speed + trip / loaded speed, then free at the next step start; Xun Li let Claude modify (2026-12-24),
    was: free again, also within the step). (No trip check any more, Xun Li let Claude modify (2026-12-21).)"""

    current = None

    def ra_init_vehicles(self, ra_states, num_available):
        super().ra_init_vehicles(ra_states, num_available)
        f = MelFleetModel.current
        self.kind, self.free_at, self.round = f.avail_kind, f.avail_busy.astype(float), 0
        self.km, self.trips = np.zeros(num_available), np.zeros(num_available, int)
        self.soc0, self.tracked = f.avail_soc.copy(), np.isin(self.kind, f.tracked)   # km left at the step start
        # Xun Li let Claude modify (2026-12-21): riders stranded and km with a rider, per vehicle.
        self.riders_stranded, self.km_ride = np.zeros(num_available, int), np.zeros(num_available)
        # Xun Li let Claude modify (2026-12-24): real trip minutes and minutes held after trips, per vehicle.
        self.trip_min, self.held_min = np.zeros(num_available), np.zeros(num_available)
        self.riders = np.zeros(num_available, int)       # Xun Li let Claude modify (2026-12-29): riders served
        MelVehicleSimulator.current = self

    def km_left(self):
        return self.soc0 - self.km

    # Xun Li let Claude modify (2026-12-18): no reserve check here.
    def get_available_vehicles(self):
        free = self.free_at <= self.round
        return self.vehicles[free]

    def update_available_vehicles(self, matched_ids, round):
        super().update_available_vehicles(matched_ids, round)
        f = MelFleetModel.current
        # Xun Li let Claude modify (2026-12-29): one trip per vehicle and step (31). With pooling the trips come after
        # the last minute, when nobody can join any more; start: the minute when the vehicle got its trip.
        self.free_at[matched_ids] = f.num_rounds
        # (52) y_v = s,  E_v = start_v + 60 * km_v / v_k,  free_v = step + ceil(E_v / 20),
        #      battery_v becomes battery_v - km_v if km_v <= battery_v, else the vehicle and all its riders are stranded
        for j, pick_km, trip_km, x, y, start, riders in MelMatchingProcess.trips:
            k = self.kind[j]
            minutes = 60 * (pick_km / f.v0[k] + trip_km / f.v1[k])
            # Xun Li let Claude modify (2026-12-24): next step after free (Pilot & Siddig 2025): one trip per step,
            # free at the first step start after the trip really ends (was: free at the round the trip ends).
            trip_end = start + max(1, np.ceil(minutes / f.round_min))   # Xun Li let Claude modify (2026-12-29): start
            self.free_at[j] = np.ceil(trip_end / f.num_rounds) * f.num_rounds
            if f.max_trip_steps:   # Xun Li let Claude modify (2026-12-24): test, free by that many step starts
                self.free_at[j] = min(self.free_at[j], (round // f.num_rounds + f.max_trip_steps) * f.num_rounds)
            self.vehicles[j, -2:] = (x, y)
            # Xun Li let Claude modify (2026-12-21): the battery runs out on this pickup or ride: its rider is
            # stranded and the vehicle takes no more trips (after_step strands it).
            if self.tracked[j] and pick_km + trip_km > self.km_left()[j]:
                self.riders_stranded[j] += riders        # Xun Li let Claude modify (2026-12-29): was 1
                self.free_at[j] = STRANDED_WAIT
            else:
                self.trips[j] += 1
                self.riders[j] += riders                 # Xun Li let Claude modify (2026-12-29)
                self.km_ride[j] += trip_km               # Xun Li let Claude modify (2026-12-21): km with a rider, for E
                # Xun Li let Claude modify (2026-12-24): real trip minutes and the minutes held after the trip
                self.trip_min[j] += minutes
                # Xun Li let Claude modify (2026-12-24): never negative when max_trip_steps cuts a trip short
                self.held_min[j] += max(0, self.free_at[j] - trip_end) * f.round_min
            self.km[j] += pick_km + trip_km
        self.round = round + 1


# Xun Li let Claude modify (2026-12-22): new class, so the logits can skip the tanh.
class KeepInputTanh(nn.Tanh):
    """The paper's last tanh; it also keeps its input, the network's values before tanh."""

    def forward(self, x):
        self.before_tanh = x
        return super().forward(x)


class MelFleetPolicy(MFPolicy):
    """The paper's MFPolicy for the three-population fleet; its network and forward are kept. Changes: each row's state
    also holds the vehicle type (one-hot), its battery level and the share of a full battery needed to reach its
    nearest site (Xun Li let Claude modify (2026-12-19)); its outputs are the move x, y (after tanh, with the paper's
    scaling, no exploration), the stay logit s and the reposition logit r, before tanh (Xun Li let Claude modify
    (2026-12-23): was 8 destination logits q, s and r; Xun Li let Claude modify (2026-12-22): was move x, move y,
    go-swap and p; go-charge comes from charge_threshold; see action_shares);
    and mu (all layers) with the demand enters through one linear layer computed once per step. The
    first layer is then W_s s + W_e (E [mu; demand]), the same functions as the paper's W [s; mu; demand], but cheap
    for 8 x 625 rows."""

    def __init__(self, state_dim, num_cells, action_dim, hidden_dims, state_space, action_space,
                 non_stationary=False, device=torch.device('cpu')):
        super().__init__(state_dim, num_cells, action_dim, hidden_dims, state_space, action_space, non_stationary, device)
        f = MelFleetModel.current
        h = hidden_dims[0]
        # Xun Li let Claude modify (2026-12-22): the destination logits q; the next output is r (was move x, y, go-swap).
        # Xun Li let Claude modify (2026-12-23): the move x, y; the next outputs are s and r (was the 8 logits q).
        self.action_dim = 2
        self.encoder = nn.Linear(f.mu_dim + num_cells, h, bias=False)
        # Xun Li let Claude modify (2026-12-19): + 2, battery level and site share; older checkpoints no longer load.
        self.model[0] = nn.Linear(state_dim + len(f.names) + 2 + h + (1 if non_stationary else 0), h)
        # Xun Li let Claude modify (2026-12-23): + 2, s and r (was + 1, r); older checkpoints no longer load.
        self.model[-2] = nn.Linear(hidden_dims[-1], self.action_dim + 2)
        self.model[-1] = KeepInputTanh()                 # Xun Li let Claude modify (2026-12-22)
        self.reset_weights()
        # Xun Li let Claude modify (2026-12-21): 1b, the go-charge threshold per type and window step (share of
        # the range), learned with the network and started at charge_at.
        self.charge_threshold = nn.Parameter(torch.full((len(f.names), f.num_steps), float(f.charge_at)))

    # Xun Li let Claude modify (2027-01-01): two new methods, which model decides for a vehicle type
    def of_type(self, k):
        """The model that decides for vehicle type k (fleet.policy_model); shared: this one for every type."""
        if MelFleetModel.current.turn['policy_model'] == 'shared':
            return self
        return self.separate_model(k)

    def separate_model(self, k):
        """EMPTY, after step 5: policy_model: separate, one model for each vehicle type."""
        raise NotImplementedError('separate_model comes after step 5')

    # Xun Li let Claude modify (2026-12-22): new method, the outputs start at set values.
    def reset_weights(self):
        """The paper's reset, then in every cell the move starts at x, y = 0 and the reposition logit at
        logit(fleet.reposition_start) (zero weights, set bias). Xun Li let Claude modify (2026-12-23): the stay
        logit s starts at 0, so the start shares are as before (x, y = 0: was q = 0)."""
        super().reset_weights()
        output = self.model[-2]
        # Xun Li let Claude modify (2026-12-23): + 2 (was + 1).
        if output.out_features == self.action_dim + 2:   # once __init__ has set the fleet's output layer
            f = MelFleetModel.current
            start_logit = np.log(f.reposition_start / (1 - f.reposition_start))
            with torch.no_grad():
                output.weight.zero_()                    # Xun Li let Claude modify (2026-12-22): all outputs
                output.bias.zero_()
                output.bias[-1] = float(start_logit)

    def forward(self, states, mu, demand, exploration=None, step=None):
        z = self.encoder(torch.cat([mu, demand], 1))     # the fleet and the demand, once per step
        # Xun Li let Claude modify (2026-12-23): no exploration noise (exploration=None), as for the other outputs.
        actions = super().forward(states, z, demand[:, :0], None, step)
        # Xun Li let Claude modify (2026-12-22): the logits q_1..q_8 and r, before tanh, with no exploration noise
        # (was: move x, y, go-swap and p, with p's logit with charging: policy).
        # Xun Li let Claude modify (2026-12-23): the paper's move x, y (tanh and scaling), then s and r before tanh
        # (was q_1..q_8, s and r, all before tanh).
        return torch.cat([actions[:, :2], self.model[-1].before_tanh[:, 2:]], 1)


# Xun Li let Claude modify (2026-12-18): new function, the config for --fleet_ratio, --fleet_mix and --checkpoint.
def fleet_ratio_config(cfg, folder, k, mix, checkpoint, config_path, charging=None, battery=None):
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
            peak = read_meta(folder)['requests_per_step']['peak']   # Xun Li let Claude modify (2026-12-29)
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
    if battery:    # Xun Li let Claude modify (2026-12-18): --battery on | off, for the charging ablation
        if not cfg.get('fleet'):
            raise SystemExit('--battery needs a config with a fleet: section')
        cfg['fleet']['battery'] = battery == 'on'
        name += f'_battery-{battery}'
    if charging:   # Xun Li let Claude modify (2026-12-18): --charging rule | policy, for the charging ablation
        if not cfg.get('fleet'):
            raise SystemExit('--charging needs a config with a fleet: section')
        cfg['fleet']['charging'] = charging
        name += f'_charge-{charging}'
    if checkpoint:
        cfg['model']['optimizer_cfg']['checkpoint'] = checkpoint
        run = Path(checkpoint).parents[2].name if len(Path(checkpoint).parents) > 2 else Path(checkpoint).stem
        # Xun Li let Claude modify (2026-12-18): + charge-rule / charge-policy among the policy's tags.
        tags = re.findall(r'_(k\d{3}|mix[0-9p]+(?:-[0-9p]+)*|battery-(?:on|off)|charge-(?:rule|policy))(?=_)', run)   # else its run id
        name += '_from-' + ('-'.join(tags) if tags else run.rsplit('_', 1)[-1])
    src = Path(config_path)
    out = (src.parent if src.parent.name == 'generated' else src.parent / 'generated') / f'{name}.yaml'
    body = yaml.safe_dump(cfg, sort_keys=False)
    if out.exists() and out.read_text().split('\n', 2)[-1] == body:   # the same settings: keep the file (and its date)
        return out
    flags = ([f'--fleet_ratio {k:g}'] if k is not None else []) + \
            (['--fleet_mix ' + ' '.join(f'{x:g}' for x in mix)] if mix else []) + \
            ([f'--checkpoint {checkpoint}'] if checkpoint else []) + \
            ([f'--battery {battery}'] if battery else []) + \
            ([f'--charging {charging}'] if charging else [])   # Xun Li let Claude modify (2026-12-18)
    if out.exists():
        print(f'note: {out} is rewritten with other settings')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f'# Generated by adapters/mel_simulator.py on {date.today()} from {src.as_posix()}\n'
                   f'# with {" ".join(flags)}. Regenerate rather than edit.\n' + body)
    return out


# Xun Li let Claude modify (2027-01-01): new function, the config's random_seed.
def set_random_seed(number):
    """EMPTY, later: random_seed in the config, the same random numbers in every run."""
    raise NotImplementedError('random_seed is not coded yet')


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
    # Xun Li let Claude modify (2026-12-18): --charging, who sends vehicles to swap or charge (the charging ablation).
    ap.add_argument('--battery', choices=['on', 'off'], default=None,   # Xun Li let Claude modify (2026-12-18)
                    help='fleet configs: off = no battery for any type (no charging)')
    ap.add_argument('--charging', choices=['rule', 'policy'], default=None,
                    help='fleet configs: rule = sent at charge_at x range, the policy sees no battery; policy = it decides')
    # Xun Li let Claude modify (2026-12-18): --write_config, only write the generated config.
    ap.add_argument('--write_config', action='store_true',
                    help='only write the config of --fleet_ratio / --fleet_mix / --checkpoint / --battery / --charging to generated/, do not run')
    args = ap.parse_args()
    command = ' '.join(['adapters/mel_simulator.py'] + sys.argv[1:])  # Xun Li let Claude modify (2026-12-18): for config.yaml
    cfg = yaml.safe_load(open(args.config))
    folder = Path(cfg['model']['input_data_path'])
    evaluating = cfg['exec_type'] == 'eval'
    config_path = args.config  # Xun Li let Claude modify (2026-12-18): the config main.py runs
    # Xun Li let Claude modify (2026-12-18): + --battery and --charging.
    if args.fleet_ratio is not None or args.fleet_mix or args.checkpoint or args.battery or args.charging:
        config_path = str(fleet_ratio_config(cfg, folder, args.fleet_ratio, args.fleet_mix, args.checkpoint, args.config,
                                             args.charging, args.battery))
        print(f"config {config_path}: {cfg['model']['real_world_matching_cfg']['num_vehicles']} vehicles"
              + (f", types {({n: t['vehicles'] for n, t in cfg['fleet']['types'].items()})}" if cfg.get('fleet') else ''))
    elif args.write_config:
        raise SystemExit('--write_config needs --fleet_ratio, --fleet_mix, --checkpoint, --battery or --charging')
    if args.write_config:   # Xun Li let Claude modify (2026-12-18): written, not run
        return

    if cfg.get('random_seed') is not None:               # Xun Li let Claude modify (2027-01-01)
        set_random_seed(cfg['random_seed'])
    marl.REQUEST_ROWS = MelRequestSimulator.load(folder, args.dates, args.seed, keep=evaluating)
    # Xun Li let Claude modify (2026-12-29): the training and the paper's own test move riders by the OD table
    pooling = ((cfg.get('fleet') or {}).get('pooling') or {}).get('enabled')   # it does not need the OD table
    if not MelRequestSimulator.data.od_table_fits and not (evaluating and cfg.get('fleet')) and not pooling:
        raise SystemExit(f'{folder}: the OD table does not fit the spread riders. Only a test with a fleet can use '
                         'them; the training needs pooling')
    sim.GlobalRequestSimulator = MelRequestSimulator
    # Xun Li let Claude modify (2026-12-16): a config with a fleet: section trains or evaluates the three-population fleet.
    if cfg.get('fleet'):
        rw = cfg['model']['real_world_matching_cfg']
        MelFleetModel(cfg['fleet'], rw['num_vehicles'], rw['num_rounds'])
        envmod.FLEET = MelFleetModel.current
        # Xun Li let Claude modify (2026-12-19): fleet.time_window: the environment keeps only the window's demand and
        # OD steps; a later window starts from its first step's demand.
        fleet = MelFleetModel.current
        if evaluating and fleet.types_in_turn:   # Xun Li let Claude modify (2027-01-01)
            raise SystemExit('fleet.in_turn: the types in turn in the test come in step 3 (docs/in_turn_code_plan.md)')
        if cfg['training']['horizon'] != fleet.num_steps:
            raise SystemExit(f"training.horizon is {cfg['training']['horizon']}; fleet.time_window "
                             f"{cfg['fleet'].get('time_window')} has {fleet.num_steps} steps: "
                             f"set training.horizon: {fleet.num_steps}")
        if fleet.first_step or fleet.num_steps < MelRequestSimulator.data.T:   # Xun Li let Claude modify (2026-12-29)
            original_init = envmod.VehicleRepositioningSimultaneous.__init__

            def windowed(env, *init_args, **init_kwargs):
                original_init(env, *init_args, **init_kwargs)
                env.demand_matrix = env.demand_matrix[fleet.first_step:fleet.first_step + fleet.num_steps]
                if env.origin_destination_matrix.ndim == 3:
                    env.origin_destination_matrix = env.origin_destination_matrix[
                        fleet.first_step:fleet.first_step + fleet.num_steps]
                if fleet.first_step and env.mu_init_type == 'demand':
                    env.mu_init = env.demand_matrix[0].reshape(1, -1).clone()
            envmod.VehicleRepositioningSimultaneous.__init__ = windowed
        if fleet.pooling and not evaluating:   # Xun Li let Claude modify (2026-12-29)
            fleet.make_trips()
        gd.MFPolicy = MelFleetPolicy
        # Xun Li let Claude modify (2026-12-21): fleet.threshold_lr, the go-charge thresholds' own learning rate.
        if cfg['fleet'].get('threshold_lr') and not evaluating:
            original_gd_init = gd.GradientDescent.__init__

            def threshold_lr(trainer, *init_args, **init_kwargs):
                original_gd_init(trainer, *init_args, **init_kwargs)
                threshold = trainer.policy.charge_threshold
                network_group = trainer.policy_optimizer.param_groups[0]
                network_group['params'] = [p for p in network_group['params'] if p is not threshold]
                trainer.policy_optimizer.add_param_group({'params': [threshold], 'lr': cfg['fleet']['threshold_lr']})
            gd.GradientDescent.__init__ = threshold_lr
        # torch.save pickles the policy by its class's module; runpy replaces __main__, so name this file mel_simulator
        sys.modules.setdefault('mel_simulator', sys.modules[__name__])
        MelFleetPolicy.__module__ = 'mel_simulator'
        KeepInputTanh.__module__ = 'mel_simulator'      # Xun Li let Claude modify (2026-12-22)
        if not evaluating:
            # Xun Li let Claude modify (2026-12-18): the training matching by HiGHS (the same problem, faster), in vehicles.
            envmod.OptimalTransport = MelOptimalTransport
            MelOptimalTransport.scale = rw['num_vehicles']
        if evaluating:
            sim.GlobalVehicleSimulator = MelVehicleSimulator
            envmod.GlobalMatchingProcess = MelMatchingProcess
            MelMatchingProcess.side_km = fleet.side_km   # Xun Li let Claude modify (2026-12-29)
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
