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
"""
import argparse
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import yaml

import safe_mf.alg.safe_mf_marl as marl
import safe_mf.models.matching_simulators as sim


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


def main():
    ap = argparse.ArgumentParser(description='Run a training or evaluation config, replaying real dates.')
    ap.add_argument('--config', required=True, help='a training (exec_type: train) or evaluation (exec_type: eval) config')
    ap.add_argument('--dates', nargs='*', default=None, help='dates (YYYY-MM-DD) the days take in turn (default: random order)')
    ap.add_argument('--seed', type=int, default=0, help='seed of the date order and request counts')
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    folder = Path(cfg['model']['input_data_path'])
    evaluating = cfg['exec_type'] == 'eval'

    marl.REQUEST_ROWS = MelRequestSimulator.load(folder, args.dates, args.seed, keep=evaluating)
    sim.GlobalRequestSimulator = MelRequestSimulator
    sys.argv = ['safe_mf/main.py', '--config', args.config]
    runpy.run_path('safe_mf/main.py', run_name='__main__')

    if evaluating:
        results = Path(cfg['eval_logdir'].split('/')[-1]) / f"{Path(args.config).stem}_{cfg['run_id']}" / folder.parent.name / folder.name
        MelRequestSimulator.save(results, max(int(p.stem[len('requests'):]) for p in results.glob('requests*.npy')))
    else:
        print(f'{MelRequestSimulator.calls} request steps on {len(MelRequestSimulator.days)} replayed training dates')


if __name__ == '__main__':
    main()
