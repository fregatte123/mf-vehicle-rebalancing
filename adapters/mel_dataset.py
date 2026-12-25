# Xun Li let Claude modify (2026-12-15): new file, replaces adapters/mel_demand.py and adapters/mel_days.py. Builds the
# Melbourne dataset in one run per split: days.npz (the requests of each trip record on each date), replayed by
# adapters/mel_simulator.py, and the model's input files (the average over the dates).
"""Melbourne dataset: fair-feeder-av whole-city daily feeder demand -> days.npz and this model's input files.

Usage (needs numpy and pandas, e.g. the fair-feeder-av conda env), once per split:

    python -I adapters/mel_dataset.py --demand_dir <fair-feeder-av>/outputs/melbourne/step2_whole_daily_city/train \
        --scenario mel_city_train_0600-2000_share10
    python -I adapters/mel_dataset.py --demand_dir <fair-feeder-av>/outputs/melbourne/step2_whole_daily_city/test \
        --scenario mel_city_test_0600-2000_share10 --fleet_size 3900 \
        --weight_matrix data/melbourne/mel_city_train_0600-2000_share10/0pct-u/weight_matrix.npy

Every <date>.csv holds the same trip records (OD points, start time); only `weight`, the riders a record stands for
on that date, changes. A record is kept if it starts in the time window and both its ends are in the square.
Writes into <out_dir>/<scenario>/:

    days.npz                                the requests, replayed by adapters/mel_simulator.py
        dates (D,)                          YYYY-MM-DD
        lam (D, M)                          expected requests of each kept record on each date: weight x --share
        step, minute (M,)                   20-min step of start_time, and its whole minute within the step
        fm (M,)                             True = first mile (home -> station), False = last mile (station -> home)
        irsd_decile (M,)                    IRSD decile of the home SA1 (NaN = no decile)
        origin_x, origin_y (M,)             where the request starts (EPSG:28355): FM the home, LM the station
        home_x, home_y (M,)                 the home end (EPSG:28355)
        dest_x, dest_y (M,)                 where the trip ends (EPSG:28355): FM the station, LM the home
    <N>pct-u/demand_matrix.npy              (T+1, G*G) rows 0..T-1: mean requests per cell and step over the dates,
                                            divided by the fleet size L (the policy's forecast); row T: mu_0
    <N>pct-u/origin_destination_matrix.npy  (T, G*G, G*G) float32: share of step-t requests from cell o going to each cell
    <N>pct-u/weight_matrix.npy              (G*G,) 1 = operational cell (holds a trip end at any time of day), else 0
    meta.json                               settings and summary; set model.input_data_path to one <N>pct-u folder

Conventions of safe_mf/envs/vehicle_repositioning_simultaneous.py: the square of side --side_m around (--center_x,
--center_y) is the unit square, split into G x G cells, cell index = x_idx * G + y_idx (the 13.9 km default is the
paper's, so control_std and the matching radius keep their physical meaning). mu_0 = a*U + (1 - a)*delta_0 (paper
Eq. 24), a = N/100, U uniform over the operational cells, delta_0 the normalised step-0 demand. An OD row without
requests keeps its vehicles in place (self-loop). Fleet size L = --fleet_ratio x the busiest step's mean requests,
rounded to 100 (the paper ran 18,000 vehicles for about 14,000 requests). For the test split, pass the training L
(--fleet_size) and the training --weight_matrix.
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import pandas as pd

RECORD = ['trip_id', 'segment', 'sa1', 'irsd_decile', 'start_x', 'start_y', 'end_x', 'end_y', 'start_time']


def minutes(hhmm):
    h, m = hhmm.split(':')
    return int(h) * 60 + int(m)


def to_cells(x, y, x0, y0, side, grid):
    """Cell index (x_idx * grid + y_idx) of EPSG:28355 points, and whether they are inside the square."""
    u = (x - x0) / side
    v = (y - y0) / side
    inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    i = np.clip(np.floor(u * grid).astype(int), 0, grid - 1)
    j = np.clip(np.floor(v * grid).astype(int), 0, grid - 1)
    return i * grid + j, inside


def main():
    ap = argparse.ArgumentParser(description='Melbourne feeder demand -> days.npz and the model input files.')
    ap.add_argument('--demand_dir', required=True, help='folder of <date>.csv files from fair-feeder-av')
    ap.add_argument('--out_dir', default='data/melbourne', help='where scenario folders are written')
    ap.add_argument('--scenario', required=True, help='scenario folder name')
    ap.add_argument('--dates', nargs='*', default=None, help='only these dates, YYYY-MM-DD (default: all files)')
    ap.add_argument('--share', type=float, default=0.10, help='AV share p: requests = weight x share')
    # Xun Li let Claude modify (2026-12-25): keep only first-mile (FM) or last-mile (LM) trips
    ap.add_argument('--segment', choices=['FM', 'LM'], default=None, help='trips to keep (default: both)')
    ap.add_argument('--start', default='06:00', help='window start, HH:MM')
    ap.add_argument('--end', default='20:00', help='window end, HH:MM')
    ap.add_argument('--step_min', type=int, default=20, help='minutes per step')
    ap.add_argument('--center_x', type=float, default=322_000, help='square centre, EPSG:28355 easting (CBD)')
    ap.add_argument('--center_y', type=float, default=5_812_000, help='square centre, EPSG:28355 northing (CBD)')
    ap.add_argument('--side_m', type=float, default=13_900, help='square side in metres')
    ap.add_argument('--grid', type=int, default=25, help='cells per side')
    ap.add_argument('--fleet_ratio', type=float, default=18_000 / 14_000, help='vehicles per peak-step request')
    ap.add_argument('--fleet_size', type=int, default=None, help='fixed fleet size L (overrides --fleet_ratio)')
    ap.add_argument('--uniform_pct', type=int, nargs='+', default=[0], help='%% of vehicles placed uniformly at t=0')
    ap.add_argument('--weight_matrix', default=None, help='reuse this weight_matrix.npy (e.g. the training one)')
    args = ap.parse_args()

    # ---- the dates: the same records, a weight per date ----
    files = sorted(glob.glob(os.path.join(args.demand_dir, '*.csv')))
    if args.dates:
        files = [f for f in files if os.path.basename(f)[:-4] in set(args.dates)]
    if not files:
        raise SystemExit(f'no demand files found in {args.demand_dir}')
    df = pd.read_csv(files[0], usecols=RECORD + ['weight'])
    weights = [df['weight'].to_numpy()]
    for f in files[1:]:
        other = pd.read_csv(f, usecols=RECORD + ['weight'])
        if not other[RECORD].equals(df[RECORD]):
            raise SystemExit(f'{os.path.basename(f)} holds other trip records than {os.path.basename(files[0])}')
        weights.append(other['weight'].to_numpy())
    dates = [os.path.basename(f)[:-4] for f in files]
    lam_all = np.stack(weights) * args.share                  # (D, rows): expected requests of each row on each date

    # ---- kept records: start in the time window, both ends in the square ----
    grid, side, n = args.grid, args.side_m, args.grid ** 2
    x0, y0 = args.center_x - side / 2, args.center_y - side / 2
    o, o_in = to_cells(df['start_x'].to_numpy(), df['start_y'].to_numpy(), x0, y0, side, grid)
    d, d_in = to_cells(df['end_x'].to_numpy(), df['end_y'].to_numpy(), x0, y0, side, grid)
    s0, s1, step = minutes(args.start), minutes(args.end), args.step_min
    if s1 <= s0 or (s1 - s0) % step:
        raise SystemExit('the window must be a positive whole number of steps')
    horizon = (s1 - s0) // step
    t_min = pd.to_timedelta(df['start_time']).dt.total_seconds().to_numpy() / 60
    in_time = (t_min >= s0) & (t_min < s1)
    keep = in_time & o_in & d_in
    if args.segment:   # Xun Li let Claude modify (2026-12-25)
        keep &= (df['segment'] == args.segment).to_numpy()
    since = t_min[keep] - s0
    t, o_k, d_k = np.floor(since / step).astype(int), o[keep], d[keep]
    lam = lam_all[:, keep]                                    # (D, M)
    riders = lam.mean(0)                                      # mean requests of each kept record per date

    # ---- average requests per step and cell, and their destinations ----
    req = np.bincount(t * n + o_k, weights=riders, minlength=horizon * n).reshape(horizon, n)
    flows = np.bincount((t * n + o_k) * n + d_k, weights=riders, minlength=horizon * n * n).reshape(horizon, n, n)
    out_rows = flows.sum(axis=2, keepdims=True)
    od = np.divide(flows, out_rows, out=np.zeros_like(flows), where=out_rows > 0)
    t_empty, o_empty = np.nonzero(out_rows[..., 0] == 0)
    od[t_empty, o_empty, o_empty] = 1.0
    od = od.astype(np.float32)
    del flows

    # ---- operational cells ----
    if args.weight_matrix:
        weight = np.load(args.weight_matrix).astype(float)
        if weight.shape != (n,):
            raise SystemExit(f'--weight_matrix has shape {weight.shape}, expected ({n},)')
    else:
        weight = np.zeros(n)
        weight[np.unique(np.r_[o[o_in], d[d_in]])] = 1.0
    off_grid = req[:, weight == 0].sum() / req.sum()
    if off_grid > 0:
        print(f'warning: {off_grid:.2%} of requests start in cells with weight 0')

    # ---- fleet size, mu_0 and the files ----
    peak = req.sum(axis=1).max()
    fleet = args.fleet_size or int(round(args.fleet_ratio * peak / 100) * 100)
    uniform, delta_0 = weight / weight.sum(), req[0] / req[0].sum()
    scenario_dir = os.path.join(args.out_dir, args.scenario)
    for pct in args.uniform_pct:
        mu_0 = pct / 100 * uniform + (1 - pct / 100) * delta_0
        folder = os.path.join(scenario_dir, f'{pct}pct-u')
        os.makedirs(folder, exist_ok=True)
        np.save(os.path.join(folder, 'demand_matrix.npy'), np.vstack([req / fleet, mu_0[None]]))
        np.save(os.path.join(folder, 'origin_destination_matrix.npy'), od)
        np.save(os.path.join(folder, 'weight_matrix.npy'), weight)

    kept = df[keep]
    fm = (kept['segment'] == 'FM').to_numpy()
    home_x = np.where(fm, kept['start_x'], kept['end_x'])
    home_y = np.where(fm, kept['start_y'], kept['end_y'])
    np.savez_compressed(os.path.join(scenario_dir, 'days.npz'), dates=np.array(dates), lam=lam.astype(np.float32),
                        step=t, minute=np.floor(since % step).astype(int), fm=fm,
                        irsd_decile=kept['irsd_decile'].to_numpy(dtype=float),
                        origin_x=kept['start_x'].to_numpy(), origin_y=kept['start_y'].to_numpy(), home_x=home_x, home_y=home_y,
                        dest_x=kept['end_x'].to_numpy(), dest_y=kept['end_y'].to_numpy())
    # Xun Li let Claude modify (2026-12-16): dest_x, dest_y added (each record's own trip end, for the fleet evaluation).

    # ---- summary ----
    per_date = lam.sum(1)
    busiest = max(np.bincount(t, w, horizon).max() for w in lam)
    meta = {
        'source': os.path.join(*os.path.normpath(args.demand_dir).split(os.sep)[-2:]),
        'dates': {'count': len(dates), 'first': dates[0], 'last': dates[-1]},
        'share': args.share,
        'segment': args.segment or 'FM+LM',   # Xun Li let Claude modify (2026-12-25)
        'window': f'{args.start}-{args.end}', 'step_min': step, 'horizon_T': horizon,
        'square': {'center_x': args.center_x, 'center_y': args.center_y, 'side_m': side,
                   'grid': grid, 'cell_m': side / grid, 'crs': 'EPSG:28355'},
        'fleet_size_L': fleet,
        'records': int(keep.sum()),
        'requests_per_step': {'peak': round(float(peak), 1), 'mean': round(float(req.sum(axis=1).mean()), 1),
                              'busiest_single_date': round(float(busiest), 1)},
        'requests_per_date': {'min': round(float(per_date.min()), 1), 'mean': round(float(per_date.mean()), 1),
                              'max': round(float(per_date.max()), 1)},
        'kept_share_of_window_requests': round(float(req.sum() / lam_all.mean(0)[in_time].sum()), 4),
        'kept_share_of_day_requests': round(float(req.sum() / lam_all.mean(0).sum()), 4),
        'operational_cells': int(weight.sum()), 'h_max': round(math.log(weight.sum()), 4),
        'uniform_pct': args.uniform_pct,
        'config': {'training.horizon': horizon, 'model.num_cells': n, 'model.num_agents (eval)': fleet,
                   'model.real_world_matching_cfg.num_vehicles': fleet,
                   'model.input_data_path': os.path.join(scenario_dir, '<N>pct-u')},
    }
    with open(os.path.join(scenario_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
