# Xun Li let Claude modify (2026-12-29): new file, makes the dataset with spread riders for the pooling. The old dataset
# and its script (adapters/mel_dataset.py) are only read, never changed.
"""Melbourne dataset with spread riders: one row = one rider on one date, with an own minute and an own street point.

In the old dataset, all riders of a record ask at the same point in the same minute. Here (docs/pooling_design.md):

    point 1    riders of a record on a date = Poisson(lam), drawn once
    point 4    minute: random in the record's 30-minute period (08:13 -> 08:00 to 08:29)
    point 5    place: a random street point in the census area (SA1) of the record's start, 0.8-8 km from its station.
               Street points: where AToM's trips of any mode start in this area between 06:00 and 10:00. The chance of a
               point is its share of these trips
    point 6    station and decile: those of the record

Usage (needs numpy, pandas and geopandas, e.g. the fair-feeder-av conda env), once per split. The seeds differ, so the
test riders are no copies of the training riders:

    python -I adapters/mel_dataset_spread.py --data data/melbourne/mel_city_train_0600-2000_share10_FM --seed 1 \
        --scenario mel_city_train_0600-1000_share10_FM_spread --fair_feeder <fair-feeder-av>
    python -I adapters/mel_dataset_spread.py --data data/melbourne/mel_city_test_0600-2000_share10_FM --seed 0 \
        --scenario mel_city_test_0600-1000_share10_FM_spread --fair_feeder <fair-feeder-av>

Writes the same files as adapters/mel_dataset.py into <out_dir>/<scenario>/:

    days.npz                                one row per rider and date, sorted by date and minute
        dates (D,)                          YYYY-MM-DD
        date (N,)                           the rider's date, as its position in dates
        weight (N,)                         1: the row is one rider, nothing is drawn again
        step, minute, fm, irsd_decile, origin_x, origin_y, home_x, home_y, dest_x, dest_y (N,): as in the old dataset
        station_x, station_y (S,)           all stations of the old dataset, also those without a rider in this window
    0pct-u/demand_matrix.npy                the formula of the old dataset, counted with these riders
    0pct-u/origin_destination_matrix.npy    the old table (the steps of the window). It does not fit the spread riders:
    0pct-u/weight_matrix.npy                only for programs that open it. weight_matrix: the old one
    meta.json                               settings and summary
"""
import argparse
import json
import os

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

TRIPS = 'data/melbourne/atom/output_legs.csv.gz'
AREAS = 'data/melbourne/abs/SA1_2016_AUST_shape.zip'
PERIOD_MIN = 30                      # AToM's time bands
NEAREST_KM, FARTHEST_KM = 0.8, 8     # from the street point to the station, straight line


def minutes(hhmm):
    h, m = hhmm.split(':')
    return int(h) * 60 + int(m)


def load_areas(path, square):
    """The census areas (SA1) that touch the square."""
    around = gpd.GeoSeries([box(*square)], crs='EPSG:28355')
    areas = gpd.read_file(f'zip://{path}', bbox=around)
    name = next(column for column in areas.columns if 'MAIN' in column.upper())
    return areas[[name, 'geometry']].rename(columns={name: 'area'}).to_crs('EPSG:28355')


def area_of(x, y, areas):
    """The area of each point ('' = in no area)."""
    points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(x, y), crs='EPSG:28355')
    joined = gpd.sjoin(points, areas, predicate='within')
    return joined['area'].groupby(level=0).first().reindex(points.index).fillna('').astype(str).to_numpy()


def street_points(path, areas, square, start_min, end_min):
    """area, x, y and trips: how many AToM trips start at each point inside the square in this time."""
    legs = pd.read_csv(path, sep=';', usecols=['trip_id', 'dep_time', 'start_x', 'start_y'], dtype={'trip_id': str})
    trips = legs.drop_duplicates('trip_id')                                    # the first leg: where the trip starts
    leaves = pd.to_timedelta(trips['dep_time']).dt.total_seconds() / 60
    x0, y0, x1, y1 = square
    inside = (trips['start_x'] >= x0) & (trips['start_x'] < x1) & (trips['start_y'] >= y0) & (trips['start_y'] < y1)
    trips = trips[(leaves >= start_min) & (leaves < end_min) & inside]
    points = trips.groupby(['start_x', 'start_y']).size().rename('trips').reset_index()
    points['area'] = area_of(points['start_x'], points['start_y'], areas)
    return points[points['area'] != '']


def main():
    ap = argparse.ArgumentParser(description='Old first-mile dataset -> dataset with one row per rider.')
    ap.add_argument('--data', required=True, help='scenario folder of the old dataset, only first mile (--segment FM)')
    ap.add_argument('--scenario', required=True, help='name of the new scenario folder')
    ap.add_argument('--out_dir', default='data/melbourne', help='where the new scenario folder is written')
    ap.add_argument('--fair_feeder', required=True, help=f'fair-feeder-av folder, with {TRIPS} and {AREAS}')
    ap.add_argument('--end', default='10:00', help='window end, HH:MM; the start is that of the old dataset')
    ap.add_argument('--seed', type=int, required=True, help='seed of the riders: 0 for the test data, 1 for training')
    args = ap.parse_args()

    # ---- the old dataset: the records of the window ----
    z = np.load(os.path.join(args.data, 'days.npz'))
    meta = json.load(open(os.path.join(args.data, 'meta.json')))
    if not z['fm'].all():
        raise SystemExit('--data has last-mile records: only a first-mile dataset can be spread')
    start, end, step_min = minutes(meta['window'].split('-')[0]), minutes(args.end), meta['step_min']
    if start % PERIOD_MIN or end % PERIOD_MIN or (end - start) % step_min or not start < end:
        raise SystemExit(f'the window must be whole {PERIOD_MIN}-minute periods and whole steps')
    horizon = (end - start) // step_min
    window = z['step'] < horizon
    columns = ('step', 'minute', 'irsd_decile', 'origin_x', 'origin_y', 'dest_x', 'dest_y')
    old = {name: z[name][window] for name in columns}
    stations = np.unique(np.column_stack((z['dest_x'], z['dest_y'])), axis=0)  # of the whole day, not only the window
    lam, dates = z['lam'][:, window], z['dates']                               # lam: (dates, records)
    records = len(old['step'])
    side, grid = meta['square']['side_m'], meta['square']['grid']
    x0, y0 = meta['square']['center_x'] - side / 2, meta['square']['center_y'] - side / 2
    square = (x0, y0, x0 + side, y0 + side)

    # ---- riders per record and date (point 1), then an own minute for each rider (point 4) ----
    counts = np.random.default_rng(args.seed).poisson(lam)
    date = np.repeat(np.arange(len(dates)), counts.sum(1))
    record = np.repeat(np.tile(np.arange(records), len(dates)), counts.ravel())
    rng = np.random.default_rng([args.seed, 1])                                # an own generator for minute and place
    record_min = start + old['step'] * step_min + old['minute']
    asks = (record_min // PERIOD_MIN * PERIOD_MIN)[record] + rng.integers(0, PERIOD_MIN, len(record))

    # ---- an own street point for each rider (point 5) ----
    areas = load_areas(os.path.join(args.fair_feeder, AREAS), square)
    points = street_points(os.path.join(args.fair_feeder, TRIPS), areas, square, start, end)
    points_in = dict(list(points.groupby('area')))
    record_area = area_of(old['origin_x'], old['origin_y'], areas)
    x, y = old['origin_x'][record], old['origin_y'][record]                    # without a point: the record's own place
    choices = np.zeros(records, int)
    for r in range(records):
        near = points_in.get(record_area[r])
        if near is not None:
            km = np.hypot(near['start_x'] - old['dest_x'][r], near['start_y'] - old['dest_y'][r]) / 1000
            near = near[(km >= NEAREST_KM) & (km <= FARTHEST_KM)]
            choices[r] = len(near)
        if choices[r]:
            mine = np.flatnonzero(record == r)
            pick = rng.choice(len(near), len(mine), p=(near['trips'] / near['trips'].sum()).to_numpy())
            x[mine], y[mine] = near['start_x'].to_numpy()[pick], near['start_y'].to_numpy()[pick]

    # ---- sort by date and minute; the averages per step and cell, as in adapters/mel_dataset.py ----
    order = np.lexsort((asks, date))
    date, record, asks, x, y = date[order], record[order], asks[order], x[order], y[order]
    step, n = (asks - start) // step_min, grid ** 2
    cell = np.floor((x - x0) / side * grid).astype(int) * grid + np.floor((y - y0) / side * grid).astype(int)
    demand = np.bincount(step * n + cell, minlength=horizon * n).reshape(horizon, n) / len(dates)
    old_input, scenario_dir = os.path.join(args.data, '0pct-u'), os.path.join(args.out_dir, args.scenario)
    weight_matrix = np.load(os.path.join(old_input, 'weight_matrix.npy'))
    folder = os.path.join(scenario_dir, '0pct-u')
    os.makedirs(folder)                                                        # stops if the folder is already there
    np.save(os.path.join(folder, 'demand_matrix.npy'),
            np.vstack([demand / meta['fleet_size_L'], demand[:1] / demand[0].sum()]))
    np.save(os.path.join(folder, 'origin_destination_matrix.npy'),
            np.load(os.path.join(old_input, 'origin_destination_matrix.npy'))[:horizon])
    np.save(os.path.join(folder, 'weight_matrix.npy'), weight_matrix)
    np.savez_compressed(os.path.join(scenario_dir, 'days.npz'), dates=dates, date=date,
                        weight=np.ones(len(date), np.uint8), step=step, minute=(asks - start) % step_min,
                        fm=np.ones(len(date), bool), station_x=stations[:, 0], station_y=stations[:, 1],
                        irsd_decile=old['irsd_decile'][record], origin_x=x, origin_y=y, home_x=x, home_y=y,
                        dest_x=old['dest_x'][record], dest_y=old['dest_y'][record])

    # ---- summary ----
    per_date, per_step = np.bincount(date), np.bincount(date * horizon + step, minlength=len(dates) * horizon)
    mean_per_step = demand.sum(1)
    summary = {
        'source': os.path.basename(os.path.normpath(args.data)), 'dates': meta['dates'], 'share': meta['share'],
        'segment': meta['segment'], 'window': f"{meta['window'].split('-')[0]}-{args.end}", 'step_min': step_min,
        'horizon_T': horizon, 'square': meta['square'], 'fleet_size_L': meta['fleet_size_L'],
        'records': records, 'riders': len(date),
        'requests_per_step': {'peak': round(float(mean_per_step.max()), 1),
                              'mean': round(float(mean_per_step.mean()), 1),
                              'busiest_single_date': int(per_step.max())},
        'requests_per_date': {'min': int(per_date.min()), 'mean': round(float(per_date.mean()), 1),
                              'max': int(per_date.max())},
        'spread': {'seed': args.seed, 'period_min': PERIOD_MIN, 'km_from_station': [NEAREST_KM, FARTHEST_KM],
                   'areas_with_riders': len(set(record_area)),
                   'street_points_per_record_median': float(np.median(choices)),
                   'riders_kept_at_the_record_point': round(float((choices[record] == 0).mean()), 4),
                   'riders_in_cells_with_weight_0': round(float((weight_matrix[cell] == 0).mean()), 4)},
        'operational_cells': meta['operational_cells'], 'h_max': meta['h_max'], 'uniform_pct': [0],
        'config': {'training.horizon': horizon, 'model.num_cells': n, 'model.input_data_path': folder}}
    with open(os.path.join(scenario_dir, 'meta.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
