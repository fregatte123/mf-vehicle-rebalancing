# Xun Li let Claude modify (2026-12-29): new file, the one place that reads the dataset (moved from mel_simulator.py).
"""The one place that reads the dataset (the days.npz and meta.json that adapters/mel_dataset.py writes).

RiderData is the interface: all other code uses only its values and methods, and never reads the files itself.
RecordRiders is today's dataset. Another dataset is another class with the same methods.
Xun Li let Claude modify (2026-12-29): SpreadRiders, the dataset of adapters/mel_dataset_spread.py.
"""
import json
from pathlib import Path

import numpy as np


def read_meta(folder):
    """The meta.json of a config's input folder."""
    return json.load(open(Path(folder).parent / 'meta.json'))


# Xun Li let Claude modify (2026-12-29): new function, the config's data folder is the switch for the spread riders.
def open_dataset(folder, rng):
    """The dataset of a config's input folder: only the spread riders have a date in every row."""
    spread = 'date' in np.load(Path(folder).parent / 'days.npz').files
    return SpreadRiders(folder) if spread else RecordRiders(folder, rng)


class RiderData:
    """What the simulator and the fleet model may use of a dataset.

    dates                the dates of the dataset; a day is a position in it
    T, step_min          number of steps, minutes per step
    start_min            start of the first step, minutes after midnight
    grid, side           cells per side of the square, its side in m
    fleet_L              the number of vehicles the data's demand is divided by

    A table is a dict of columns: step, minute (inside the step), origin and dest (x, y as shares of the square's side),
    first_mile (True or False), decile (IRSD, nan: none)."""

    # Xun Li let Claude modify (2026-12-29)
    od_table_fits = True                   # the folder's origin_destination_matrix.npy counts the same riders
    more_stations = np.empty((0, 2))       # stations to add to those of the riders (x, y as shares of the side)

    def __init__(self, folder):
        meta = read_meta(folder)
        square = meta['square']
        self.x0, self.y0 = square['center_x'] - square['side_m'] / 2, square['center_y'] - square['side_m'] / 2
        self.side, self.grid = square['side_m'], square['grid']
        self.T, self.step_min = meta['horizon_T'], meta['step_min']
        self.fleet_L = meta['fleet_size_L']
        start_hour, start_minute = meta['window'].split('-')[0].split(':')
        self.start_min = int(start_hour) * 60 + int(start_minute)

    def to_square(self, x, y):
        """Metres on the map -> (x, y) as shares of the square's side."""
        return np.column_stack(((x - self.x0) / self.side, (y - self.y0) / self.side))

    def riders_of_date(self, day):
        """Table with one row per rider of this day, and the column row: its row in average_riders()."""
        raise NotImplementedError

    def average_riders(self):
        """Table with one row per row of the dataset, and the column riders: its mean riders per date."""
        raise NotImplementedError

    def most_riders(self, days):
        """The most riders one step of these days can get."""
        raise NotImplementedError


class RecordRiders(RiderData):
    """Today's dataset: one row per record, with its mean number of riders on every date."""

    def __init__(self, folder, rng):
        super().__init__(folder)
        z = np.load(Path(folder).parent / 'days.npz')
        self.rng, self.dates, self.lam = rng, z['dates'], z['lam']      # lam: (dates, records)
        self.records = {'step': z['step'], 'minute': z['minute'], 'origin': self.to_square(z['origin_x'], z['origin_y'])}
        if 'dest_x' in z:
            self.records['dest'] = self.to_square(z['dest_x'], z['dest_y'])
        for name, column in (('first_mile', 'fm'), ('decile', 'irsd_decile')):
            if column in z:
                self.records[name] = z[column]

    def riders_of_date(self, day):
        """Draws each record's number of riders, Poisson(lam): the riders are copies of the record."""
        row = np.repeat(np.arange(len(self.records['step'])), self.rng.poisson(self.lam[day]))
        return {'row': row, **{name: column[row] for name, column in self.records.items()}}

    def average_riders(self):
        return {'riders': self.lam.mean(0), **self.records}

    def most_riders(self, days):
        """The busiest expected step plus Poisson headroom."""
        busiest = max(np.bincount(self.records['step'], w, self.T).max() for w in self.lam[np.unique(days)])
        return int(np.ceil(busiest + 6 * np.sqrt(busiest)))


# Xun Li let Claude modify (2026-12-29): new class, the dataset with spread riders (docs/pooling_design.md, point 57).
class SpreadRiders(RiderData):
    """One row per rider and date, sorted by date. Every rider is used exactly once: nothing is drawn here."""

    od_table_fits = False

    def __init__(self, folder):
        super().__init__(folder)
        z = np.load(Path(folder).parent / 'days.npz')
        self.dates = z['dates']
        self.first_row = np.searchsorted(z['date'], np.arange(len(self.dates) + 1))   # of each date
        self.riders = {'step': z['step'], 'minute': z['minute'], 'first_mile': z['fm'], 'decile': z['irsd_decile'],
                       'origin': self.to_square(z['origin_x'], z['origin_y']),
                       'dest': self.to_square(z['dest_x'], z['dest_y'])}
        self.more_stations = self.to_square(z['station_x'], z['station_y'])

    def riders_of_date(self, day):
        row = np.arange(self.first_row[day], self.first_row[day + 1])
        return {'row': row, **{name: column[row] for name, column in self.riders.items()}}

    def average_riders(self):
        return {'riders': np.full(len(self.riders['step']), 1 / len(self.dates)), **self.riders}

    def most_riders(self, days):
        return int(max(np.bincount(self.riders_of_date(day)['step']).max() for day in np.unique(days)))
