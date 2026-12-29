# Xun Li let Claude modify (2026-12-29): new file, the one place that reads the dataset (moved from mel_simulator.py).
"""The one place that reads the dataset (the days.npz and meta.json that adapters/mel_dataset.py writes).

RiderData is the interface: all other code uses only its values and methods, and never reads the files itself.
RecordRiders is today's dataset. Another dataset is another class with the same methods.
"""
import json
from pathlib import Path

import numpy as np


def read_meta(folder):
    """The meta.json of a config's input folder."""
    return json.load(open(Path(folder).parent / 'meta.json'))


class RiderData:
    """What the simulator and the fleet model may use of a dataset.

    dates                the dates of the dataset; a day is a position in it
    T, step_min          number of steps, minutes per step
    start_min            start of the first step, minutes after midnight
    grid, side           cells per side of the square, its side in m
    fleet_L              the number of vehicles the data's demand is divided by

    A table is a dict of columns: step, minute (inside the step), origin and dest (x, y as shares of the square's side),
    first_mile (True or False), decile (IRSD, nan: none)."""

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
