# Xun Li let Claude modify (2026-12-29): new file, the groups of riders who share a vehicle.
"""Pooling: which riders can share a vehicle, and in which order they are picked up.

The training and the test use the same functions. This file knows nothing about the matching and the simulator.

A group is the list of the stops of its vehicle, in driving order: the pickups, then the station. Places are in km,
minutes are counted from the start of the 20-minute step.

The numbers in brackets, such as (7), are the formula lines of docs/pooling_design.md, section 2.0. Their symbols:
    u               a rider
    t_u, o_u, s_u   minute when rider u asks, start point, station    rider.asked, (rider.x, rider.y), rider.station
    g               a group of n riders to the same station s         stops
    u_p             the rider at place p of the route, p = 1 ... n
    A_p             minute when u_p is picked up                      stop.minute
    E(g)            minute when the vehicle is at the station         stops[-1].minute
    Tc(g)           minute when the group closes                      closes
    k               vehicle type, with Q_k seats and speed_k          rules.seats, rules.speed
    R               assumed distance to the first rider, 0.834 km     rules.first_km
    dist(a, b)      straight line from a to b in km                   hypot
"""
from collections import Counter
from math import ceil, hypot
from typing import NamedTuple

import numpy as np
from scipy.sparse import coo_matrix

TINY = 1e-9   # rounding errors must not break a limit or decide between two equal places


class Rules(NamedTuple):
    """The settings of one vehicle type."""
    seats: int                    # Q_k (10)
    speed: float                  # speed_k, km per minute
    least_riders: int = 1         # 4 for a shuttle: the smallest group it takes
    open_minutes: float = 10      # riders can join for 10 minutes after the first request (4), (5)
    longest_wait: float = 10      # from asking to the pickup (12)
    longest_detour: float = 5     # own ride minus the direct ride (13)
    first_km: float = 0.834       # assumed distance to the first rider, the matching radius R (6)


class Rider(NamedTuple):
    id: int
    asked: float                  # minute
    x: float
    y: float
    station: tuple                # x, y


class Stop(NamedTuple):
    x: float
    y: float
    minute: float                 # when the vehicle is there
    rider: Rider = None           # None: the station, or a point where the vehicle turned


def riders_in_order(ids, minutes, origin, dest, side_km):
    """Rider records in the order of asking. origin and dest: x, y as shares of the square's side.

    (1) T = (t_1, ..., t_N) with t_1 <= t_2 <= ... <= t_N,  (2) O = (o_1, ..., o_N),  (3) S = (s_1, ..., s_N)"""
    origin, station = (origin * side_km).tolist(), (np.round(dest, 6) * side_km).tolist()
    return [Rider(int(ids[i]), float(minutes[i]), *origin[i], tuple(station[i]))
            for i in np.argsort(minutes, kind='stable')]


def riders_of(stops):
    return [stop.rider for stop in stops if stop.rider]


def drive(x, y, minute, riders, rules):
    """The stops of a vehicle that is at x, y in this minute, picks up the riders in this order and drives to their
    station, without a stop time."""
    stops = []
    # (7) A_(p+1) = A_p + dist(o_(u_p), o_(u_(p+1))) / speed_k
    for rider in riders:
        minute += hypot(rider.x - x, rider.y - y) / rules.speed
        x, y = rider.x, rider.y
        stops.append(Stop(x, y, minute, rider))
    # (8) E(g) = A_n + dist(o_(u_n), s) / speed_k
    station = riders[-1].station
    minute += hypot(station[0] - x, station[1] - y) / rules.speed
    return stops + [Stop(*station, minute)]


def keeps_limits(stops, rules):
    """Every rider is picked up in time and has a short detour. For every p = 1 ... n:

    (12) A_p - t_(u_p) <= 10
    (13) E(g) - A_p - dist(o_(u_p), s) / speed_k <= 5"""
    station = stops[-1]
    for stop in stops:
        if stop.rider:
            direct = hypot(station.x - stop.x, station.y - stop.y) / rules.speed   # dist(o_(u_p), s) / speed_k
            if (stop.minute - stop.rider.asked > rules.longest_wait + TINY
                    or station.minute - stop.minute - direct > rules.longest_detour + TINY):
                return False
    return True


def best_place(stops, rider, now, rules):
    """The best place for a new rider u in a group g to the same station. Returns (minutes the trip gets longer, the new
    stops), or None if there is no allowed place.

    insert(g, pos, u) is group g with rider u at place pos of the route; the order of the old riders stays.
    (14) allowed places: now < Tc(g), pos > number of p with A_p <= now, and insert(g, pos, u) keeps (10)-(13)
    (15) best place: the allowed pos with the smallest E(insert(g, pos, u)) - E(g)
         This is the same as the smallest L(insert(g, pos, u)) - L(g) with (9) L(g) = E(g) - A_1, because A_1 stays.
    now is t_u when the groups are made. When u joins a driving vehicle in the test (51), it is the current minute."""
    riders = riders_of(stops)
    # (4), (5) Tc(g) = min(min over u in g of t_u + 10, 20). The 20 needs no check: all riders are of one step.
    closes = min(r.asked for r in riders) + rules.open_minutes
    # (10) n <= Q_k with the new rider, (14) now < Tc(g), and the vehicle is not yet at the station: now < E(g)
    if len(riders) >= rules.seats or now >= min(closes, stops[-1].minute):
        return None
    passed = [stop for stop in stops if stop.minute <= now]                    # A_p <= now: already picked up
    to_come = riders_of(stops[len(passed):])
    # (7) The vehicle turns at once: y = last + (now - A_last) / (A_next - A_last) * (next - last)
    if passed:
        last, following = passed[-1], stops[len(passed)]
        part = (now - last.minute) / (following.minute - last.minute)
        turn = Stop(last.x + part * (following.x - last.x), last.y + part * (following.y - last.y), now)
        passed = passed + [turn]
    best = None
    for place in range(len(to_come) + 1):
        order = to_come[:place] + [rider] + to_come[place:]
        if passed:
            new = passed + drive(turn.x, turn.y, now, order, rules)   # (7) A_(p+1) = now + dist(y, o_u) / speed_k
        else:                     # nobody is picked up yet: the first pickup keeps its minute A_1 (6)
            new = drive(order[0].x, order[0].y, stops[0].minute, order, rules)
        longer = new[-1].minute - stops[-1].minute                    # (15) E(insert(g, pos, u)) - E(g)
        if (best is None or longer < best[0] - TINY) and keeps_limits(new, rules):
            best = longer, new
    return best


def make_groups(riders, rules, start=None):
    """The groups of one vehicle type k from the riders of one step, in the order of asking.

    C_u is the set of all allowed places (14) for rider u, (g*, pos*) the best of them (15).
    (16) Groups_u = (Groups_(u-1) without g*) + insert(g*, pos*, u)    if C_u is not empty
    (17) Groups_u = Groups_(u-1) + the new group (u)                   if C_u is empty

    start: the minute when the vehicles start. The first pickup is at
    (6)  A_1 = min over u in g of t_u + R / speed_k    training, start = None: the vehicle starts at the first request
    (50) A_1 = m + R / speed_k                         test, start = m: the current minute"""
    # (11) s_(u_p) = s for every p: one station per group, so each station has its own list of groups. The group that
    # opened first is the first in the list; it is chosen if two places are equally good (15).
    groups_to = {}
    for rider in riders:
        groups = groups_to.setdefault(rider.station, [])
        best = None
        for i, stops in enumerate(groups):
            found = best_place(stops, rider, rider.asked, rules)
            if found and (best is None or found[0] < best[0] - TINY):
                best = found[0], i, found[1]
        if best:                  # (16)
            groups[best[1]] = best[2]
        else:                     # (17), with (6) or (50)
            first_pickup = (rider.asked if start is None else start) + rules.first_km / rules.speed
            groups.append(drive(rider.x, rider.y, first_pickup, [rider], rules))
    return [stops for groups in groups_to.values() for stops in groups]


def group_table(data, types, cell_of, vehicles):
    """The training groups of all dates as averages. data: a dataset of adapters/mel_riders.py; types: the Rules of each
    vehicle type; cell_of: x, y as shares -> cell; vehicles: the size of the fleet.

    G^k_js = all groups of type k in one step, over all dates, with the first pickup in cell j and station s (shuttle:
    only groups with 4 or more riders). |G| = number of groups. c_r(g) = riders of group g who start in cell r.
    (19) delta_rs = D_rs / vehicles                               D_rs = riders per date from cell r to station s
    (20) a^k_jrs = (sum over g in G^k_js of c_r(g)) / |G^k_js|
    (21) n^k_js = sum over r of a^k_jrs                           the sum of one row of riders
    (22) z_js = |G^k_js| / (dates * vehicles)
    (44) theta(g) = ceil(E(g) / 20) - 1                           step starts the vehicle misses
         late^k_js(theta) = number of g in G^k_js with theta(g) = theta / |G^k_js|
    (46) km^k_js = (sum over g in G^k_js of (E(g) - min over u in g of t_u) * speed_k) / |G^k_js|

    Returns the stations (x, y as shares) and one dict per step. Its rows are the possible trips: vehicle type, cell
    of the first pickup, station.
        type, cell, station   of each trip (numbers)
        groups                groups per date / vehicles (z), for every vehicle type
        riders                average riders per trip from each start cell (a), a sparse matrix (trips, cells)
        km                    average length of the whole route
        late                  share of the groups that miss theta = 0, 1, 2, ... step starts, (trips, most + 1)
        demand                riders who ask per date / vehicles (delta), (cells, stations)"""
    side_km, dates = data.side / 1000, len(data.dates)
    stations = np.unique(np.round(data.average_riders()['dest'], 6), axis=0)
    station_number = {tuple(xy): s for s, xy in enumerate((stations * side_km).tolist())}
    cells = data.grid ** 2
    demand = np.zeros((data.T, cells, len(stations)))
    # per step: (type, cell, station) -> number of groups, sum of km, riders per start cell, groups per missed starts
    trips = [{} for _ in range(data.T)]
    for day in range(dates):
        table = data.riders_of_date(day)
        cell = cell_of(table['origin'])
        for step in range(data.T):
            ids = np.flatnonzero(table['step'] == step)
            riders = riders_in_order(ids, table['minute'][ids], table['origin'][ids], table['dest'][ids], side_km)
            for rider in riders:
                demand[step, cell[rider.id], station_number[rider.station]] += 1             # (19)
            for k, rules in enumerate(types):
                for stops in make_groups(riders, rules):
                    group = riders_of(stops)
                    if len(group) < rules.least_riders:
                        continue
                    arrival, first_request = stops[-1].minute, min(r.asked for r in group)
                    trip = trips[step].setdefault((k, cell[group[0].id], station_number[group[0].station]),
                                                  [0, 0.0, Counter(), Counter()])
                    trip[0] += 1                                                             # |G^k_js|
                    trip[1] += (arrival - first_request) * rules.speed                       # (46)
                    trip[2].update(cell[r.id] for r in group)                                # (20) c_r(g)
                    trip[3][ceil(arrival / data.step_min - TINY) - 1] += 1                   # (44) theta(g)
    most = max((late for step in trips for trip in step.values() for late in trip[3]), default=0)
    out = []
    for step in range(data.T):
        keys = sorted(trips[step])
        found = [trips[step][key] for key in keys]
        groups = np.array([trip[0] for trip in found], float)
        # (20) one entry per trip and start cell r: (row of the trip, r, a^k_jrs)
        entries = [(row, r, n / trip[0]) for row, trip in enumerate(found) for r, n in sorted(trip[2].items())]
        row, r, share = np.array(entries, float).reshape(-1, 3).T
        k, j, s = np.array(keys, int).reshape(-1, 3).T
        out.append({'type': k, 'cell': j, 'station': s, 'groups': groups / dates / vehicles,                 # (22)
                    'riders': coo_matrix((share, (row.astype(int), r.astype(int))), shape=(len(keys), cells)).tocsr(),
                    'km': np.array([trip[1] for trip in found]) / groups,                                    # (46)
                    'late': np.array([[trip[3][late] / trip[0] for late in range(most + 1)] for trip in found]),
                    'demand': demand[step] / dates / vehicles})                                              # (19)
    return stations, out
