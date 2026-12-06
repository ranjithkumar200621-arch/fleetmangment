#!/usr/bin/env python3
"""Standalone BusBuddy fleet planner. Python 3.10+; CSV and demo need no packages.

Examples:
  python model.py
  python model.py --source csv --data-dir ~/fleet_management/data --hour 8
  python model.py --source demo --data-dir ~/fleet_management/data --route 153
  python model.py --source mysql --route 153 --hour 8 --cycle-minutes 90

MySQL: install mysql-connector-python. Set MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE,
and optionally MYSQL_HOST / MYSQL_PORT. Use a read-only account. The MySQL adapter
uses route_stops, bus_stops, and tickets from BusBuddy's electronic ticket machine.
Add --dummy-tickets to use database stop sequences with generated tickets.

One valid ticket represents one passenger. Demand is attributed to its boarding hour:
each journey counts once on each segment ridden. Totals are hourly planning proxies,
not observed onboard loads. A day with tickets is assumed to have complete reporting
during the selected hour on the selected routes. Supply complete service days.
"""

import argparse
import csv
import math
import os
import random
import sys
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import mean, median


def read_routes(rows):
    """Index unique stops in order within each route and direction."""
    routes = defaultdict(list)
    for route, direction, order, stop, name in rows:
        routes[str(route), str(direction)].append((int(order), str(stop), str(name)))
    for key, stops in routes.items():
        stops.sort()
        if (len(stops) < 2 or len({s[0] for s in stops}) != len(stops)
                or len({s[1] for s in stops}) != len(stops)):
            raise ValueError(f"Ambiguous or incomplete stop sequence for {key}.")
    if not routes:
        raise ValueError("No matching route stops.")
    return routes


def csv_routes(folder, route):
    with (folder / 'routes.csv').open(encoding='utf-8-sig', newline='') as f:
        return read_routes((r['route_id'], r['direction'], r['stop_order'],
                            r['stop_id'], r['stop_name']) for r in csv.DictReader(f)
                           if route is None or r['route_id'] == route)


def csv_tickets(folder):
    with (folder / 'passenger_journeys.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            yield (row['route_id'], row['boarding_stop_id'], row['destination_stop_id'],
                   row['issue_time'], row['status'])


def demo_routes(route):
    names = ['Depot', 'Market', 'College', 'Station']
    return read_routes((r, d, i, f'{d}-{i}', name)
                       for r in ('Demo-A', 'Demo-B') if route in (None, r)
                       for d in ('Outbound', 'Inbound')
                       for i, name in enumerate(names if d == 'Outbound' else names[::-1]))


def dummy_tickets(routes, hour):
    rng = random.Random(42)
    for day_offset in range(35):
        day = date(2026, 8, 3) + timedelta(days=day_offset)
        for (route, direction), stops in sorted(routes.items()):
            base = 95 if 7 <= hour <= 9 or 16 <= hour <= 18 else 38
            count = round(base * (0.6 if day.weekday() >= 5 else 1) * rng.uniform(.8, 1.2))
            for _ in range(count):
                start = rng.randrange(len(stops) - 1)
                end = rng.randrange(start + 1, len(stops))
                issued = datetime(day.year, day.month, day.day, hour, rng.randrange(60))
                yield route, stops[start][1], stops[end][1], issued, 'completed'


def aggregate(routes, rows, hour):
    """Stop differences avoid expanding every ticket into a list of segments."""
    index = defaultdict(dict)
    for key, stops in routes.items():
        for i, (_, stop, _) in enumerate(stops):
            index[key[0], stop][key] = i
    route_ids = {key[0] for key in routes}
    days, counts, skipped = set(), defaultdict(Counter), Counter()
    for route, origin, dest, timestamp, status in rows:
        route = str(route)
        if route not in route_ids:
            continue
        if str(status).lower() not in {'active', 'completed'}:
            skipped['other status'] += 1
            continue
        try:
            stamp = timestamp if isinstance(timestamp, datetime) else datetime.fromisoformat(str(timestamp))
        except ValueError:
            skipped['invalid time'] += 1
            continue
        starts, ends = index.get((route, str(origin)), {}), index.get((route, str(dest)), {})
        matches = [key for key in starts.keys() & ends.keys() if starts[key] < ends[key]]
        if len(matches) != 1:
            skipped['unmatched or ambiguous stops/direction'] += 1
            continue
        day = stamp.date()
        days.add(day)
        if stamp.hour == hour:
            key = matches[0]
            delta = counts[day, key]
            delta[starts[key]] += 1
            delta[ends[key]] -= 1
    if skipped:
        print('Excluded tickets:', dict(skipped), file=sys.stderr)
    if not counts:
        raise ValueError('No usable tickets in the selected hour. Check stops, direction and hour.')
    return sorted(days), counts


def load_mysql(args):
    try:
        import mysql.connector
    except ImportError:
        raise ValueError('MySQL mode requires mysql-connector-python.') from None
    with closing(mysql.connector.connect(user=os.environ['MYSQL_USER'],
                 password=os.environ['MYSQL_PASSWORD'], database=os.environ['MYSQL_DATABASE'],
                 host=os.getenv('MYSQL_HOST', 'localhost'), port=int(os.getenv('MYSQL_PORT', '3306')))) as db:
        db.start_transaction(readonly=True, isolation_level='REPEATABLE READ')
        with closing(db.cursor()) as cur:
            condition = ' WHERE rs.route_id = %s' if args.route else ''
            params = (args.route,) if args.route else ()
            cur.execute('SELECT rs.route_id, rs.stop_order, bs.id, bs.stop_name FROM route_stops rs '
                        'JOIN bus_stops bs ON bs.id = rs.stop_id' + condition, params)
            # The ETM stores one ordered sequence per route. Represent both travel directions.
            records = cur.fetchall()
            routes = read_routes((route, direction, order if direction == 'Forward' else -order, stop, name)
                                 for route, order, stop, name in records
                                 for direction in ('Forward', 'Reverse'))
            if args.dummy_tickets:
                return routes, *aggregate(routes, dummy_tickets(routes, args.hour), args.hour)
            cur.execute('SELECT route_id, boarding_stop_id, destination_stop_id, issue_time, status FROM tickets'
                        + (' WHERE route_id = %s' if args.route else ''), params)
            return routes, *aggregate(routes, cur, args.hour)


def segment_loads(delta, number):
    running, loads = 0, []
    for i in range(number):
        running += delta.get(i, 0)
        loads.append(running)
    return loads


def fit(routes, days, counts):
    """Forecast the daily maximum directly; identify the busiest typical segment separately."""
    model = {}
    for key, stops in routes.items():
        history = [segment_loads(counts.get((day, key), {}), len(stops) - 1) for day in days]
        peaks = [max(row) for row in history]
        averages = [mean(segment) for segment in zip(*history)]
        segment = averages.index(max(averages))
        model[key, 'baseline'] = (max(averages), segment)
        model[key, 'median'] = (median(peaks), segment)
        for weekend in (False, True):
            matching = [peak for day, peak in zip(days, peaks) if (day.weekday() >= 5) == weekend]
            model[key, weekend] = (median(matching) if matching else median(peaks), segment)
    return model


def forecast(model, key, day, method):
    return model[key, day.weekday() >= 5 if method == 'weekday/weekend median' else method]


def evaluate(routes, days, counts):
    if len(days) < 14:
        print('Fewer than 14 days: using the pooled median.')
        return 'median'
    model = fit(routes, days[:-7], counts)
    errors = {name: [] for name in ('baseline', 'median', 'weekday/weekend median')}
    for day in days[-7:]:
        for key, stops in routes.items():
            actual = max(segment_loads(counts.get((day, key), {}), len(stops) - 1))
            for method, values in errors.items():
                estimate, _ = forecast(model, key, day, method)
                values.append(abs(estimate - actual))
    scores = {name: mean(values) for name, values in errors.items()}
    print('Seven-day validation MAE:', ', '.join(f'{name} {score:.2f}' for name, score in scores.items()))
    return min(scores, key=scores.get)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', choices=['demo', 'csv', 'mysql'], default='demo')
    parser.add_argument('--data-dir', type=Path, help='Directory containing the fleet CSVs.')
    parser.add_argument('--route', help='Filter to one route ID.')
    parser.add_argument('--hour', type=int, choices=range(24), default=8, metavar='0..23')
    parser.add_argument('--date', type=date.fromisoformat, help='Forecast service date. Defaults to day after history.')
    parser.add_argument('--capacity', type=int, default=50, help='Assumed passengers per bus.')
    parser.add_argument('--load-factor', type=float, default=.8, help='Target share of bus capacity.')
    parser.add_argument('--cycle-minutes', type=int, help='Assumed full round trip including layovers.')
    parser.add_argument('--dummy-tickets', action='store_true', help='Generate tickets on the reference stop sequences.')
    args = parser.parse_args()
    if args.capacity <= 0 or not 0 < args.load_factor <= 1 or (args.cycle_minutes is not None and args.cycle_minutes <= 0):
        parser.error('Capacity and cycle must be positive; load factor must be in (0, 1].')
    if args.source == 'mysql' and args.data_dir:
        parser.error('Use --data-dir with CSV or demo mode.')
    if args.source == 'mysql':
        routes, days, counts = load_mysql(args)
    else:
        folder = (args.data_dir or Path.home() / 'fleet_management' / 'data').expanduser()
        routes = csv_routes(folder, args.route) if args.data_dir or args.source == 'csv' else demo_routes(args.route)
        synthetic = args.source == 'demo' or args.dummy_tickets
        rows = dummy_tickets(routes, args.hour) if synthetic else csv_tickets(folder)
        days, counts = aggregate(routes, rows, args.hour)
    when = args.date or days[-1] + timedelta(days=1)
    days = [day for day in days if day < when]
    if not days:
        parser.error('Forecast requires observed days before the requested date.')
    source = 'generated dummy tickets' if args.source == 'demo' or args.dummy_tickets else args.source + ' tickets'
    print(f'Training on {source} | {len(days)} observed days | {days[0]} to {days[-1]}')
    if not any(day < when for day, _ in counts):
        parser.error('No training tickets at this hour before the forecast date.')
    method = evaluate(routes, days, counts)
    print('Forecast method:', method)
    model = fit(routes, days, counts)
    seats = args.capacity * args.load_factor
    print(f'Plan for {when} at {args.hour:02d}:00 | {args.capacity} capacity × {args.load_factor:.0%} target')
    peak_rate = Counter()
    for key, stops in sorted(routes.items()):
        peak, i = forecast(model, key, when, method)
        trips = math.ceil(peak / seats)
        peak_rate[key[0]] = max(peak_rate[key[0]], trips)
        print(f'{key[0]} | {key[1]} | {trips} departures/hour | {peak:.1f} peak-segment passengers'
              f' | {stops[i][2]} → {stops[i+1][2]}')
    if args.cycle_minutes:
        for route, rate in sorted(peak_rate.items()):
            directions = sum(key[0] == route for key in routes)
            if directions == 2:
                buses = math.ceil(rate * args.cycle_minutes / 60)
                print(f'{route}: approximately {buses} circulating buses at {rate}/hour each way, '
                      f'with a {args.cycle_minutes}-minute round trip.')
            else:
                print(f'{route}: fleet size requires two paired directions.')
    print('Demand-based planning estimate. Apply minimum service, crew, and spare-bus constraints separately.')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        sys.exit(f'Input error: {error}')
