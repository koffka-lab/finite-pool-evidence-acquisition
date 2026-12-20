"""CPU regeneration of the post hoc paired full-matrix comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import io
import json
import platform
from itertools import product
import time

from matrix import ARMS, core, HERE, planner, Scores, np, Path
import fast
import tight
from threadpoolctl import threadpool_limits

PROTOCOL = HERE.parents[1] / 'certified_run' / 'protocol.json'
CAPS = (.10, .25)


def check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(',', ':'), sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def csv_bytes(rows):
    fp = io.StringIO(newline='')
    writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return fp.getvalue().encode()


def pack(values):
    return ' '.join(map(str, values))


def summarize(store, result, target, arm, seed, task, eps, cap, cfg, truth, census):
    """Check the paid ledger and store per-client data for independent cost checks."""
    r = result
    I, ledger, plans = store.menu.n_clients, r['ledger'], r['local_plans']
    ok = r['success']
    check(r['delta_m'] == cfg['moment_delta_per_epoch'] and
          r['certificate_failure_allowance'] == cfg['whole_run_delta'], 'confidence funding')
    check(abs(r['cumulative_cap'] - cap*census) < 1e-7 and
          r['total_cost'] <= cap*census + 1e-7, 'cap')
    check(len(plans) == I and r['radius'] <= eps and
          ok == (r['planned_complete_cost'] <= r['cumulative_cap'] + 1e-8), 'return rule')
    check(abs(r['radius'] - tight.radius(plans, r['delta_m'], r['certificate'])) < 1e-12,
          'terminal bound')
    if arm == 'first':
        path = r['diagnostics']['cost_and_radius_path']
        ready = [x <= cap*census+1e-8 and y <= eps+1e-10 for x, y in path]
        check(len(path) == len(r['audits'])+1 and not any(ready[:-1]) and ready[-1] == ok,
              'not the first complete affordable plan')
    audit_counts, audit_new, audit_cost = [0]*I, [0]*I, [0.]*I
    source_counts = [[0]*store.menu.n_sources for _ in range(I)]
    events = [[] for _ in range(I)]
    prod_cost, prod_counts = 0., [0]*I
    for row in ledger:
        if row['operation'] == 'retain_terminal_gold':
            continue
        i = row['client']
        tool = row['operation'] == 'tool'
        a = row['source'] if tool else -1
        events[i].append([row['phase'], a, row['ids'], row.get('new_ids'), row.get('repeats'),
                          row['outcomes' if tool else 'labels'], row['price']])
        if row['phase'] == 'audit':
            audit_cost[i] += row['price']
            if tool:
                audit_counts[i] += 1
                source_counts[i][a] += 1
            else:
                audit_new[i] += len(row['new_ids'])
        else:
            check(row['phase'] == 'committed_production' and a == plans[i]['source'], 'source')
            prod_cost += row['price']
            prod_counts[i] += len(row['ids'])
    check(sum(audit_counts) == len(r['audits']) and
          abs(sum(audit_cost) + prod_cost - r['total_cost']) < 1e-7 and
          abs(prod_cost - ok*r['production_planned_cost']) < 1e-7, 'ledger total')
    for i in range(I):
        audit_cap = cfg['audit_share'] * cap * len(store.X_by_client[i]) * store.menu.gold_prices[i]
        check(audit_counts[i] <= cfg['audit_cap_per_client_epoch'] and
              audit_cost[i] <= audit_cap + 1e-8, 'client audit cap')
        check(prod_counts[i] == ok*plans[i]['n'], 'production count')
    sups = [sup[0] for sup in r['supports']] if r['supports'] else [range(store.menu.n_hypotheses)]*I
    error = float(np.linalg.norm(np.asarray(r['moment']) - target)) if ok else None
    return dict(seed=seed, task=task, radius=eps, cap=cap, policy=arm,
        success=int(ok), census=census, tariff=r['total_cost'], tariff_pct=100*r['total_cost']/census,
        audit_tariff_pct=100*sum(audit_cost)/census, production_tariff_pct=100*prod_cost/census,
        audits=sum(audit_counts), gold_labels=r['gold_count_total'], tool_calls=r['tool_count_total'],
        certificate=r['certificate'], planned_production=r['production_planned_cost'],
        bound=r['radius'], bias=r['bias'], variance=r['variance'], tail_squared=r['tail_squared'],
        error=error, miss=int(ok and error > r['radius']+1e-10),
        gold_only_return=int(ok and r['gold_only_estimate']),
        true_exclusions=sum(int(h not in u) for h, u in zip(truth, sups)),
        client_gold_prices=pack(store.menu.gold_prices), audit_gold=pack(audit_new),
        audits_by_client_source=pack(x for row in source_counts for x in row),
        planned_n=pack(t['n'] for t in plans), planned_source=pack(t['source'] for t in plans),
        nominal=pack(t['nominal'] for t in plans),
        support_bits=pack(sum(1 << j for j in s) for s in sups),
        target_sha256=core.array_hash(target), moment_sha256=core.array_hash(r['moment']) if ok else '',
        client_event_sha256=pack(digest(v) for v in events))


def world(args):
    seed, direct = args
    start = time.perf_counter()
    threadpool_limits(limits=1)
    cfg = json.loads(PROTOCOL.read_text())
    X, p, menu, labels, truths, meta = core.make_world(seed, cfg)
    rows, responses, geometry = [], {}, {}
    for task, C in [('coarse', menu.coarse), ('fine', np.eye(menu.K))]:
        target = sum(p[i]/len(x)*C[:, labels[i]] @ x for i, x in enumerate(X))
        cache = core.CorrectionCache(menu, C)
        scores = Scores(menu, C)
        for eps, cap, arm in product(cfg['radii'], CAPS, ARMS):
            s = seed + round(eps*10000) + (100000 if task == 'fine' else 0)
            cfg['cumulative_cap_fractions'][0] = cap
            if direct:
                store = core.PaidEvidenceStore(menu, X, labels, truths[0], seed=seed)
            else:
                store = fast.Store(menu, X, labels, truths[0], seed=seed, responses=responses)
            store._tight_geometry = geometry
            plan = planner(arm, tight.best_local_plan, scores, gold_option=True,
                           calibration=core.FiniteCalibration if direct else fast.Calibration)
            # The gold control starts with no audits and uses the global gold design.
            r = tight.execute(store, p, C, cache, eps, cfg, s, None if arm == 'gold' else plan)
            rows.append(summarize(store, r, target, arm, seed, task, eps, cap, cfg, truths[0],
                                  meta['gold_census_tariff']))
    print(seed, round(time.perf_counter()-start, 2), 'seconds', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', choices=(1, 2, 3), type=int, default=3)
    parser.add_argument('--direct', action='store_true', help='Disable audit and likelihood caching')
    parser.add_argument('--seed', type=int, help='Check only one of the 64 seeds')
    args = parser.parse_args()
    seeds = json.loads(PROTOCOL.read_text())['confirmation_seeds']
    if args.seed is not None:
        if args.seed not in seeds:
            raise ValueError(args.seed)
        seeds = [args.seed]
    args.output.mkdir(exist_ok=False, parents=True)
    t = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        batches = list(pool.map(world, [(s, args.direct) for s in seeds]))
    data = csv_bytes([r for batch in batches for r in batch])
    path = args.output / 'requests.csv.gz'
    path.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))
    print(platform.python_version(), 'seconds', round(time.perf_counter()-t, 2),
          'csv sha256', hashlib.sha256(data).hexdigest(), flush=True)


if __name__ == '__main__':
    main()
