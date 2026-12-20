"""Audit the compact full-matrix records and reproduce all paired contrasts."""
import argparse
import csv
import gzip
from itertools import product
import json
import math
from run import ARMS, CAPS, PROTOCOL, Path, csv_bytes, check, np
from scipy.stats import binomtest


def audit(row, cfg):
    k = int(row['seed']), row['task'], float(row['radius']), float(row['cap']), row['policy']
    seed, task, eps, cap, arm = k
    I, N = cfg['n_clients'], cfg['n_train_per_client']
    def unpack(name, width=I, cast=int):
        values = [cast(x) for x in row[name].split()]
        check(len(values) == width, str((k, name)))
        return values
    def compare(name, expected, tol=1e-7):
        check(math.isclose(float(row[name]), expected, abs_tol=tol, rel_tol=1e-13), str((k, name)))
    prices = unpack('client_gold_prices', cast=float)
    census = N * sum(prices)
    compare('census', census)
    counts, trusted = unpack('audits_by_client_source', I*4), unpack('audit_gold')
    planned, sources, noms = unpack('planned_n'), unpack('planned_source'), unpack('nominal')
    supports = unpack('support_bits')
    # Recreate the private epoch-zero channel identifiers solely for scoring.
    h0 = np.random.default_rng(np.random.SeedSequence([seed,640227])).integers(12,size=I)
    compare('true_exclusions',sum(not (m & (1 << int(h))) for m,h in zip(supports,h0)))
    hashes = unpack('client_event_sha256', cast=str)
    check(all(len(x) == 64 for x in hashes) and len(row['target_sha256']) == 64, str(k))
    limit = cfg['fixed_budgets'][f'{eps:.2f}'] if arm == 'fixed' else cfg['audit_cap_per_client_epoch']
    if arm == 'gold':
        limit = 0
    audit_cost, production_cost, prod_gold, prod_tool = 0., 0., 0, 0
    tariffs = (1, 4, 12, 24, 40)  # source -1 denotes gold
    for i, g in enumerate(prices):
        calls = counts[i*4:i*4+4]
        check(g > 0 and min(calls) >= 0 and 0 <= trusted[i] <= sum(calls) <= limit, str(k))
        paid = g * (trusted[i] + sum(x*tariffs[a] for a,x in enumerate(calls))/40)
        check(paid <= g*N*cap*cfg['audit_share']+1e-8, str(k))
        audit_cost += paid
        a, n = sources[i], planned[i]
        check(-1 <= a <= 3 and 1 <= n <= N-trusted[i] and 0 <= supports[i] < 4096, str(k))
        if a >= 0:
            h = noms[i]
            check(0 <= h < 12 and supports[i] & (1 << h), str(k))
            # In this menu a fine inverse requires the unique permutation
            # and profile. Coarse inverses tolerate all six permutations.
            compatible = 1 << h if task == 'fine' else 63 << (6*(h//6))
            check(not (supports[i] & ~compatible) and (a > 0 or task == 'coarse'), str(k))
            prod_tool += n
        else:
            check(noms[i] == -1, str(k))
            prod_gold += n
        production_cost += g*n*tariffs[a]/40
    check(row['certificate'] in ('gold', 'centered') and
          (row['certificate'] != 'gold' or prod_tool == 0) and
          (arm != 'gold' or row['certificate'] == 'gold'), str(k))
    V, T, bias = [float(row[x]) for x in ('variance', 'tail_squared', 'bias')]
    check(min(V,T,bias) >= 0, str(k))
    radius = bias + (math.sqrt(V) + math.sqrt(T) if row['certificate'] == 'gold' else
                     math.sqrt(V/.30 + T/.70))
    compare('bound', radius, 1e-12)
    check(radius <= eps, str(k))
    ok = audit_cost+production_cost <= cap*census+1e-8
    total = audit_cost + ok*production_cost
    compare('success', int(ok))
    compare('planned_production', production_cost)
    compare('tariff', total)
    compare('tariff_pct', 100*total/census)
    compare('audit_tariff_pct', 100*audit_cost/census)
    compare('production_tariff_pct', 100*ok*production_cost/census)
    compare('audits', sum(counts))
    compare('gold_labels', sum(trusted)+ok*prod_gold)
    compare('tool_calls', sum(counts)+ok*prod_tool)
    compare('gold_only_return', int(ok and not prod_tool))
    check(bool(row['error']) == ok and len(row['moment_sha256']) == 64*ok, str(k))
    compare('miss', int(ok and float(row['error']) > radius+1e-10))
    return k


def intervals(differences, masks, weights):
    """One max-standardized family. Rows in weights resample paired worlds."""
    points, se, standardized = [], {}, []
    for i, (d, m) in enumerate(zip(differences, masks)):
        estimate = float(d[m].mean()) if m.any() else None
        points.append([estimate, None, None])
        if m.sum() < 2:
            continue
        denom = weights @ m
        if denom.min() == 0:
            continue
        boot = (weights @ (d*m)) / denom
        sd = float(boot.std(ddof=1))
        if not np.isfinite(sd) or sd <= 1e-14:
            continue
        se[i] = sd
        standardized.append(np.abs((boot-estimate)/sd))
    if standardized:
        q = float(np.quantile(np.max(standardized, axis=0), .95))
        for i, sd in se.items():
            x = points[i][0]
            points[i][1:] = x-q*sd, x+q*sd
    return points


def table(rows, cfg):
    idx = {audit(r,cfg):r for r in rows}
    seeds, tasks, radii = (cfg[key] for key in ('confirmation_seeds', 'tasks', 'radii'))
    check(set(idx) == set(product(seeds,tasks,radii,CAPS,ARMS)) and len(idx) == len(rows),
          'Missing or duplicated request')
    for s, t in product(seeds,tasks):
        hashes = {idx[s,t,e,c,a]['target_sha256'] for e,c,a in product(radii,CAPS,ARMS)}
        check(len(hashes) == 1, 'Changed target')
    cells, pairs = [], []
    masks, differences, errors, returns = [], [], [], []
    for t, e, c in product(tasks,radii,CAPS):
        arms = {}
        for arm in ARMS:
            subset = [idx[s,t,e,c,arm] for s in seeds]
            def values(key):
                return np.array([float(r[key] or 0) for r in subset])
            ok = values('success').astype(bool)
            cost, err = values('tariff_pct'), values('error')
            arms[arm] = ok, cost, err
            interval = binomtest(int(ok.sum()),len(seeds)).proportion_ci()
            cells.append(dict(task=t, radius=e, cap=c, policy=arm, returns=int(ok.sum()),
                ci_low=float(interval.low), ci_high=float(interval.high),
                misses=int(values('miss').sum()), gold_only=int(values('gold_only_return').sum()),
                true_exclusions=int(values('true_exclusions').sum()),
                mean_cost_pct=float(cost.mean()),
                cost_failure_pct=float(cost[~ok].mean()) if (~ok).any() else None,
                cost_return_pct=float(cost[ok].mean()) if ok.any() else None,
                mean_error=float(err[ok].mean()) if ok.any() else None,
                max_error=float(err[ok].max()) if ok.any() else None,
                **{'mean_'+k:float(values(k).mean()) for k in
                   ('audit_tariff_pct','production_tariff_pct','audits','gold_labels','tool_calls')}))
        a, x, u = arms['adaptive']
        for other in ARMS[1:]:
            b, y, v = arms[other]
            m, d = a & b, y-x
            won, lost = int((a & ~b).sum()), int((b & ~a).sum())
            pairs.append(dict(task=t, radius=e, cap=c, comparator=other,
                both=int(m.sum()), adaptive_only=won, other_only=lost, neither=int((~(a | b)).sum()),
                exact_p=float(binomtest(won,won+lost).pvalue) if won+lost else 1.,
                cheaper=int((d[m]>1e-10).sum()), tied=int((np.abs(d[m])<=1e-10).sum()),
                costlier=int((d[m]<-1e-10).sum()),
                joint_reduction_percent=float(100*(1-x[m].mean()/y[m].mean())) if m.any() else None))
            masks.append(m)
            differences.append(d)
            errors.append(v-u)
            returns.append(100*(b.astype(float)-a.astype(float)))
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    B, n = cfg['bootstrap_replicates'], len(seeds)
    draws = rng.integers(0,n,size=(B,n))
    weights = np.zeros((B,n))
    np.add.at(weights,(np.arange(B)[:,None],draws),1)
    complete = [np.ones(n,bool)]*len(pairs)
    for name,diffs,which in [('joint_cost_pp', differences, masks), ('all_cost_pp', differences, complete),
                             ('joint_error', errors, masks), ('returns_pp', returns, complete)]:
        for row, result in zip(pairs, intervals(diffs, which, weights)):
            row[name], row[name+'_low'], row[name+'_high'] = result
    return cells, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('requests', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with gzip.open(args.requests, 'rt') as fp:
        rows = list(csv.DictReader(fp))
    cells, pairs = table(rows, json.loads(PROTOCOL.read_text()))
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, data in [('cells.csv', cells), ('contrasts.csv', pairs)]:
        with (args.output / filename).open('xb') as fp:
            fp.write(csv_bytes(data))
    print(len(rows), 'requests', sum(x['returns'] for x in cells), 'returns',
          sum(x['misses'] for x in cells), 'misses')


if __name__ == '__main__':
    main()
