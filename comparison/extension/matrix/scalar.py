"""Recover M[0,0] and client bills from the coarse adaptive matrix plans.

Only the confirmed coarse radius-0.10 paths are supported. Each client buys
one new anchor and refreshes that anchor. Production draws exclude it. The
full target and full returned matrix digests must agree before projection.
"""
import argparse
import csv
import gzip
import json
from run import CAPS, PROTOCOL, Path, check, core, csv_bytes, np, pack
from analyse_matrix import audit


def project(rows, cfg):
    seed = int(rows[0]['seed'])
    X, p, menu, labels, truths, meta = core.make_world(seed, cfg)
    C = menu.coarse
    target = sum(p[i]/len(x)*C[:, labels[i]] @ x for i, x in enumerate(X))
    decoders = {}
    for r in rows:
        _, _, _, cap, _ = audit(r,cfg)
        check(r['target_sha256'] == core.array_hash(target), 'Target mismatch')
        store = core.PaidEvidenceStore(menu, X, labels, truths[0], seed=seed)
        s = seed + 1000
        rng = np.random.default_rng(np.random.SeedSequence([s,0,640221]))
        def counts(k):
            return list(map(int, r[k].split()))
        paid = counts('audit_gold')
        tools = np.asarray(counts('audits_by_client_source')).reshape(len(X),-1)
        n, a, h = counts('planned_n'), counts('planned_source'), counts('nominal')
        costs, plans = [], []
        ok = int(r['success'])
        offset = 0.
        u = np.full((len(C),1),1/len(C))
        for i,x in enumerate(X):
            check(paid[i] == 1, 'Multiple or missing anchors require full planner replay')
            j = int(rng.choice(store.remaining(i)))
            store.gold(i, [j], phase='audit', retain=True)
            # All tool refreshes used this known case. Their costs are included,
            # and none of their repeat indices affects the residual population.
            cost = menu.gold_prices[i] + tools[i] @ menu.prices[i]
            unit = menu.gold_prices[i] if a[i] == -1 else menu.prices[i,a[i]]
            costs.append(float(cost + ok*n[i]*unit))
            if not ok:
                continue
            key = a[i], h[i]
            if key not in decoders:
                if a[i] == -1:
                    D = C.copy()
                else:
                    D = C @ np.linalg.pinv(menu.kernels[i][h[i]][a[i]])
                    D += (1-D.sum(axis=0))[None, :]/len(C)
                decoders[key] = D - 1/len(C)
            plans.append(dict(kind='single', source=a[i], n=n[i], D=decoders[key]))
            offset += p[i]/len(x) * (u @ x[store.remaining(i)].sum(0, keepdims=True))
        # The original controller uses a pooled cap. For this projection
        # impose the additional local checks before replaying production.
        for i, quoted in enumerate(costs):
            limit = cap * len(X[i]) * menu.gold_prices[i]
            check(quoted <= limit + 1e-8, 'Projected plan exceeds a client cap')
        check(sum(costs) <= cap * meta['gold_census_tariff'] + 1e-8,
              'Projected plan exceeds the pooled cap')
        value = None
        if ok:
            moment, _ = core.acquire_plan(store,p,C,plans,s)
            moment += offset
            check(core.array_hash(moment) == r['moment_sha256'], 'Projected matrix mismatch')
            value = float(moment[0,0])
        pct = [100*x/(len(X[i])*menu.gold_prices[i]) for i,x in enumerate(costs)]
        check(abs(sum(costs) - float(r['tariff'])) < 1e-7, 'Client tariff sum')
        yield dict(seed=seed, cap=cap, success=ok, target=target[0,0],
            estimate=value, abs_error=abs(value-target[0,0]) if ok else None,
            tariff=r['tariff'], tariff_pct=r['tariff_pct'], client_costs=pack(costs),
            client_pct=pack(pct), max_client_pct=max(pct), within_local=int(max(pct) <= cap*100+1e-8),
            moment_sha256=r['moment_sha256'])


def selected(fp):
    return [r for r in csv.DictReader(fp) if r['policy']=='adaptive' and
            r['task']=='coarse' and float(r['radius'])==.1]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--requests', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(PROTOCOL.read_text())
    with gzip.open(args.requests,'rt') as fp:
        rows = selected(fp)
    seeds = cfg['confirmation_seeds']
    check([(int(r['seed']),float(r['cap'])) for r in rows] ==
          [(s,c) for s in seeds for c in CAPS], 'Missing or duplicated projection')
    summary = [r for s in seeds for r in project([x for x in rows if int(x['seed'])==s], cfg)]
    with args.output.open('xb') as fp:
        fp.write(csv_bytes(summary))
    for cap in CAPS:
        subset = [r for r in summary if r['cap'] == cap]
        print(cap, 'returned', sum(r['success'] for r in subset), 'within local',
              sum(r['within_local'] for r in subset), 'max client', max(r['max_client_pct'] for r in subset))
