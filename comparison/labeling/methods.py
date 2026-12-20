"""Acquisition policies adapted to finite, precomputed incident pools.

Each policy uses charged observations only; see METHODS.md for the relationship
to the source algorithms. Tiny pools and missing classes are supported.
"""
from __future__ import annotations

import numpy as np
from scipy.special import softmax, xlogy
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits


def _disagreement(probs):
    """CALM-TS public implementation's six features from a paid n×views×K bank."""
    p = np.asarray(probs, dtype=float)
    if (p.ndim != 3 or p.shape[1] < 2 or p.shape[2] < 2 or not np.isfinite(p).all()
            or (p < 0).any() or not np.allclose(p.sum(axis=2), 1.)):
        raise ValueError("Expected incident-by-view class probability vectors.")
    votes = p.argmax(axis=2)
    by_class = np.eye(p.shape[2])[votes].mean(axis=1)
    conf = p.max(axis=2)
    features = np.column_stack((
        by_class.max(axis=1),
        -xlogy(by_class, by_class + 1e-9).sum(axis=1),
        conf.mean(axis=1), conf.std(axis=1),
        (votes == votes[:, :1]).all(axis=1),
        np.median(votes, axis=1) == votes[:, 0],
    ))
    return by_class.argmax(axis=1), features


def _calibrate(x, y, xt):
    if len(np.unique(y)) < 2:
        return np.full(len(xt), (1. + y.sum()) / (2. + len(y)))
    return LogisticRegression(C=1., max_iter=1000).fit(x, y).predict_proba(xt)[:, 1]


def _gate(probs, paid, gold, seed, alpha=.05):
    """Out-of-fold disagreement calibration, then empirical error-tail gate."""
    yhat, x = _disagreement(probs)
    x = PolynomialFeatures(degree=2, include_bias=False).fit_transform(x)
    paid, gold = np.asarray(paid, int), np.asarray(gold, int)
    right = (gold == yhat[paid]).astype(int)
    oof = np.full(len(paid), .5)
    if len(paid) >= 2:
        for fit, check in KFold(min(5, len(paid)), shuffle=True, random_state=seed).split(paid):
            oof[check] = _calibrate(x[paid[fit]], right[fit], x[paid[check]])
    errors = oof[right == 0]
    # Public CALM-TS code's minimum-error guard. Explicitly reject on equality
    # to 1.0 in this fallback in case a probability saturates numerically.
    tau = float(np.quantile(errors, 1 - alpha)) if len(errors) >= 10 else 1.
    score = _calibrate(x[paid], right, x)
    accepted = (score >= tau) & (len(errors) >= 10)
    accepted[paid] = False
    remaining = np.ones(len(x), bool)
    remaining[paid] = False
    rejected = np.flatnonzero(remaining & ~accepted)
    # Unit gold costs are common, so increasing score maximizes (1-score)/cost.
    queue = rejected[np.argsort(score[rejected], kind="stable")]
    return yhat, accepted, queue, {
        "threshold": tau, "calibration_errors": int(len(errors)),
        "calibration_correctness_oof": oof.tolist(), "scores": score.tolist(),
    }


def _represent(x, clusters, rng):
    """Train a ReLU autoencoder and align its centroid vectors to observed units."""
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    x = StandardScaler().fit_transform(x)
    auto = MLPRegressor(hidden_layer_sizes=(64, 64, 64, 64, 64), activation='relu',
                        max_iter=50, batch_size=min(256, len(x)), tol=0,
                        n_iter_no_change=51, random_state=int(rng.integers(2**31)))
    with warnings.catch_warnings():
        # The protocol fixes the number of epochs rather than testing convergence.
        warnings.simplefilter('ignore', ConvergenceWarning)
        auto.fit(x, x if x.shape[1] > 1 else x.ravel())
    z = x
    for w, b in zip(auto.coefs_[:3], auto.intercepts_[:3]):
        z = np.maximum(z @ w + b, 0.)
    nc = min(clusters, len(np.unique(z, axis=0)))
    kmeans = KMeans(n_clusters=nc, n_init=5, random_state=int(rng.integers(2**31))).fit(z)
    centers = kmeans.cluster_centers_
    # Solve the centroid transformation on public features alone.
    z1 = np.column_stack([z, np.ones(len(z))])
    linear = np.linalg.solve(z1.T @ z1 + 1e-5 * np.eye(z1.shape[1]), z1.T @ x)
    mapped = np.column_stack([centers, np.ones(nc)]) @ linear
    if nc > 1:
        mapped = StandardScaler().fit_transform(mapped) * x.std(axis=0) + x.mean(axis=0)
    mapped = np.clip(mapped, x.min(axis=0), x.max(axis=0))
    return x, z, centers, mapped


def _predict(clf, x, n_classes):
    probs = np.zeros((len(x), n_classes))
    probs[:, clf.classes_.astype(int)] = clf.predict_proba(x)
    return probs


def _embedding(x, y, all_x, n_classes, rng):
    """Two random forests and one boosted tree model, frozen after the seed."""
    if len(np.unique(y)) < 2:
        return np.tile(np.eye(n_classes)[y[0]], (len(all_x), 3))
    # Learning on paid pilots of only a few observations needs smaller leaves.
    leaf = min(5, max(1, len(y) // 8))
    forests = [RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=1,
                                       min_samples_split=2 * leaf, min_samples_leaf=leaf,
                                       random_state=int(rng.integers(2**31))) for _ in range(2)]
    booster = GradientBoostingClassifier(n_estimators=50, max_depth=3, learning_rate=.1,
                                         random_state=int(rng.integers(2**31)))
    return np.column_stack([_predict(m.fit(x, y), all_x, n_classes) for m in [*forests, booster]])


class _Adapter:
    """Small fully trainable residual classifier, using full-batch SGD."""
    def __init__(self, in_dim, n_classes, rng, width=64):
        self.rng = rng
        self.layers = []
        for din, dout in [(in_dim, width), (width, width), (width, width),
                          (width, width // 2), (width // 2, n_classes)]:
            self.layers.append([rng.normal(0, np.sqrt(2 / din), (din, dout)), np.zeros(dout)])
        self.n_classes = n_classes
        self.stats = {}

    def _forward(self, x, train=False):
        cache = []
        for i, (w, b) in enumerate(self.layers):
            u = x @ w + b
            if i == 4:
                return softmax(u, axis=1), cache + [(x,)]
            if i in (1, 2):
                if train:
                    self.stats[i] = u.mean(axis=0), np.sqrt(u.var(axis=0) + 1e-5)
                mu, sd = self.stats.get(i, (0., 1.))
                h = (u - mu) / sd
                mask = (h > 0) * ((self.rng.random(h.shape) >= .3) / .7 if train else 1.)
                cache.append((x, h, mask, sd))
                x = x + h * mask
            else:
                cache.append((x, u > 0))
                x = np.maximum(u, 0.)

    def fit(self, x, y):
        target = np.eye(self.n_classes)[y]
        for epoch in range(50):
            p, cache = self._forward(x, train=True)
            grad = (p - target) / len(y)
            rate = .01 * .5 ** (epoch // 20)
            for i in reversed(range(5)):
                w, b = self.layers[i]
                inp = cache[i][0]
                skip = 0.
                if i in (1, 2):
                    _, h, mask, sd = cache[i]
                    skip = grad
                    dh = grad * mask
                    grad = (dh - dh.mean(axis=0) - h * (dh * h).mean(axis=0)) / sd
                elif i != 4:
                    grad = grad * cache[i][1]
                dx = grad @ w.T + skip
                w -= rate * (inp.T @ grad)
                b -= rate * grad.sum(axis=0)
                grad = dx
        return self

    def predict_proba(self, x):
        return self._forward(x)[0]


def _smote(x, y, rng):
    """Interpolate within each class, replicating a singleton when needed."""
    rows, labels = [x], [y]
    classes, counts = np.unique(y, return_counts=True)
    for label, count in zip(classes, counts):
        missing = int(counts.max() - count)
        if missing == 0:
            continue
        group = x[y == label]
        dist = cdist(group, group)
        np.fill_diagonal(dist, np.inf)
        nearest = dist.argsort(axis=1)[:, :max(1, min(count - 1, 5))]
        a = rng.integers(count, size=missing)
        b = nearest[a, rng.integers(nearest.shape[1], size=missing)]
        interpolation = rng.random((missing, 1))
        rows.append(group[a] + interpolation * (group[b] - group[a]))
        labels.append(np.repeat(label, missing))
    return np.concatenate(rows), np.concatenate(labels)


class _Pool:
    """Wrap a scalar-cost evidence source and prevent double counting."""
    def __init__(self, X, buy, costs, budget, pilot, seed):
        self.x = np.asarray(X, float)
        self.costs = np.asarray(costs, float)
        self.pilot = np.asarray(pilot, int)
        n = len(self.x)
        if (self.x.ndim != 2 or not self.x.shape[1] or not n or not np.isfinite(self.x).all()
                or not np.isfinite(self.costs).all() or (self.costs <= 0).any()
                or self.costs.ndim != 1 or not len(self.costs) or not np.isfinite(budget)
                or len(self.pilot) < 1 or self.pilot.ndim != 1
                or len(np.unique(self.pilot)) != len(self.pilot)):
            raise ValueError("Invalid feature, cost, budget or pilot specification.")
        self.seed = int(seed) % 2**32
        self.rng = np.random.default_rng(self.seed)
        self.price = float(self.costs[0])
        self.left = float(budget)
        self.get = buy
        self.y = np.full(n, -1, dtype=int)
        self.seen = np.zeros((n, len(self.costs)), bool)
        self.gold(self.pilot)

    def purchase(self, rows, src):
        rows, src = np.asarray(rows, int), np.asarray(src, int)
        if (rows.ndim != 1 or src.ndim != 1 or (rows < 0).any() or (src < 0).any()
                or (rows >= len(self.x)).any() or (src >= len(self.costs)).any()
                or len(rows) != len(np.unique(rows)) or len(src) != len(np.unique(src))
                or self.seen[np.ix_(rows, src)].any()):
            raise ValueError("Invalid or duplicate call.")
        charge = float(len(rows) * self.costs[src].sum())
        if charge > self.left + 1e-9:
            raise ValueError("Budget too small.")
        if not len(rows):
            return np.empty((0, len(src)))
        values = np.asarray(self.get(rows, src), dtype=float)
        if (values.shape != (len(rows), len(src)) or not np.isfinite(values).all()
                or (values < 0).any() or (values > 1).any()):
            raise ValueError("Invalid receipt.")
        self.seen[np.ix_(rows, src)] = True
        self.left -= charge
        return values

    def gold(self, rows):
        vals = self.purchase(rows, [0])[:, 0]
        if (vals != vals.round()).any():
            raise ValueError("Expected binary gold.")
        self.y[rows] = vals.astype(int)

    @property
    def slots(self):
        return min(int((self.y < 0).sum()), int((self.left + 1e-9) / self.price))

    def finish(self, pred, info):
        paid = self.y >= 0
        pred = np.asarray(pred, int).copy()
        pred[paid] = self.y[paid]
        counts = self.seen.sum(axis=0)
        info.update(gold_indices=np.flatnonzero(paid).tolist(),
                    pilot_indices=self.pilot.tolist(), source_counts=counts.tolist(),
                    spent=float(counts @ self.costs), unspent=float(self.left))
        return pred, info


def calm_ts(X, buy, costs, budget, pilot, seed):
    """Paid multi-view CALM-TS gate. Predictions on abstentions are marked."""
    pool = _Pool(X, buy, costs, budget, pilot, seed)
    n = len(pool.x)
    order = np.argsort(pool.costs[1:], kind="stable") + 1
    # Full-pool probing with all affordable views, reserving at least one
    # gold slot for the verification queue when the pool is incomplete.
    reserve = pool.price if pool.slots else 0.
    possible = n * np.cumsum(pool.costs[order]) <= pool.left - reserve + 1e-9
    views = order[possible]
    if len(views) < 2:
        # A gate cannot be formed. Spend the remaining slots on uniform gold.
        extra = pool.rng.permutation(np.flatnonzero(pool.y < 0))[:pool.slots]
        pool.gold(extra)
        vote = int(np.mean(pool.y[pool.y >= 0]) > .5)
        return pool.finish(np.full(n, vote), {
            "gate_status": "insufficient_views", "accepted_indices": [],
            "abstained_indices": np.flatnonzero(pool.y < 0).tolist(),
            "verified_indices": extra.tolist(), "views": [],
        })
    scores = pool.purchase(np.arange(n), views)
    prob = np.stack((1 - scores, scores), axis=2)
    extra = pool.rng.permutation(np.flatnonzero(pool.y < 0))[:pool.slots // 2]
    pool.gold(extra)
    cal = np.flatnonzero(pool.y >= 0)
    pred, accepted, queue, info = _gate(prob, cal, pool.y[cal], pool.seed)
    verify = queue[:pool.slots]
    pool.gold(verify)
    abstained = queue[len(verify):]
    # Force complete classification only for the separate completion metric.
    # Keep gate outcomes intact. A tie on an unresolved case uses mean score.
    pred[abstained] = (scores[abstained].mean(axis=1) > .5).astype(int)
    info.update(gate_status="quantile" if info["calibration_errors"] >= 10
                else "insufficient_errors", views=views.tolist(),
                calibration_indices=cal.tolist(), verified_indices=verify.tolist(),
                accepted_indices=np.flatnonzero(accepted).tolist(),
                abstained_indices=abstained.tolist())
    return pool.finish(pred, info)


def _boost(x, y, xt, rng):
    if len(np.unique(y)) == 1:
        return np.tile(np.eye(2)[y[0]], (len(xt), 1))
    a, b = _smote(x, y, rng)
    model = HistGradientBoostingClassifier(max_iter=50, max_depth=7, learning_rate=.1,
                                          min_samples_leaf=min(5, max(1, len(y) // 10)),
                                          early_stopping=False, l2_regularization=1.,
                                          random_state=int(rng.integers(2**31)))
    return _predict(model.fit(a, b), xt, 2)


def _boot_ids(initial, n_query):
    """Select low-confidence centroid candidates with balanced predictions."""
    order = initial.max(axis=1).argsort(kind='stable')
    primary = initial.argmax(axis=1)
    chosen = []
    for label in range(2):
        chosen.extend(order[primary[order] == label][:n_query // 2].tolist())
    chosen.extend(i for i in order.tolist() if i not in chosen)
    return np.asarray(chosen[:n_query], int)


def _active_batch(ix, post, dist, deferred, quota):
    """Uncertainty, distance, deferred candidates with deduplication."""
    uncertain = ix[np.abs(post[ix, 1] - .5).argsort(kind='stable')]
    far = ix[(-dist[ix]).argsort(kind='stable')]
    previous = uncertain[deferred[uncertain]]
    # Reallocate unavailable deferred slots by uncertainty.
    selection = []
    taken = set()
    for ranks, slots in [(uncertain, quota), (far, quota), (previous, quota),
                         (uncertain, 3 * quota)]:
        for row in ranks.tolist():
            if slots == 0 or len(selection) == 3 * quota:
                break
            if row not in taken:
                selection.append(row)
                taken.add(row)
                slots -= 1
    return np.array(selection, int)


def salient(X, buy, costs, budget, pilot, seed):
    """SALIENT adaptation to a binary pool with charged pilot pretraining."""
    with threadpool_limits(limits=1):
        return _salient(X, buy, costs, budget, pilot, seed)


def _salient(X, buy, costs, budget, pilot, seed):
    pool = _Pool(X, buy, costs, budget, pilot, seed)
    n, rng = len(pool.x), pool.rng
    free = np.flatnonzero(pool.y < 0)
    if not len(free) or not pool.slots:
        vote = int(np.mean(pool.y[pool.pilot]) > .5)
        return pool.finish(np.full(n, vote), {"bootstrap_indices": [], "rounds": [],
                                               "accepted_indices": [],
                                               "abstained_indices": free.tolist()})
    x, z, centers, mapped = _represent(pool.x, min(20, len(free)), rng)
    d = cdist(z, centers)
    embed = _embedding(x[pool.pilot], pool.y[pool.pilot], np.vstack([x, mapped]), 2, rng)
    head = _Adapter(embed.shape[1], 2, rng)
    n_boot = min(10, len(centers), max(1, pool.slots // 2))
    ci = _boot_ids(head.predict_proba(embed[n:]), n_boot)
    # A centroid has no true label. Query a distinct, nearest eligible row.
    boot = []
    eligible = pool.y < 0
    for j in ci:
        row = np.argmin(np.where(eligible, d[:, j], np.inf))
        boot.append(int(row))
        eligible[row] = False
    pool.gold(np.array(boot, int))
    head.fit(embed[n + ci], pool.y[boot])
    adapted = head.predict_proba(embed[:n])
    deferred = np.zeros(n, bool)
    pseudo = np.full(n, -1, int)
    rounds = []
    quota = max(1, int(np.ceil(n * 500 / 36930)))
    # At least enough gold slots for the finite budget over 15 active rounds.
    queue_cap = max(1, int(np.ceil(n * 100 / 36930)), int(np.ceil(pool.slots / 15)))
    quota = max(quota, int(np.ceil(queue_cap / 3)))
    for r in range(16):
        labels = np.where(pool.y >= 0, pool.y, pseudo)
        seen = labels >= 0
        model = _boost(x[seen], labels[seen], x, rng)
        if r == 15 or not pool.slots or seen.all():
            break
        batch = _active_batch(np.flatnonzero(~seen), model, d.min(axis=1), deferred, quota)
        confident = batch[model[batch].max(axis=1) >= .95]
        pseudo[confident] = model[confident].argmax(axis=1)
        uncertain = batch[model[batch].max(axis=1) < .95]
        uncertain = uncertain[model[uncertain].max(axis=1).argsort(kind="stable")]
        deferred[uncertain] = True
        routed = uncertain[:queue_cap]
        confident2 = routed[adapted[routed].max(axis=1) >= .95]
        pseudo[confident2] = adapted[confident2].argmax(axis=1)
        queries = routed[adapted[routed].max(axis=1) < .95][:pool.slots]
        pool.gold(queries)
        rounds.append({"queried": queries.tolist(), "booster": confident.tolist(),
                       "adapter": confident2.tolist(), "batch": batch.tolist()})
    pred = np.where(pseudo >= 0, pseudo, model.argmax(axis=1))
    return pool.finish(pred, {
        "centers": int(len(centers)), "bootstrap_indices": boot,
        "rounds": rounds, "accepted_indices": np.flatnonzero(pseudo >= 0).tolist(),
        "abstained_indices": np.flatnonzero((pseudo < 0) & (pool.y < 0)).tolist(),
    })
