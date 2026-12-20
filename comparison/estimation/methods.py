"""Resource-limited implementations for estimating finite-pool means.

The design only uses public covariates and explicitly purchased observations.
All fitted policies are design-based point estimators. See README.md for the
scope of adaptation, especially hard budgets and finite population sampling.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


def _patterns(k, include_empty=False):
    """Boolean rows in little-endian order (the first source is bit 0)."""
    return ((np.arange(int(not include_empty), 2**k)[:,None] >> np.arange(k)) & 1).astype(bool)


def _covariance(samples):
    """Sum of sample covariance matrices across the target coordinates."""
    centered = samples - samples.mean(axis=0, keepdims=True)
    c = np.einsum('njd,nkd->jk', centered, centered)/max(len(samples)-1,1)
    # Stabilize low-rank pilot covariances with a fixed spherical shrinkage.
    scale = np.trace(c) / c.shape[0]
    return .95*c + .05*max(scale,1e-10)*np.eye(c.shape[0])


def _multi_design(cov, costs, budget, size):
    """MultiPPI Eq. 7 over all patterns, with a disjoint-row capacity."""
    k = len(costs)
    pat = _patterns(k)
    prices = pat @ costs
    if size < 1 or budget < costs[0] - 1e-9:
        raise ValueError("Need room for at least one gold response")
    mask = pat[:,:,None]*pat[:,None,:]
    unit = cov/np.mean(np.diag(cov))
    # Invert each principal submatrix, then embed in the original coordinates.
    info = np.linalg.inv(unit*mask + np.eye(k)*(~pat)[:,:,None])*mask
    eye = np.eye(k)
    a = eye[0]
    cap = np.stack([prices * size / budget, np.ones(len(prices))])
    init = 0.5 / (len(prices) * cap.max(axis=0))
    init[0] += .4 / cap[:,0].max()
    def fg(x):
        z = np.linalg.solve(np.einsum('i,ijk->jk',x,info)+1e-9*eye, a)
        scale = min(1.,budget / (costs[0]*size))
        return scale*z[0], -scale*np.einsum('j,ijk,k->i',z,info,z)
    sol = minimize(fg, init, jac=True, method='SLSQP',
                   bounds=[(0.,1.)]*len(prices),
                   constraints={'type':'ineq','fun':lambda x:1-cap@x,
                                'jac':lambda x:-cap},
                   options={'ftol':1e-10,'maxiter':200})
    # Project numerical overshoots back to feasibility, round down, and
    # use the remaining budget on informative single-row increments.
    x = np.maximum(0.,sol.x)
    x /= max(1., np.max(cap@x))
    counts = np.floor(size*x + 1e-9).astype(int)
    if counts@prices > budget + 1e-8 or counts.sum() > size:
        counts = np.floor(size*x).astype(int)
    if not counts[pat[:,0]].sum():
        # A fractional gold design can lose its only gold observation.
        # Restart at one gold and reallocate the remaining tariff greedily.
        counts[:] = 0
        counts[0] = 1
    while counts.sum()<size:
        feasible = np.where(prices <= budget-counts@prices + 1e-9)[0]
        if not len(feasible):
            break
        base = np.einsum('i,ijk->jk', counts, info)
        now = np.linalg.pinv(base,hermitian=True)[0,0]
        trials = np.linalg.pinv(base[None]+info[feasible],hermitian=True)[:,0,0]
        gains = (now-trials)/prices[feasible]
        j = gains.argmax()
        if gains[j] <= 1e-13:
            break
        counts[feasible[j]] += 1
    # Compare two always-feasible integer designs to mitigate rounding loss.
    def score(n):
        return np.linalg.pinv(np.einsum('i,ijk->jk',n,info),hermitian=True)[:,0]
    gold_only = np.zeros_like(counts)
    gold_only[0] = min(size, int(np.floor((budget+1e-9)/costs[0])))
    if score(gold_only)[0] < score(counts)[0]:
        counts = gold_only
    lam = counts[:,None]*np.einsum('ijk,k->ij', info, score(counts))
    if not np.allclose(lam.sum(axis=0), a, rtol=0, atol=1e-7):
        raise ArithmeticError("MultiPPI coefficient constraint")
    return pat, counts, lam, int(sol.status)


def _prepare(X, buy, costs, budget, pilot, seed, required_proxy=False):
    X = np.asarray(X, dtype=float)
    costs = np.asarray(costs, dtype=float)
    pilot = np.asarray(pilot, dtype=int)
    if (X.ndim != 2 or not np.isfinite(X).all() or costs.ndim != 1
            or len(costs)<2 or not np.isfinite(costs).all()
            or np.min(costs)<=0 or not np.isfinite(budget)
            or pilot.ndim != 1 or len(pilot)<2
            or len(pilot) >= len(X) or len(np.unique(pilot))!=len(pilot)
            or pilot.min()<0 or pilot.max()>=len(X)):
        raise ValueError("Invalid features, prices, or pilot")
    rest = np.setdiff1d(np.arange(len(X)),pilot)
    available = budget-len(pilot)*costs.sum()
    minimum = costs[0]+(costs[1:].min()*len(rest) if required_proxy else 0.)
    if available < minimum-1e-9:
        raise ValueError("Insufficient budget for pilot and required deployment")
    samples = np.asarray(buy(pilot,np.arange(len(costs))),dtype=float)
    if samples.shape != (len(pilot),len(costs)) or not np.isfinite(samples).all():
        raise ValueError("Invalid pilot observations")
    return X, costs, pilot, rest, samples, available, np.random.default_rng(seed)


def multippi(X, buy, costs, budget, pilot, seed):
    """All-subsets MultiPPI for a scalar target, including the gold stream."""
    X,c,p,rows,z,B,rng = _prepare(X,buy,costs,budget,pilot,seed)
    pat,counts,lam,status = _multi_design(_covariance(z[:,:,None]), c, B, len(rows))
    order = rng.permutation(rows)
    start = 0
    mean = 0.
    for j in np.flatnonzero(counts):
        cols = np.flatnonzero(pat[j])
        end = start + counts[j]
        values = buy(order[start:end],cols)
        mean += np.mean(values,axis=0) @ lam[j,cols]
        start = end
    info = {'patterns': {str(j+1):int(counts[j]) for j in np.flatnonzero(counts)},
            'slsqp_status':status, 'coeff_error':float(np.abs(lam.sum(0)-np.eye(len(c))[0]).max())}
    return float((z[:,0].sum()+len(rows)*mean)/len(X)), info


def _kernel(X,Y):
    """Positive kernel weights. Scaling is computed on available covariates."""
    scale = X.std(axis=0)
    scale[scale<1e-8]=1.
    d = cdist(X/scale,Y/scale,metric='sqeuclidean')
    pos = d[d>0]
    bw = max(np.median(pos) if len(pos) else 1., 1e-8)
    return np.exp(-2*d/bw) + 1e-6


def _bisect_route(res,prices,gold,limit):
    # The multiplier here incorporates the population size in Eq. 9.
    u = np.sqrt(res)
    n = len(res)
    row = np.arange(n)
    def at(mu):
        prob = np.minimum(1.,u/np.sqrt(mu*gold))
        v = res*(1./prob-1.) + mu*(prices+gold*prob)
        action = v.argmin(axis=1)
        spent = prices[action].sum() + gold * prob[row,action].sum()
        return action, prob, spent
    high = max(1.,float(res.max()/gold))
    low = 0.
    for _ in range(80):
        if at(high)[2] <= limit:
            break
        high *= 4.
    else:
        raise ArithmeticError("AM-PPI multiplier has no feasible upper bound")
    for _ in range(42):
        mid = .5*(high+low)
        if at(mid)[2] > limit:
            low = mid
        else:
            high = mid
    return at(high)[:2]


def _fixed_pi(u, count):
    """Water-fill inclusion probabilities to sum to exactly count."""
    if not 1 <= count <= len(u):
        raise ValueError("Invalid label count")
    if count == len(u):
        return np.ones(len(u))
    left, right = 0.,1./u.min()
    for _ in range(64):
        mid = (left+right)/2
        if np.minimum(1.,u*mid).sum() > count:
            right = mid
        else:
            left = mid
    pi = np.minimum(1.,u*left)
    pi[pi.argmin()] += count - pi.sum()
    return pi


def _systematic(pi,rng):
    """Random-order systematic PPS. Positive prescribed marginals, fixed n."""
    order = rng.permutation(len(pi))
    marks = np.arange(int(round(pi.sum())))+rng.random()
    ix = order[np.searchsorted(np.cumsum(pi[order]), marks, side='right')]
    if len(np.unique(ix)) != len(ix):
        raise ArithmeticError("Duplicate systematic draw")
    return ix


def amppi(X,buy,costs,budget,pilot,seed):
    """Active MultiPPI with hard-budget, fixed-size random sampling."""
    X,c,p,rows,z,B,rng = _prepare(X,buy,costs,budget,pilot,seed,True)
    n = len(rows)
    g = c[0]
    y, F = z[:,0], z[:,1:]
    pat = _patterns(F.shape[1])
    prices = pat@c[1:]
    # All-case weighted least squares (Brawand et al., Alg. 1).
    K = _kernel(X,X[p])
    K /= K.sum(axis=1,keepdims=True)
    scale = max(np.mean(y*y),1e-8)
    def fit(probs=None):
        coef = np.zeros_like(pat,dtype=float)
        for j,mask in enumerate(pat):
            f = F[:,mask]
            if probs is None:
                w = np.ones(len(p))
                f = f - f.mean(axis=0)
                target = y-y.mean()
            else:
                w = 1/probs[:,j] - 1
                if w.sum()<=1e-12:
                    coef[j,:] = prev[j,:]
                    continue
                w = w / w.mean()
                target = y
            gram = f.T@(w[:,None]*f)
            ridge = 1e-4*max(np.trace(gram)/len(gram),len(y)*scale)
            coef[j,mask] = np.linalg.solve(gram + ridge*np.eye(len(gram)),f.T@(w*target))
        res = K@((y[:,None]-F@coef.T)**2)
        return coef, np.maximum(res,1e-6*scale)
    prev,res = fit()
    drift = np.inf
    for step in range(10):
        _,prob = _bisect_route(res[p], prices, g, B*len(p)/n)
        coef,res = fit(prob)
        diff = np.linalg.norm(coef-prev)/max(np.linalg.norm(prev),1e-9)
        prev = coef
        if diff<1e-5 or diff>=drift:
            break
        drift = diff
    route,_ = _bisect_route(res[rows],prices,g,B)
    count = min(n, int(np.floor((B-prices[route].sum()+1e-9)/g)))
    # In small pools an expected-budget route could reserve under one label.
    if count < 1:
        route[:] = prices.argmin()
        count = min(n, int(np.floor((B-prices[route].sum()+1e-9)/g)))
    pi = _fixed_pi(np.sqrt(res[rows,route]),count)
    pred = np.empty(n)
    for j in np.unique(route):
        active = np.flatnonzero(route==j)
        cols = np.flatnonzero(pat[j])
        pred[active] = buy(rows[active],cols+1) @ coef[j,cols]
    take = _systematic(pi,rng)
    labels = buy(rows[take],np.array([0]))[:,0]
    # Eq. 1, with fixed sample size replacing Bernoulli sampling.
    total = z[:,0].sum()+pred.sum()+((labels-pred[take])/pi[take]).sum()
    info = {'routes':{str(j+1):int((route==j).sum()) for j in np.unique(route)},
            'sweeps':step+1, 'deployment_gold':int(count),
            'min_pi':float(pi.min()), 'max_pi':float(pi.max())}
    return float(total/len(X)), info


def _lure_weight(N,M,m,q):
    return 1. if N==M else 1.+(N-M)/(N-m)*(1./((N-m+1)*q)-1.)


def ppat(X,buy,costs,budget,pilot,seed):
    """PPAT fixed lambda 1/2 with an online kernel surrogate and paid proxy."""
    X,c,p,rows,z,B,rng = _prepare(X,buy,costs,budget,pilot,seed,True)
    source = int(c[1:].argmin())+1
    N = len(rows)
    M = min(N,int(np.floor((B-N*c[source]+1e-9)/c[0])))
    proxy = np.empty(len(X))
    proxy[p] = z[:,source]
    proxy[rows] = buy(rows,np.array([source]))[:,0]
    offset = .5*(proxy[rows]-proxy[rows].mean())
    # Estimate E[(Y_i-offset_i)^2 | X_i, proxy_i] from acquired responses.
    features = np.column_stack((X,proxy))
    A = _kernel(features[rows], features)
    weights = A[:,p].sum(axis=1)
    first = A[:,p] @ z[:,0]
    second = A[:,p] @ np.square(z[:,0])
    left = np.ones(N,dtype=bool)
    value = 0.
    smallest,largest = np.inf,0.
    for m in range(1,M+1):
        active = np.flatnonzero(left)
        mean_sq = (second-2*offset*first)/weights+offset**2
        score = np.sqrt(np.maximum(mean_sq[active],1e-12))
        q = .95*score/score.sum()+.05/len(score)
        j = rng.choice(len(active),p=q)
        i = active[j]
        label = float(buy(rows[[i]],np.array([0]))[0,0])
        w = _lure_weight(N,M,m,float(q[j]))
        smallest,largest = min(smallest,w),max(largest,w)
        value += w*(label-offset[i])
        weights += A[:,rows[i]]
        first += A[:,rows[i]]*label
        second += A[:,rows[i]]*label**2
        left[i] = False
    info = {'lambda':.5,'source':source,'deployment_gold':int(M),
            'min_weight':smallest,'max_weight':largest}
    return float((z[:,0].sum()+N*value/M)/len(X)), info
