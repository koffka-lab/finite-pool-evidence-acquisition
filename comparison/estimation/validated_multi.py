"""Independent optimization sensitivity for the frozen MultiPPI design."""
import numpy as np
from scipy.optimize import minimize
if __package__:
    from .methods import _patterns, _prepare, _covariance
else:
    from methods import _patterns, _prepare, _covariance


def _dual_fit(info, prices, budget, size):
    """Solve the normalized precision problem and compare feasible bounds."""
    k = info.shape[1]
    ratio = prices * size/budget
    unit = info[0,0,0]/max(1.,ratio[0])
    constraints = np.column_stack((ratio, np.ones(len(ratio))))
    normalized = info/unit
    # Work at unit target coordinate. Optimize the nuisance coordinates
    # and the two support-function prices for the budget and row bound.
    def fit(divisor,tol):
        mat = normalized/divisor[:,None,None]
        terms = constraints/divisor[:,None]
        def f(x):
            return x[-2]+x[-1]
        def g(x):
            z = np.r_[1.,x[:-2]]
            return terms@x[-2:] - np.einsum('j,ijk,k->i',z,mat,z)
        def dg(x):
            z = np.r_[1.,x[:-2]]
            return np.column_stack((-2*(mat@z)[:,1:],terms))
        x0 = np.r_[np.zeros(k-1),2.,.1]
        df = np.r_[np.zeros(k-1),1.,1.]
        sol = minimize(f,x0,jac=lambda x:df,method='SLSQP',
                       bounds=[(None,None)]*(k-1)+[(0,None)]*2,
                       constraints={'type':'ineq','fun':g,'jac':dg},
                       options={'ftol':tol,'maxiter':150})
        # Repair each solution independently to produce two feasible bounds.
        weights = np.maximum(0.,sol.multipliers/divisor)
        weights /= max(1., np.max(weights@constraints))
        w = np.r_[1.,sol.x[:-2]]
        ab = np.maximum(0.,sol.x[-2:])
        miss = np.einsum('j,ijk,k->i',w,normalized,w) - constraints@ab
        upper = ab.sum() + max(0.,miss.max())
        M = np.einsum('i,ijk->jk',weights,normalized)
        # Schur complement lower bound on achieved precision on active support.
        active = np.diag(M)[1:]>0.
        lower = M[0,0]
        if active.any():
            block = M[1:,1:][np.ix_(active,active)]
            v = M[0,1:][active]
            lower -= v @ np.linalg.solve(block,v)
        gap = upper/max(lower,1.e-35)-1.
        return weights,float(gap),int(sol.status)
    attempts = []
    for divisor,tol in ((ratio,1e-10), (1+ratio,1e-12),
                        (np.maximum(1.,normalized[:,0,0]),1e-11),
                        (np.maximum(ratio,1.),1e-9),
                        (np.ones(len(prices)),1e-12)):
        candidate = fit(divisor,tol)
        attempts.append(candidate)
        if candidate[2]==0 and -1e-9<=candidate[1]<=1e-7:
            break
    weights,gap,code = min(attempts,key=lambda q: (not -1e-9<=q[1]<=1e-6,q[2]!=0,abs(q[1])))
    return weights,dict(gap=gap,dual_status=code,attempts=len(attempts),
                        valid=bool(-1e-9<=gap<=1e-6))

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
    a = np.eye(k)[0]
    x,diagnostic = _dual_fit(info,prices,budget,size)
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
    return pat, counts, lam, diagnostic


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
            'slsqp_status':status['dual_status'], **status, 'coeff_error':float(np.abs(lam.sum(0)-np.eye(len(c))[0]).max())}
    return float((z[:,0].sum()+len(rows)*mean)/len(X)), info


