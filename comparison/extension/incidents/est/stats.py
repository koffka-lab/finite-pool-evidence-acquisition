"""Seed-block resampling for approximate simultaneous intervals."""
import numpy as np
import pandas as pd

REPS = 20000
BOOTSTRAP = 28122026


def intervals(mat):
    """Rows are entire seed blocks. Columns form one simultaneous family."""
    x = mat.to_numpy(float)
    n = len(x)
    if not np.isfinite(x).all() or not mat.index.is_unique or n < 2:
        raise ValueError('Incomplete seed blocks')
    point = x.mean(0)
    rng = np.random.default_rng(BOOTSTRAP)
    boot = np.empty((REPS, x.shape[1]))
    # Use multinomial counts of the sampled indices to bound memory.
    for start in range(0, REPS, 250):
        ids = rng.integers(0,n,size=(250,n))
        counts = np.bincount((ids+n*np.arange(250)[:,None]).ravel(),minlength=250*n)
        boot[start:start+250] = counts.reshape(250,n) @ x / n
    se = boot.std(axis=0,ddof=1)
    active = (np.ptp(x,axis=0)>1.e-14) & (se>1.e-14)
    if active.any():
        q = np.quantile(np.abs((boot[:,active]-point[active])/se[active]).max(1),.95)
    else:
        q = np.nan
    width = np.where(active,q*se,np.nan)
    df = pd.DataFrame(dict(difference=point,mcse=x.std(0,ddof=1)/np.sqrt(n),
                           bootstrap_se=se,critical=q,lower=point-width,upper=point+width,
                           seeds=n,components=x.shape[1],varying=int(active.sum())),index=mat.columns)
    return df.reset_index()


def save(df, out, name, compact=False):
    args = dict(index=False,float_format='%.12g',lineterminator='\n')
    if compact:
        df.to_csv(out/(name+'.csv.gz'),compression={'method':'gzip','mtime':0},**args)
    else:
        df.to_csv(out/(name+'.csv'),**args)
