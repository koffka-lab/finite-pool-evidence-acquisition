"""Regenerate the two supplement tables from the compact analysis."""
import csv
from itertools import product
from pathlib import Path
import sys

directory = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'results'
with (directory/'cells.csv').open() as fp:
    cells = {(r['task'],float(r['radius']),float(r['cap']),r['policy']):r for r in csv.DictReader(fp)}
with (directory/'contrasts.csv').open() as fp:
    pairs = {(r['task'],float(r['radius']),float(r['cap']),r['comparator']):r for r in csv.DictReader(fp)}
grid = list(product(('coarse','fine'),(.05,.10,.20),(.10,.25)))
arms = ('adaptive','effecxtive','fixed','first','gold')


def line(columns):
    print(' & '.join(columns) + r' \\')


def key(t,e,c):
    if (t,e,c) == ('fine',.05,.10):
        print(r'\midrule')
    return [t.capitalize(),f'{e:.2f}',f'{100*c:.0f}']


def difference(pair, name, digits=3):
    if not pair[name]:
        return r'--'
    vals = [pair[name+s] for s in ('','_low','_high')]
    rendered = [f'{float(v):.{digits}f}' if v else '' for v in vals]
    rendered = [s[1:] if s.startswith('-') and float(s) == 0 else s for s in rendered]
    x, lower, upper = rendered
    return f'${x}\\ [{lower},{upper}]$' if lower else f'${x}$'


print(r'''\begin{table}[tbp]
\centering\scriptsize\setlength{\tabcolsep}{2.6pt}
\caption{Full-matrix requests under the centered certificate. A denotes
adaptive, E EFFECXTIVE, F fixed, S first affordable, and G gold.
Counts are returns out of 64. Caps and mean costs are percentages of
census tariff. Costs include all requests, even those ending in abstention.}
\label{tab:matrix-centered}
\begin{tabular}{@{}lrrlrrrrr@{}}
\toprule
Task & $\epsilon$ & Cap & Returns A/E/F/S/G & A & E & F & S & G \\
\midrule''')
for t,e,c in grid:
    rows = [cells[t,e,c,a] for a in arms]
    line(key(t,e,c) + ['/'.join(r['returns'] for r in rows)] +
         [f"{float(r['mean_cost_pct']):.3f}" for r in rows])
print(r'''\bottomrule
\end{tabular}
\end{table}

\begin{table}[tbp]
\centering\scriptsize\setlength{\tabcolsep}{2.5pt}
\caption{Changing the audit ranking alone. Counts show joint returns and
how often A was cheaper, tied or costlier than E on joint returns.
The final column gives the mean paired cost of E minus A in census
percentage points on those returns, with approximate simultaneous
95\% intervals where estimable.}
\label{tab:matrix-ranking}
\begin{tabular}{@{}lrrrrl@{}}
\toprule
Task & $\epsilon$ & Cap (\%) & Joint & Cheaper/tied/costlier & E minus A \\
\midrule''')
for t,e,c in grid:
    q = pairs[t,e,c,'effecxtive']
    counts = '/'.join(q[k] for k in ('cheaper','tied','costlier'))
    line(key(t,e,c) + [q['both'],counts,difference(q,'joint_cost_pp',4)])
print(r'''\bottomrule
\end{tabular}
\end{table}''')
