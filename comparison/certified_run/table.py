"""Write the complete six-cell LaTeX table to stdout from saved CSVs."""
from pathlib import Path
import csv
import sys

def read(path,key):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    return {(r['task'],float(r['radius']),r[key]):r for r in rows}

def table(folder):
    cells=read(folder/'cells.csv','policy')
    contrasts=read(folder/'contrasts.csv','comparator')
    rows=[]
    for task in ('coarse','fine'):
        for eps in (.05,.10,.20):
            c=[cells[task,eps,k] for k in ['adaptive','fixed','first']]
            count='/'.join(r['returns'] for r in c)
            cost='/'.join(f"{float(r['mean_tariff_pct']):.2f}" for r in c)
            j=contrasts[task,eps,'first']
            interval='--'
            if j['joint_difference_pp']:
                interval=f"{float(j['joint_difference_pp']):.3f}"
                if j['joint_low']:
                    interval+=f" [{float(j['joint_low']):.3f}, {float(j['joint_high']):.3f}]"
            rows.append(' & '.join([task.title(),f'{eps:.2f}',count,cost,j['both'],interval])+r' \\')
    return r"""\begin{table}[t]
\centering\scriptsize\setlength{\tabcolsep}{2pt}
\caption{Stopping on 64 fresh paired worlds per cell. A, F and S denote
adaptive, fixed and first-affordable rules. Costs include abstentions and
are percentages of trusted census tariff. The final columns give the
number of joint A and S returns and their mean paired cost difference
in census percentage points. Brackets give approximate simultaneous
95\% intervals where estimable.}
\label{tab:cmp-certified}
\begin{tabular}{@{}lrrrrl@{}}
\toprule
Task & $\varepsilon$ & Returns A/F/S & Cost A/F/S (\%) & Joint & S minus A [95\%] \\
\midrule
"""+'\n'.join(rows)+r"""
\bottomrule
\end{tabular}
\end{table}
"""

if __name__=='__main__':
    print(table(Path(sys.argv[1])),end='')
