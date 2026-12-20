"""Render the numerical table from checked CSV output."""
import csv, pathlib, argparse

def table(primary, extra, alternative):
    with (primary/'summary.csv').open() as f: rows=list(csv.DictReader(f))
    with (extra/'pilot_summary.csv').open() as f: pilot=list(csv.DictReader(f))
    with (alternative/'solver_summary.csv').open() as f: solver=list(csv.DictReader(f))
    if len(rows)!=9 or len(pilot)!=2 or len(solver)!=2: raise ValueError('Incomplete results')
    def texpair(a,b):
        if a=='' or b=='':return '---'
        return rf'${float(a)*1000:.2f}, {float(b)*1000:.2f}$'
    names={'gold_srs':'Uniform gold','amppi':'AM-PPI','multippi':'MultiPPI','ppat':'PPAT','adaptive':'Adaptive'}
    lines=[r'''\begin{table}[tb]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Single-coordinate accuracy on 64 synthetic worlds. Caps and
actual spending are percentages of full trusted-label cost. Mean absolute
error (MAE), root mean squared error (RMSE) and paired differences use
units of $10^{-3}$. The final column gives simultaneous 95\% limits for
each primary comparator's MAE minus projected adaptive MAE. The last four rows are sensitivities.}
\label{tab:cmp-projection}
\begin{tabular}{lrrrrrr}
\toprule
Method & Cap & Spent & MAE & RMSE & Difference & 95\% limits \\
\midrule''']
    for j,r in enumerate(rows):
        if j in (1,5): lines.append(r'\midrule')
        diff=r['mae_minus_adaptive']
        sign='---' if diff=='' else f"${float(diff)*1000:.2f}$"
        bounds=texpair(r['simultaneous_low'],r['simultaneous_high'])
        lines.append(' & '.join((names[r['method']],f"{100*float(r['cap']):.0f}",
            f"{float(r['tariff_percent']):.2f}", f"{float(r['mae'])*1000:.2f}",
            f"{float(r['rmse'])*1000:.2f}", sign,bounds))+r' \\')
    lines.extend([r'\midrule'])
    for r in [*solver,*pilot]:
        method='PPAT (one proxy)' if 'common_mae' in r else 'MultiPPI (dual)' 
        lines.append(' & '.join((method,f"{100*float(r['cap']):.0f}",
            f"{float(r['mean_cost_percent']):.2f}", f"{float(r['mae'])*1000:.2f}",
            f"{float(r['rmse'])*1000:.2f}", '---','---'))+r' \\')
    lines.append(r'''\bottomrule
\end{tabular}
\end{table}''')
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--main',type=pathlib.Path,default=pathlib.Path('analysis'))
    p.add_argument('--extra',type=pathlib.Path,default=pathlib.Path('sensitivity'))
    p.add_argument('--solver',type=pathlib.Path,default=pathlib.Path('solver_analysis'))
    a=p.parse_args()
    print(table(a.main,a.extra,a.solver),end='')
