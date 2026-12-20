"""Write the reproducible table and gate results to stdout from a replay directory."""
import csv
from pathlib import Path
import sys

folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('results')
def load(name,key):
    with (folder/name).open() as f:
        return {(int(float(r['cap'])*100),r[key]):r for r in csv.DictReader(f)}
out = load('outcomes.csv','method')
ci = load('contrasts.csv','comparator')
labels = {'capped':'Capped projection','gold_srs':'Uniform gold','multippi':'MultiPPI',
          'amppi':'AM-PPI','ppat':'PPAT','ppat_minimal':'PPAT (one proxy)',
          'validated':'MultiPPI (dual)','dictionary':'Dictionary pilot'}
def show(row,k,scale=1000):
    return f'{float(row[k])*scale:.2f}'
print(r'''\begin{table}[tb]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Scalar estimates under hard client caps on 64 paired worlds.
Cap and mean expenditure are percentages of census. Errors, differences
and limits use units of $10^{-3}$. Positive differences favor the
capped projection. The last column gives simultaneous 95\% limits.}
\label{tab:scalar-hard}
\begin{tabular}{lrrrrrr}
\toprule
Method & Cap & Spent & MAE & RMSE & Difference & Limits \\
\midrule''')
for b in (10,25):
    if b==25:
        print(r'\midrule')
    for key,label in labels.items():
        row = out[b,key]
        final = '--- & ---'
        if key!='capped':
            r = ci[b,key]
            final = (f"${show(r,'mae_difference')}$ & "
                     f"${show(r,'simultaneous_low')}, {show(r,'simultaneous_high')}$")
        print(f"{label} & {b} & {show(row,'spent_pct',1)} & {show(row,'mae')} & "
              f"{show(row,'rmse')} & {final} " + r'\\')
print(r'''\bottomrule
\end{tabular}
\end{table}
''')
for b in (10,25):
    a,z = out[b,'pooled'],out[b,'local']
    pooled = 'all 64 worlds' if a['returns']=='64' else f"{a['returns']} of 64 worlds"
    local = 'none' if z['returns']=='0' else z['returns']
    print(f"At {b}\\% the pooled gate returned in {pooled} and the")
    print(f"local gate in {local}. Mean costs including abstentions were")
    print(f"{show(a,'spent_pct',1)}\\% and {show(z,'spent_pct',1)}\\% of census, respectively.")
