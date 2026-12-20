"""Generate the exact article and supplement tables from the archived audit."""
from pathlib import Path
import argparse
import pandas as pd
from io import StringIO
p=argparse.ArgumentParser()
p.add_argument('results',type=Path)
p.add_argument('out',type=Path)
args=p.parse_args()
d=args.results
s=pd.read_csv(d/'primary.csv').set_index(['method','cap'])
a=pd.read_csv(d/'certificate.csv').set_index(['method','epsilon','cap'])
t=pd.read_csv(d/'selection.csv').set_index(['method','cap'])
c=pd.read_csv(d/'contrasts.csv').set_index(['method','cap'])
out=args.out
names={'uniform':'Uniform gold','calibrated':'Calibrated score','multippi':'MultiPPI','multippi_dual':'MultiPPI, dual check','amppi':'AM-PPI','ppat':'PPAT','ppat_lean':'PPAT, one-proxy pilot',
       'label_uniform':'Uniform + logistic','uncertainty_verify':'Uncertainty sampling','calm_ts':'CALM-TS','salient':'SALIENT'}
budgets=[.25,.40,.60]
def section(f,caption,label,header,style):
    print(r'\begin{table}[tbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}',file=f)
    print(r'\caption{'+caption+r'}\label{'+label+r'}',file=f)
    print(r'\begin{tabular}{@{}'+style+r'@{}}\toprule',file=f)
    print(header+r'\\\midrule',file=f)
def line(f,*values):print(' & '.join(map(str,values))+r'\\',file=f)
def end(f):print(r'\bottomrule\end{tabular}\end{table}',file=f)

with (out/'recorded_table.tex').open('w') as f:
    section(f,r'OpenRCA2 verification under three incremental budgets. Each cell averages 192 paired runs. The upper block gives absolute error in the estimated fraction of mistaken reference decisions, in percentage points. The lower block gives the percentage of cases still wrong after completing the binary audit. Gold columns count trusted labels purchased. Lower error is better within each block.',
            'tab:cmp-rca',r'& \multicolumn{2}{c}{25\%} & \multicolumn{2}{c}{40\%} & \multicolumn{2}{c}{60\%}\\ Method & Error & Gold & Error & Gold & Error & Gold','lrrrrrr')
    for m in names:
        if m in ['uniform','label_uniform']:
            title='Estimating the error rate' if m=='uniform' else 'Identifying individual mistakes'
            print(r'\multicolumn{7}{@{}l}{\textit{'+title+r'}}\\', file=f)
        line(f,names[m],*[v for b in budgets for v in ('%.2f'%s.loc[(m,b),'mean_loss'],'%.1f'%s.loc[(m,b),'gold'])])
    end(f)
with (out/'audit_tables.tex').open('w') as f:
    print(r'''\subsection{Disaggregated comparisons and uncertainty}
We kept all twelve combinations of original bank, resolution and view
together within each of 16 independently randomized acquisition orders.
The paired bootstrap resamples these 16 blocks 20,000 times. For each
block we average over the twelve panel settings before taking policy
differences. We use the 95th percentile of the maximum absolute centered
and standard-error-scaled difference within each of two families across
all three budgets. The first family includes the two numerical sensitivity
runs. The second contains the labeling comparisons. These are approximate
Monte Carlo uncertainty intervals conditional on this corpus, with limited
resolution from 16 blocks. Neither the 192 observations in a cell nor
the 146 cases represent independent replications of the acquisition study.
The supplemental files retain all panel values and paired contrasts.''',file=f)
    section(f,r'Incremental acquisition tariffs and paired differences in loss at the 40\% budget. The last column gives approximate simultaneous 95\% limits. Negative values favor the listed policy over the reference in its block. Adding 4,600 units to each tariff includes the historical training labels.','tab:cmp-pay',r'Method & 25\% & 40\% & 60\% & Difference at 40\%','lrrrr')
    for m in names:
        if m=='label_uniform':print(r'\midrule',file=f)
        if (m,.4) not in c.index: v='Reference'
        else:
            r=c.loc[(m,.4)]
            v='$%.2f\\ [%.2f,%.2f]$'%(r.difference,r.lower,r.upper)
        line(f,names[m],*['%.1f'%s.loc[(m,b),'spent'] for b in budgets],v)
    end(f)
    section(f,r'Selective decisions across 192 runs per budget. Counts aggregate repeated decisions on the same incidents. Errors among automatic decisions exclude purchases and abstentions. The last column reports the mean error percentage among all cases left unverified after completing abstentions.','tab:cmp-gate',r'Method & Cap & Gold & Auto. & Wrong & Unresolved & Error (\%)','lrrrrrr')
    for m in ('calm_ts','salient'):
        for b in budgets:
            r=t.loc[(m,b)]
            line(f,names[m],str(int(100*b))+r'\%',int(r.gold),int(r.accepted),int(r.wrong),int(r.unresolved),'%.2f'%s.loc[(m,b),'unverified_error'])
    end(f)
    section(f,r'Certificates for locked error-rate estimates. Each cell reports returns out of 192 under a total cap of 75\% of a trusted census. Columns in each block are ordered by first-stage cap. An entry of zero retains the incurred audit costs.','tab:cmp-hg',r'&\multicolumn{3}{c}{$\varepsilon=0.05$}&\multicolumn{3}{c}{$\varepsilon=0.10$}&\multicolumn{3}{c}{$\varepsilon=0.20$}\\Method & 25 & 40 & 60 & 25 & 40 & 60 & 25 & 40 & 60','lrrrrrrrrr')
    for m in names:
        if m=='label_uniform':print(r'\midrule',file=f)
        line(f,names[m],*[int(a.loc[(m,e,b),'returns']) for e in [.05,.10,.20] for b in budgets])
    end(f)

