"""Publication figures and compact tables from the complete locked analysis."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_historical_recycling_20261208 import ROOT
STUDY='kais_historical_recycling_confirmation_20261208'

def main():
    p=ROOT/'reports'/STUDY;s=json.loads((p/'summary.json').read_text())
    table=pd.read_csv(p/'policy_results.csv');cells=sorted(table.cell_id.unique())
    fig,(ax,ax2)=plt.subplots(1,2,figsize=(7.0,4.4),gridspec_kw={'width_ratios':[1.35,1]},layout='constrained')
    colors={'empirical_gold':'#2d4967','matched_PPSSL':'#b65b26'}
    markers={'empirical_gold':'o','matched_PPSSL':'s'};names={'empirical_gold':'Gold','matched_PPSSL':'Matched PP-SSL'}
    for k,cell in enumerate(cells):
        for offset,role in [(-.14,'empirical_gold'),(.14,'matched_PPSSL')]:
            r=next(r for r in s['contrasts'] if r['cell_id']==cell and r['reference']==role)
            gain=-r['loss_difference'];interval=r['loss_simultaneous_interval'];y=len(cells)-1-k+offset
            if interval is not None:
                lo,hi=-interval[1],-interval[0]
                ax.errorbar(gain,y,xerr=[[gain-lo],[hi-gain]],fmt=markers[role],ms=3.6,
                    lw=1.05,capsize=2.1,color=colors[role],label=names[role] if k==0 else None)
            else:ax.plot(gain,y,markers[role],ms=3.6,color=colors[role],label=names[role] if k==0 else None)
            saving=-100*r['J_difference']/r['reference_J']
            ax2.plot(saving,y,markers[role],ms=3.6,color=colors[role])
    labels=[]
    for cell in cells:
        sigma,task,cap=cell.split('_');labels.append(f"{float(sigma[1:].replace('p','.')):.2f} / {task} / {100*float(cap[1:].replace('p','.')):.0f}%")
    yt=np.arange(len(cells)-1,-1,-1)
    for a in [ax,ax2]:
        a.set_yticks(yt);a.axvline(0,color='#777777',lw=.8);a.grid(axis='x',alpha=.22)
        a.tick_params(labelsize=8);a.spines[['top','right']].set_visible(False);a.set_ylim(-.55,len(cells)-.45)
    ax.set_yticklabels(labels,fontsize=8);ax2.set_yticklabels([])
    ax.set_xlabel('Clean cross-entropy gain (nats)',fontsize=9)
    ax.set_title('Paired gain and simultaneous interval',fontsize=9)
    ax.set_ylabel('Feature SD / ontology / reference cap',fontsize=8.5)
    ax2.set_xlabel('Observed mean J saving (%)',fontsize=9)
    ax2.set_title('Resource-cost saving (descriptive)',fontsize=9)
    ax.legend(loc='lower right',fontsize=8,frameon=False)
    fig.savefig(p/'synthetic_confirmation.pdf',bbox_inches='tight');fig.savefig(p/'synthetic_confirmation.png',dpi=220,bbox_inches='tight');plt.close(fig)
    caption=('Left: reference-minus-candidate mean clean cross-entropy on 80 independent paired worlds. Error bars are approximate bootstrap simultaneous 95% intervals for the 32 predeclared loss/J contrasts. Right: observed mean J savings divided by the reference mean J; these percentages are descriptive. J = acquisition tariff + 10 × computation seconds + 10⁻⁶ × logical bytes is a declared experimental resource scenario, not currency. Positive values favor the candidate; every prespecified contrast is displayed.')
    (p/'synthetic_confirmation_caption.txt').write_text(caption+'\n')
    tex=['\\begin{table}[t]','\\centering\\small',
         '\\caption{Independent synthetic prediction and resource-cost results over 80 paired worlds. Positive savings favor the selected method. All tariffs and computation/communication components are charged.}',
         '\\label{tab:synthetic-confirmed}',
         '\\begin{tabular}{llrrrrrr}','\\toprule',
         'SD & Task & Cap & Proposed CE & Gold CE & PP-SSL CE & $J$ saved: gold & $J$ saved: PP-SSL \\\\',
         '\\midrule']
    for cell in cells:
        q=table[table.cell_id==cell];a=q[q.selected_role=='candidate'].iloc[0];g=q[q.selected_role=='empirical_gold'].iloc[0];b=q[q.selected_role=='matched_PPSSL'].iloc[0]
        sigma,task,cap=cell.split('_');sd=float(sigma[1:].replace('p','.'));budget=100*float(cap[1:].replace('p','.'))
        values=[a.cross_entropy_mean,g.cross_entropy_mean,b.cross_entropy_mean];formatted=[f'{v:.4f}' for v in values]
        formatted[int(np.argmin(values))]='\\textbf{'+formatted[int(np.argmin(values))]+'}'
        tex.append(f"{sd:.2f} & {task.capitalize()} & {budget:.0f}\\% & "+' & '.join(formatted)+f" & {g.primary_J_mean-a.primary_J_mean:.1f} & {b.primary_J_mean-a.primary_J_mean:.1f} \\\\")
    tex+=['\\bottomrule','\\end{tabular}','\\end{table}']
    (p/'synthetic_results_table.tex').write_text('\n'.join(tex)+'\n')
    print('Wrote figure PNG/PDF,caption and compact LaTeX table to',p)
if __name__=='__main__':main()
