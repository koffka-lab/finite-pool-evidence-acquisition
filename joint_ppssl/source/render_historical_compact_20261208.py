"""Complete paired-loss forest at the manuscript's 5.15-inch print width."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P=Path(__file__).resolve().parent/'reports/kais_historical_recycling_confirmation_20261208'
s=json.loads((P/'summary.json').read_text());cells=sorted(set(r['cell_id'] for r in s['contrasts']))
fig,ax=plt.subplots(figsize=(5.15,4.05),layout='constrained')
for k,cell in enumerate(cells):
    for offset,role,color,marker,name in [(-.14,'empirical_gold','#2d4967','o','Gold'),(.14,'matched_PPSSL','#b65b26','s','Matched PP-SSL')]:
        r=next(r for r in s['contrasts'] if r['cell_id']==cell and r['reference']==role)
        gain=-r['loss_difference'];lo,hi=-r['loss_simultaneous_interval'][1],-r['loss_simultaneous_interval'][0]
        ax.errorbar(gain,7-k+offset,xerr=[[gain-lo],[hi-gain]],fmt=marker,ms=3.5,lw=1,capsize=2,color=color,label=name if k==0 else None)
labels=[]
for cell in cells:
    sd,task,cap=cell.split('_');labels.append(f"{float(sd[1:].replace('p','.')):.2f} / {task} / {100*float(cap[1:].replace('p','.')):.0f}%")
ax.set_yticks(np.arange(7,-1,-1),labels,fontsize=8);ax.axvline(0,color='#777777',lw=.8)
ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False);ax.set_ylim(-.55,7.55)
ax.tick_params(axis='x',labelsize=8);ax.set_xlabel('Cross-entropy improvement (nats)',fontsize=8.5)
ax.set_ylabel('Feature SD / task / reference cap',fontsize=8);ax.legend(loc='lower right',fontsize=8,frameon=False)
fig.savefig(P/'synthetic_confirmation_compact.pdf',bbox_inches='tight');fig.savefig(P/'synthetic_confirmation_compact.png',dpi=250,bbox_inches='tight');plt.close(fig)
