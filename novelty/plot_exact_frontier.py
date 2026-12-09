"""Plot analytic frontiers already checked by the independent finite-history LP."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
G=10.; r=.18

def frontier(delta, C):
    delta=np.asarray(delta)
    if C>=G*(1-2*r):return G*(1-2*delta)
    return np.where(delta<=r,G*(1-delta/r)+C*delta/r,C*(.5-delta)/(.5-r))

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(10.8,3.6),layout='constrained')
d=np.linspace(0,.5,501);a=axes[0]
a.plot(d,G*(1-2*d),color='#83929c',ls='--',lw=1.6,label='Gold and guess only')
a.plot(d,frontier(d,1),color='#125779',lw=2.3,label='Attained optimum')
a.scatter([0,r,.5],[G,1,0],color='#125779',s=28,zorder=3)
a.set(xlabel='Allowed error probability',ylabel='Expected tariff',title='(a) Exact frontier: total weak tariff 1',xlim=(0,.5),ylim=(-.25,10.6))
a.annotate('Full weak experiment',xy=(r,1),xytext=(.23,3.2),arrowprops={'arrowstyle':'-','color':'#435660'},fontsize=9)
a.legend(loc='upper right',frameon=False)
C=np.geomspace(.001,8,350);b=axes[1]
V=np.array([float(frontier(.1,c)) for c in C])
b.plot(C,V,color='#125779',lw=2.3,label='Attainable optimum')
b.plot(C,C,color='#c07932',lw=1.8,ls='--',label='Feasible pairwise-relaxation tariff')
b.axhline(G*(1-.1/r),color='#83929c',ls=':',lw=1.4,label='Positive limiting tariff')
b.set(xscale='log',xlabel='Total weak tariff',ylabel='Expected tariff',title='(b) Fixed confidence and source noise',ylim=(0,8.5))
b.legend(loc='upper left',frameon=False,fontsize=8.5)
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.17)
for ext in ('pdf','png'):
    fig.savefig(ROOT/'figures'/('novelty_exact_frontier.'+ext),dpi=190,bbox_inches='tight')
plt.close(fig)
(ROOT/'novelty/exact_frontier_plot_parameters.json').write_text(json.dumps({'source':'Theorem ncp:frontier and Corollary ncp:fixedgap','G':G,'eta':[.1,.1],'r':r,'left_total_weak_tariff':1,'right_fixed_delta':.1,'right_relaxation_curve':'Feasible value C, an upper bound on relaxation optimum, not a claim of solving the relaxation.'},indent=2)+'\n')
print('Rendered analytic frontier figure from the proved formulas.')
