"""Vector figure for the exact attainable and pairwise count values."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator


def draw(output):
    if output.exists():
        raise FileExistsError(output)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                         'pdf.fonttype':42,'axes.edgecolor':'#70828c',
                         'axes.titleweight':'bold','axes.labelcolor':'#1f333d',
                         'axes.spines.top':False,'axes.spines.right':False,
                         'xtick.color':'#1f333d','ytick.color':'#1f333d'})
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.2,3.62),layout='constrained')
    blue,gray,brown = '#075f75','#63747d','#a24910'
    G, r = 10., .18
    delta = np.linspace(0,.5,501)
    V = np.where(delta<=r,G-(G-1)*delta/r,(.5-delta)/(.5-r))
    ax.plot(delta,G*(1-2*delta),color=gray,ls='--',lw=1.7,label='Gold and guess')
    ax.plot(delta,V,color=blue,lw=2.5,label='Attainable optimum')
    ax.scatter([0,r,.5],[G,1,0],color=blue,s=25,zorder=3)
    ax.annotate('All weak queries',xy=(r,1),xytext=(.136,3.55),
                arrowprops={'arrowstyle':'-','color':blue},color=blue,fontsize=10)
    ax.set(xlabel=r'Allowed error $\delta$',ylabel='Expected tariff',
           xlim=(-.01,.51),ylim=(-.3,10.5),yticks=np.arange(0,11,2))
    ax.set_title(r'(a)  Fixed weak tariff $C=1$',loc='left',fontsize=12)
    ax.legend(loc='upper right',frameon=False,fontsize=10)
    C = np.r_[np.geomspace(.001,6.4,400),8.]
    value = np.minimum(8.,40/9+5*C/9)
    bx.plot(C,value,lw=2.5,color=blue,label='Attainable optimum')
    bx.plot(C,np.minimum(C,8.),lw=2.0,ls='--',color=brown,
            label='Pairwise optimum')
    bx.fill_between(C,np.minimum(C,8.),value,color=blue,alpha=.065)
    bx.set_xscale('log')
    bx.set_xlim(.0008,9.5)
    bx.xaxis.set_major_locator(FixedLocator([.001,.01,.1,1,8]))
    bx.xaxis.set_major_formatter(FixedFormatter(['0.001','0.01','0.1','1','8']))
    bx.xaxis.set_minor_locator(NullLocator())
    bx.set(xlabel=r'Total weak tariff $C$ (log scale)',ylim=(-.22,8.5),
           yticks=np.arange(0,9,2))
    bx.set_title(r'(b)  Fixed error $\delta=0.1$',loc='left',fontsize=12)
    bx.annotate('',xy=(.01,4.45),xytext=(.01,.01),
                arrowprops={'arrowstyle':'<->','color':gray,'shrinkA':2,'shrinkB':2})
    bx.text(.014,2.12,r'$4.45 / 0.01 = 445$',color=blue,fontsize=10)
    bx.legend(loc='upper left',frameon=False,fontsize=10)
    for a in (ax,bx):
        a.set_axisbelow(True)
        a.grid(axis='y',alpha=.25)
    fig.savefig(output,metadata={'CreationDate':None,
               'Title':'Exact attainable cost and pairwise count optimum'})
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    draw(parser.parse_args().output)
