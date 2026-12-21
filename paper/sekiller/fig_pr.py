"""PR curves for the paper. usage: python fig_pr.py <dir with test_predictions_*.parquet>"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve
plt.rcParams.update({'font.family':'Liberation Serif','font.size':8,'axes.linewidth':0.5,'xtick.major.width':0.5,'ytick.major.width':0.5,
                     'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
                     'legend.fontsize':7,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7})
D=sys.argv[1]
NAMES={'logreg':'LR','rf':'RF','xgb':'XGB','lgbm':'LGBM'}
COL=['#000000','#1f5fbf','#c0392b']   # black, blue, red
MOD={'credit':['rf','xgb','lgbm'],'fraud':['rf','xgb','lgbm']}
L={'en':dict(x='Recall',y='Precision',b='baseline',h='hybrid',a='(a) Credit risk',f='(b) Fraud detection',prev='default rate',prevf='fraud rate'),
   'tr':dict(x='Duyarlılık',y='Kesinlik',b='temel',h='hibrit',a='(a) Kredi riski',f='(b) Dolandırıcılık tespiti',prev='temerrüt oranı',prevf='dolandırıcılık oranı')}
def interp(y,p):
    pr,rc,_=precision_recall_curve(y,p)
    pr=np.maximum.accumulate(pr)   # recall is decreasing: max precision at recall >= r
    return rc,pr
def fmt(lang,ax):
    if lang=='tr':
        f=matplotlib.ticker.FuncFormatter(lambda v,_: f'{v:.1f}'.replace('.',','))
        ax.xaxis.set_major_formatter(f); ax.yaxis.set_major_formatter(f)
def panel(ax,ds,lang):
    d=pd.read_parquet(f'{D}/test_predictions_{ds}.parquet'); y=d['y'].to_numpy(); T=L[lang]
    for i,m in enumerate(MOD[ds]):
        for v in ('baseline','hybrid'):
            rc,pr=interp(y,d[f'proba_{m}_{v}'].to_numpy())
            ax.plot(rc,pr,color=COL[i],lw=0.8 if v=='baseline' else 0.8,ls='-',drawstyle='steps-post',zorder=3)
            if v=='hybrid':
                g=np.arange(0.05,1.0,0.1) if ds=='credit' else np.arange(0.525,1.0,0.05)
                pg=np.interp(g,rc[::-1],pr[::-1])
                ax.plot(g,pg,ls='none',marker='o',ms=2.6,mfc='white',mec=COL[i],mew=0.6,zorder=4)
    base=y.mean()
    if ds=='credit': ax.axhline(base,color='0.5',lw=0.5,zorder=1)
    lab=(f"{T['prev']} = {base:.3f}" if ds=='credit' else f"{T['prevf']} = {base:.4f}"); lab=lab.replace('.',',') if lang=='tr' else lab
    if ds=='credit': ax.text(0.02,base+0.015,lab,ha='left',va='bottom',fontsize=6.5,color='0.35')
    ax.set_xlim((0,1) if ds=='credit' else (0.5,1)); ax.set_ylim(0,1.02)
    ax.set_xlabel(T['x']); ax.set_ylabel(T['y']); fmt(lang,ax)
    ax.grid(True,color='0.88',lw=0.4,zorder=0)
    h=[Line2D([],[],color=COL[i],lw=0.8,label=NAMES[m]) for i,m in enumerate(MOD[ds])]
    h+=[Line2D([],[],color='0.3',lw=0.8,label=T['b']),Line2D([],[],color='0.3',lw=0.8,marker='o',ms=2.6,mfc='white',mew=0.6,label=T['h'])]
    ax.legend(handles=h,loc='upper right' if ds=='credit' else 'lower left',frameon=True,framealpha=1,edgecolor='0.6',fancybox=False,handlelength=1.8,borderpad=0.4,labelspacing=0.25).get_frame().set_linewidth(0.4)
    ax.set_title(T['a'] if ds=='credit' else T['f'],fontsize=8,pad=3)
for lang in ('en','tr'):
    fig,axs=plt.subplots(2,1,figsize=(3.45,4.5))
    panel(axs[0],'credit',lang); panel(axs[1],'fraud',lang)
    fig.tight_layout(pad=0.3,h_pad=0.8)
    for ext in ('png','pdf'): fig.savefig(f'/tmp/build/figs2/pr_{lang}.{ext}',dpi=600)
    plt.close(fig)
