import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
plt.rcParams.update({'font.family':'Liberation Serif','font.size':8,'mathtext.fontset':'stix'})
LW=0.6
TXT={'en':dict(raw='Raw data (credit / fraud)',split='Stratified split: train 60 %, val. 20 %, test 20 %',
               clean='Cleaning (imputation, clipping, log, hour)',std=r'Standardization  $z=(x-\mu)/\sigma$',
               iff='Isolation Forest\n'+r'score $s(\mathbf{z})$',km='K-Means\n'+r'$d(\mathbf{z})$, cluster $c(\mathbf{z})$',
               cat=r'$[\mathbf{z},\, s,\, d,\, c]$',clf='Classifier (LR, KNN, SVM, DT, RF,\nXGB, LGBM, MLP); Optuna, 3-fold CV',
               thr='Threshold selection on validation set\n(F1-optimal or cost-optimal)',ev='Evaluation on test set (bootstrap CI)',
               fit='fitted on training data only'),
     'tr':dict(raw='Ham veri (kredi / dolandırıcılık)',split='Tabakalı bölme: eğitim %60, doğr. %20, test %20',
               clean='Temizleme (doldurma, kırpma, log, saat)',std=r'Standartlaştırma  $z=(x-\mu)/\sigma$',
               iff='Isolation Forest\n'+r'skoru $s(\mathbf{z})$',km='K-Means\n'+r'$d(\mathbf{z})$, küme $c(\mathbf{z})$',
               cat=r'$[\mathbf{z},\, s,\, d,\, c]$',clf='Sınıflandırıcı (LR, KNN, SVM, DT, RF,\nXGB, LGBM, MLP); Optuna, 3 katlı ÇD',
               thr='Doğrulama kümesinde eşik seçimi\n(F1-optimal veya maliyet-optimal)',ev='Test kümesinde değerlendirme (bootstrap GA)',
               fit='yalnızca eğitim verisiyle öğrenilir')}
def box(ax,cx,cy,w,h,t,fc='white',ls='-'):
    ax.add_patch(Rectangle((cx-w/2,cy-h/2),w,h,fc=fc,ec='black',lw=LW,ls=ls))
    ax.text(cx,cy,t,ha='center',va='center',fontsize=7,linespacing=1.15)
def arr(ax,x0,y0,x1,y1):
    ax.annotate('',xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>,head_length=0.35,head_width=0.15',color='black',lw=LW,shrinkA=0,shrinkB=0))
def draw(lang):
    T=TXT[lang]; W,Hf=3.45,3.55
    fig=plt.figure(figsize=(W,Hf)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,Hf); ax.axis('off')
    cx=W/2; bw=2.75; h=0.22; h2=0.34
    y={'raw':3.38,'split':3.04,'clean':2.62,'std':2.28,'hyb':1.80,'cat':1.40,'clf':1.04,'thr':0.58,'ev':0.20}
    box(ax,cx,y['raw'],bw,h,T['raw']); box(ax,cx,y['split'],bw,h,T['split'])
    box(ax,cx,y['clean'],bw,h,T['clean']); box(ax,cx,y['std'],bw,h,T['std'])
    xl,xr,sw=0.72,W-0.72,1.12
    box(ax,xl,y['hyb'],sw,h2,T['iff'],fc='#e6e6e6'); box(ax,xr,y['hyb'],sw,h2,T['km'],fc='#e6e6e6')
    box(ax,cx,y['clf'],bw,h2,T['clf']); box(ax,cx,y['thr'],bw,h2,T['thr']); box(ax,cx,y['ev'],bw,h,T['ev'])
    arr(ax,cx,y['raw']-h/2,cx,y['split']+h/2); arr(ax,cx,y['split']-h/2,cx,y['clean']+h/2); arr(ax,cx,y['clean']-h/2,cx,y['std']+h/2)
    # fan-out
    yb=y['std']-h/2-0.10
    ax.plot([cx,cx],[y['std']-h/2,yb],'k-',lw=LW); ax.plot([xl,xr],[yb,yb],'k-',lw=LW)
    arr(ax,xl,yb,xl,y['hyb']+h2/2); arr(ax,xr,yb,xr,y['hyb']+h2/2)
    r=0.075; arr(ax,cx,yb,cx,y['cat']+r)
    ax.text(cx+0.04,(yb+y['hyb'])/2+0.02,r'$\mathbf{z}$',ha='left',va='center',fontsize=8)
    # fan-in
    ax.add_patch(Circle((cx,y['cat']),r,fc='white',ec='black',lw=LW)); ax.text(cx,y['cat'],'+',ha='center',va='center',fontsize=7)
    for x in (xl,xr):
        ax.plot([x,x],[y['hyb']-h2/2,y['cat']],'k-',lw=LW)
        arr(ax,x,y['cat'],cx+(r if x>cx else -r),y['cat'])
    ax.text(cx+r+0.05,y['cat']-0.10,T['cat'],ha='left',va='center',fontsize=7)
    arr(ax,cx,y['cat']-r,cx,y['clf']+h2/2); arr(ax,cx,y['clf']-h2/2,cx,y['thr']+h2/2); arr(ax,cx,y['thr']-h2/2,cx,y['ev']+h/2)
    # dashed frame: cleaning .. classifier
    x0,x1=0.06,W-0.06; ytop=y['clean']+h/2+0.07; ybot=y['clf']-h2/2-0.06
    ax.add_patch(Rectangle((x0,ybot),x1-x0,ytop-ybot,fc='none',ec='black',lw=0.5,ls=(0,(4,2.5))))
    ax.text(x1-0.04,ytop+0.035,T['fit'],ha='right',va='bottom',fontsize=6.5,style='italic')
    for ext in ('png','pdf'): fig.savefig(f'/tmp/build/figs2/pipeline_{lang}.{ext}',dpi=600)
    plt.close(fig)
for l in ('en','tr'): draw(l)
