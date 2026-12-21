import sys, time, optuna, numpy as np, pandas as pd
sys.path.insert(0,'/home/user/hibrit-kredi-fraud')
from sklearn.metrics import average_precision_score as ap
from src.data import load_credit, load_fraud, split_data
from src.models import SUBSAMPLED_MODELS, make_pipeline, subsample, suggest_params
from src.tune import tune
optuna.logging.set_verbosity(optuna.logging.WARNING)
ds=sys.argv[1]; models=sys.argv[2].split(',')
X,y=load_credit() if ds=='credit' else load_fraud()
p=split_data(X,y); (Xtr,ytr),(Xva,yva),(Xte,yte)=p['train'],p['val'],p['test']
pw=float((ytr==0).sum()/ytr.sum()); k=2
out={'y':yte.to_numpy()}
for name in models:
    for v in ('baseline','hybrid'):
        t0=time.time()
        Xf,yf=subsample(Xtr,ytr,20000) if name in SUBSAMPLED_MODELS else (Xtr,ytr)
        Xt,yt=subsample(Xf,yf,50000)
        best=tune(ds,name,v,Xt,yt,n_trials=10 if name in SUBSAMPLED_MODELS else 25,timeout=600,n_clusters=k)
        pipe=make_pipeline(ds,name,v,suggest_params(name,optuna.trial.FixedTrial(best)),n_clusters=k,pos_weight=pw).fit(Xf,yf)
        pv=pipe.predict_proba(Xva)[:,1]; pt=pipe.predict_proba(Xte)[:,1]
        out[f'proba_{name}_{v}']=pt
        print(ds,name,v,f'val={ap(yva,pv):.4f} test={ap(yte,pt):.4f} {time.time()-t0:.0f}s',flush=True)
        pd.DataFrame(out).to_parquet(f'/tmp/build/repro/test_predictions_{ds}.parquet')
