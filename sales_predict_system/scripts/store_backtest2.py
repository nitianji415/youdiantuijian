"""实验2：精炼方案 —— log目标 / 比值目标 / 鲁棒损失 / 集成。复用实验1数据与回测框架。"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, time
from store_backtest import load_data, _ml_frame, LEAN_FEATS, metrics, m_sameweekday4, m_prophet, EVAL_DAYS

def cat_target(tr_full, hist_idx, target_idx, feats, depth, iters, lr, loss='RMSE', logt=False, ratio=False):
    from catboost import CatBoostRegressor
    f=_ml_frame(tr_full); f['sw4base']=f['sw4'].replace(0,np.nan)
    train=f.loc[:hist_idx].dropna(subset=['gmv']); train=train[train['lag7'].notna()]
    if len(train)<30: return None
    cat=[c for c in ['wd','is_weekend','is_holiday','is_rain'] if c in feats]
    Xtr=train[feats].copy()
    for c in cat: Xtr[c]=Xtr[c].astype(str)
    y=train['gmv'].values.astype(float)
    if ratio:
        base=train['sw4base'].fillna(train['gmv'].mean()).values; ytr=np.log(y/base)
    elif logt: ytr=np.log1p(y)
    else: ytr=y
    m=CatBoostRegressor(iterations=iters,depth=depth,learning_rate=lr,l2_leaf_reg=6.0,
        loss_function=loss,random_seed=42,verbose=False,allow_writing_files=False)
    m.fit(Xtr,ytr,cat_features=cat)
    xr=f.loc[[target_idx],feats].copy()
    for c in cat: xr[c]=xr[c].astype(str)
    p=float(m.predict(xr)[0])
    if ratio:
        base_t=f.loc[target_idx,'sw4base']; base_t=base_t if pd.notna(base_t) else train['gmv'].mean()
        return float(np.exp(p)*base_t)
    if logt: return float(np.expm1(p))
    return p

MODELS={
 'cat_lean_rmse': lambda tf,r,h,t: cat_target(tf,h,t,LEAN_FEATS,4,300,0.05),
 'cat_lean_log':  lambda tf,r,h,t: cat_target(tf,h,t,LEAN_FEATS,4,300,0.05,logt=True),
 'cat_lean_huber':lambda tf,r,h,t: cat_target(tf,h,t,LEAN_FEATS,4,300,0.05,loss='Huber:delta=20000'),
 'cat_ratio_sw4': lambda tf,r,h,t: cat_target(tf,h,t,LEAN_FEATS,4,300,0.05,ratio=True),
 'cat_d3_i200':   lambda tf,r,h,t: cat_target(tf,h,t,LEAN_FEATS,3,200,0.04),
}

def run():
    df=load_data(); idx=df.index; start=len(idx)-EVAL_DAYS
    res={k:[] for k in list(MODELS)+['prophet','ens(cat_log+ratio+prophet)']}
    act=[]; dates=[]
    t0=time.time()
    for i in range(start,len(idx)):
        ti=idx[i]; hi=idx[i-1]; row=df.iloc[i]; act.append(row['gmv']); dates.append(ti)
        pcache={}
        for k,fn in MODELS.items():
            try: v=fn(df,row,hi,ti)
            except Exception: v=np.nan
            res[k].append(v); pcache[k]=v
        try: pp=m_prophet(df,row,hi,ti)
        except Exception: pp=np.nan
        res['prophet'].append(pp)
        comp=[pcache.get('cat_lean_log'),pcache.get('cat_ratio_sw4'),pp]
        comp=[x for x in comp if x==x]
        res['ens(cat_log+ratio+prophet)'].append(np.mean(comp) if comp else np.nan)
    print(f"done {time.time()-t0:.1f}s\n")
    act=pd.Series(act,index=dates); preds=pd.DataFrame(res,index=dates)
    rows=[]
    for col in preds.columns:
        mt=metrics(act,preds[col]); mt['model']=col; rows.append(mt)
    rep=pd.DataFrame(rows).set_index('model').sort_values('WMAPE')
    for c in ['MAE','RMSE','bias']: rep[c]=rep[c].round(0)
    for c in ['WMAPE','MAPE']: rep[c]=(rep[c]*100).round(1)
    print("==== 实验2 (WMAPE升序,%) ====")
    print(rep[['MAE','RMSE','WMAPE','MAPE','bias']].to_string())
    we=act.index.weekday>=5
    print("\n周末/工作日 WMAPE%:")
    for col in preds.columns:
        print(f"  {col:28s} 周末 {metrics(act[we],preds[col][we])['WMAPE']*100:5.1f} | 工作日 {metrics(act[~we],preds[col][~we])['WMAPE']*100:5.1f}")
if __name__=='__main__': run()
