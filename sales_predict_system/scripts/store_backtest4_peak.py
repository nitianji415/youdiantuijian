"""实验4：专攻峰值拟合。衡量 整体/周末/峰值(top20%) 的 WMAPE 与 峰值偏差(pred-actual)。
对比：当前部署(log+低权重) vs 高权重 vs 平滑校正 vs 原始RMSE vs 分位损失 vs 周末峰值上抬。"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, time
from store_backtest import load_data, _ml_frame, metrics, EVAL_DAYS

FEATS=['周几','是否周末','是否节假日','是否下雨','最大温度','昨日销售额',
       '上周同周几销售额','上上周同周几销售额','近7天均销','近4周同周几均值']
# 注意：脚本里用英文列，这里直接复用 _ml_frame 的列名映射
LEAN=['wd','is_weekend','is_holiday','is_rain','tmax','lag1','lag7','lag14','roll7','sw4']
CATF=['wd','is_weekend','is_holiday','is_rain']

def weights(df, we_w, pk_w, y, pk_q=0.8):
    w=np.ones(len(df))
    w[df['is_weekend'].values==1]*=we_w
    thr=np.nanquantile(y,pk_q); w[y>=thr]*=pk_w
    return w

def fit_predict(train, row_feat, depth, iters, logt, we_w, pk_w, loss='RMSE', smear=False):
    from catboost import CatBoostRegressor
    tr=train.dropna(subset=['gmv','lag7','sw4'])
    if len(tr)<30: return None
    X=tr[LEAN].copy()
    for c in CATF: X[c]=X[c].astype(str)
    y=tr['gmv'].values.astype(float)
    yt=np.log1p(y) if logt else y
    w=weights(tr,we_w,pk_w,y)
    m=CatBoostRegressor(iterations=iters,depth=depth,learning_rate=0.04,l2_leaf_reg=8,
        loss_function=loss,random_seed=42,verbose=False,allow_writing_files=False)
    m.fit(X,yt,sample_weight=w,cat_features=CATF)
    Xt=row_feat[LEAN].copy()
    for c in CATF: Xt[c]=Xt[c].astype(str)
    p=m.predict(Xt)
    if logt:
        if smear:
            resid=yt-m.predict(X); sf=np.mean(np.exp(resid))  # Duan smearing
            p=np.expm1(p)*sf
        else:
            p=np.expm1(p)
    return float(np.clip(p,0,None)[0])

MODELS={
 'A_当前部署(log,低权重)': dict(depth=4,iters=400,logt=True,we_w=1.2,pk_w=1.3),
 'B_log高权重':           dict(depth=4,iters=400,logt=True,we_w=1.6,pk_w=2.2),
 'C_log+平滑校正':        dict(depth=4,iters=400,logt=True,we_w=1.3,pk_w=1.4,smear=True),
 'D_原始RMSE高权重':      dict(depth=4,iters=400,logt=False,we_w=1.6,pk_w=2.2),
 'E_分位0.65':            dict(depth=4,iters=400,logt=False,we_w=1.3,pk_w=1.4,loss='Quantile:alpha=0.65'),
 'F_原始RMSE中权重':      dict(depth=5,iters=500,logt=False,we_w=1.4,pk_w=1.8),
}

def run():
    df=load_data(); idx=df.index; start=len(idx)-EVAL_DAYS
    f=_ml_frame(df)
    res={k:[] for k in MODELS}; act=[]; dates=[]
    t0=time.time()
    for i in range(start,len(idx)):
        ti=idx[i]; act.append(df.iloc[i]['gmv']); dates.append(ti)
        train=f.iloc[:i]; rowf=f.iloc[[i]]
        for k,cfg in MODELS.items():
            try: v=fit_predict(train,rowf,**cfg)
            except Exception as e: v=np.nan
            res[k].append(v)
    print(f"done {time.time()-t0:.1f}s, {len(act)} days\n")
    act=pd.Series(act,index=dates); preds=pd.DataFrame(res,index=dates)
    we=act.index.weekday>=5
    pk_thr=np.nanquantile(act.values,0.8); pk=act.values>=pk_thr
    print(f"峰值阈值(top20%)= {pk_thr:,.0f}, 峰值天数={pk.sum()}, 周末天数={we.sum()}\n")
    print(f"{'模型':22s} {'整体WMAPE':>9s} {'周末WMAPE':>9s} {'峰值WMAPE':>9s} {'峰值偏差(pred-act)':>16s}")
    for k in MODELS:
        p=preds[k]
        ov=metrics(act,p)['WMAPE']*100
        ww=metrics(act[we],p[we])['WMAPE']*100
        pw=metrics(act[pk],p[pk])['WMAPE']*100
        pb=(p[pk].values-act[pk].values)
        pb=np.nanmean(pb)
        print(f"{k:22s} {ov:8.1f}% {ww:8.1f}% {pw:8.1f}% {pb:15,.0f}")
    print("\n(峰值偏差越接近0越好；负=低估峰值，正=高估)")
if __name__=='__main__': run()
