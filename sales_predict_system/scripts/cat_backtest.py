"""品类层 walk-forward 回测：占比分配能力对比。
最终品类GMV会被强制缩放到门店总额，所以用【实际门店总额】缩放各方案的原始预测，
隔离出"分配占比"的真实技能。评估末 EVAL_DAYS 天。
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, time
from sqlalchemy import create_engine, text
URL="mysql+pymysql://root:1234@localhost:3306/youdiantuijian?charset=utf8mb4"
EVAL_DAYS=28

def load():
    c=create_engine(URL).connect()
    d=pd.read_sql(text("""SELECT 日期, 商品类别, SUM(实际销售金额) gmv, SUM(数量) qty
        FROM 订单明细 WHERE 商品名称 NOT LIKE '%退%' AND 商品名称 NOT LIKE '%赠%'
        GROUP BY 日期, 商品类别"""),c)
    d['日期']=pd.to_datetime(d['日期'])
    # 只保留有效品类（>=120天）
    keep=d.groupby('商品类别')['日期'].nunique()
    keep=keep[keep>=120].index.tolist()
    d=d[d['商品类别'].isin(keep)].copy()
    # 完整 日期×品类 网格，缺失补0
    dates=pd.date_range(d['日期'].min(),d['日期'].max(),freq='D')
    grid=pd.MultiIndex.from_product([dates,keep],names=['日期','商品类别']).to_frame(index=False)
    d=grid.merge(d,on=['日期','商品类别'],how='left').fillna({'gmv':0.0,'qty':0.0})
    # holiday
    hol=pd.read_sql(text("SELECT date_name,if_holiday FROM holiday"),c); hol['日期']=pd.to_datetime(hol['date_name']); hol=hol.set_index('日期')
    d['是否节假日']=(hol['if_holiday'].reindex(d['日期']).values=='1').astype(int)
    d['周几']=d['日期'].dt.weekday+1; d['是否周末']=(d['日期'].dt.weekday>=5).astype(int)
    # 门店总额（实际）
    store=d.groupby('日期')['gmv'].sum().rename('store_total')
    d=d.merge(store,on='日期')
    return d.sort_values(['商品类别','日期']).reset_index(drop=True), keep, dates

def add_feats(d):
    d=d.copy()
    g=d.groupby('商品类别',group_keys=False)
    d['lag1']=g['gmv'].shift(1)
    d['lag7']=g['gmv'].shift(7)
    d['roll7']=g['gmv'].transform(lambda s:s.shift(1).rolling(7,min_periods=1).mean())
    d['roll28']=g['gmv'].transform(lambda s:s.shift(1).rolling(28,min_periods=1).mean())
    d['sw4']=d.groupby(['商品类别','周几'])['gmv'].transform(lambda s:s.shift(1).rolling(4,min_periods=1).mean())
    d['share']=d['gmv']/(d['store_total']+1e-6)
    d['share_roll28']=d.groupby('商品类别')['share'].transform(lambda s:s.shift(1).rolling(28,min_periods=1).mean())
    d['share_sw4']=d.groupby(['商品类别','周几'])['share'].transform(lambda s:s.shift(1).rolling(4,min_periods=1).mean())
    return d

FEATS=['商品类别','周几','是否周末','是否节假日','lag1','lag7','roll7','roll28','sw4']
def cat_model(train, day_rows, depth=4, iters=300, logt=True):
    from catboost import CatBoostRegressor
    tr=train.dropna(subset=['lag7'])
    if len(tr)<50: return None
    X=tr[FEATS].copy(); X['商品类别']=X['商品类别'].astype(str)
    y=np.log1p(tr['gmv'].clip(lower=0)) if logt else tr['gmv']
    m=CatBoostRegressor(iterations=iters,depth=depth,learning_rate=0.05,l2_leaf_reg=8,
        loss_function='RMSE',random_seed=42,verbose=False,allow_writing_files=False)
    m.fit(X,y,cat_features=['商品类别'])
    Xt=day_rows[FEATS].copy(); Xt['商品类别']=Xt['商品类别'].astype(str)
    p=m.predict(Xt); p=np.expm1(p) if logt else p
    return np.clip(p,0,None)

def rescale(pred, store_total):
    s=pred.sum()
    return pred*(store_total/s) if s>0 else pred

def wmape(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    return np.abs(y-p).sum()/(np.abs(y).sum()+1e-6)

def run():
    d,cats,dates=load(); d=add_feats(d)
    eval_dates=dates[-EVAL_DAYS:]
    methods=['share_roll28','share_sw4','recent7_norm','catboost_lean','catRich_d8i800']
    err={m:[] for m in methods}; ytrue_all=[]
    t0=time.time()
    for dt in eval_dates:
        day=d[d['日期']==dt].copy()
        if day.empty: continue
        st=day['store_total'].iloc[0]
        y=day.set_index('商品类别')['gmv']
        train=d[d['日期']<dt]
        # baselines (share-based, rescaled)
        for m,col in [('share_roll28','share_roll28'),('share_sw4','share_sw4')]:
            sh=day.set_index('商品类别')[col].reindex(y.index).fillna(0).values
            pred=rescale(sh*st, st)  # share*store, then renormalize
            err[m].append((y.values,pred))
        # recent7 mean gmv normalized
        r7=day.set_index('商品类别')['roll7'].reindex(y.index).fillna(0).values
        err['recent7_norm'].append((y.values,rescale(r7,st)))
        # catboost lean
        pl=cat_model(train, day.set_index('商品类别').reindex(y.index).reset_index(), depth=4,iters=300,logt=True)
        err['catboost_lean'].append((y.values, rescale(pl,st) if pl is not None else r7))
        # rich-ish catboost (模拟线上深模型)
        pr=cat_model(train, day.set_index('商品类别').reindex(y.index).reset_index(), depth=8,iters=800,logt=False)
        err['catRich_d8i800'].append((y.values, rescale(pr,st) if pr is not None else r7))
    print(f"done {time.time()-t0:.1f}s, {len(err['share_roll28'])} eval days, {len(cats)} categories\n")
    print("==== 品类层 WMAPE（已按实际门店总额缩放）====")
    rows=[]
    for m in methods:
        yy=np.concatenate([a for a,_ in err[m]]); pp=np.concatenate([b for _,b in err[m]])
        rows.append((m, wmape(yy,pp)*100, np.abs(yy-pp).mean()))
    rep=pd.DataFrame(rows,columns=['method','WMAPE%','MAE']).sort_values('WMAPE%')
    rep['WMAPE%']=rep['WMAPE%'].round(1); rep['MAE']=rep['MAE'].round(0)
    print(rep.to_string(index=False))
if __name__=='__main__': run()
