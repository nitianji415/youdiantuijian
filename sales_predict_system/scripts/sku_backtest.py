"""SKU 层 T+1 件数 walk-forward 回测：基线 vs 精简池化 catboost。
评估末 EVAL_DAYS 天。只评估当天有售卖记录或近期活跃的 SKU。"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, time
from sqlalchemy import create_engine, text
URL="mysql+pymysql://root:1234@localhost:3306/youdiantuijian?charset=utf8mb4"
EVAL_DAYS=14
MIN_DAYS=40   # 只回测有足够历史的 SKU

def load():
    c=create_engine(URL).connect()
    d=pd.read_sql(text("""SELECT 日期, 商品条码, 商品类别, SUM(数量) qty
        FROM 订单明细 WHERE 商品名称 NOT LIKE '%退%' AND 商品名称 NOT LIKE '%赠%'
        GROUP BY 日期, 商品条码, 商品类别"""),c)
    d['日期']=pd.to_datetime(d['日期'])
    days=d.groupby('商品条码')['日期'].nunique()
    keep=days[days>=MIN_DAYS].index.tolist()
    d=d[d['商品条码'].isin(keep)].copy()
    cat_map=d.groupby('商品条码')['商品类别'].agg(lambda s:s.mode().iloc[0])
    dates=pd.date_range(d['日期'].min(),d['日期'].max(),freq='D')
    grid=pd.MultiIndex.from_product([dates,keep],names=['日期','商品条码']).to_frame(index=False)
    d=grid.merge(d[['日期','商品条码','qty']],on=['日期','商品条码'],how='left').fillna({'qty':0.0})
    d['商品类别']=d['商品条码'].map(cat_map)
    hol=pd.read_sql(text("SELECT date_name,if_holiday FROM holiday"),c); hol['日期']=pd.to_datetime(hol['date_name']); hol=hol.set_index('日期')
    d['是否节假日']=(hol['if_holiday'].reindex(d['日期']).values=='1').astype(int)
    d['周几']=d['日期'].dt.weekday+1; d['是否周末']=(d['日期'].dt.weekday>=5).astype(int)
    return d.sort_values(['商品条码','日期']).reset_index(drop=True), keep, dates

def add_feats(d):
    d=d.copy(); g=d.groupby('商品条码',group_keys=False)
    d['lag1']=g['qty'].shift(1); d['lag7']=g['qty'].shift(7); d['lag14']=g['qty'].shift(14)
    d['roll7']=g['qty'].transform(lambda s:s.shift(1).rolling(7,min_periods=1).mean())
    d['roll14']=g['qty'].transform(lambda s:s.shift(1).rolling(14,min_periods=1).mean())
    d['roll28']=g['qty'].transform(lambda s:s.shift(1).rolling(28,min_periods=1).mean())
    d['sw4']=d.groupby(['商品条码','周几'])['qty'].transform(lambda s:s.shift(1).rolling(4,min_periods=1).mean())
    return d

FEATS=['商品条码','商品类别','周几','是否周末','是否节假日','lag1','lag7','lag14','roll7','roll14','sw4']
CAT=['商品条码','商品类别']
def sku_model(train, day_rows, depth, iters, logt=True, loss='RMSE'):
    from catboost import CatBoostRegressor
    tr=train.dropna(subset=['lag7'])
    if len(tr)<200: return None
    X=tr[FEATS].copy()
    for c in CAT: X[c]=X[c].astype(str)
    y=np.log1p(tr['qty'].clip(lower=0)) if logt else tr['qty']
    m=CatBoostRegressor(iterations=iters,depth=depth,learning_rate=0.05,l2_leaf_reg=8,
        loss_function=loss,random_seed=42,verbose=False,allow_writing_files=False)
    m.fit(X,y,cat_features=CAT)
    Xt=day_rows[FEATS].copy()
    for c in CAT: Xt[c]=Xt[c].astype(str)
    p=m.predict(Xt); p=np.expm1(p) if logt else p
    return np.clip(p,0,None)

def wmape(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    return np.abs(y-p).sum()/(np.abs(y).sum()+1e-6)

def run():
    d,skus,dates=load(); d=add_feats(d)
    eval_dates=dates[-EVAL_DAYS:]
    methods=['recent7','sw4','lag7','cat_lean_log','catRich_d8i800']
    store={m:[] for m in methods}
    t0=time.time()
    for dt in eval_dates:
        day=d[d['日期']==dt].copy()
        y=day['qty'].values
        train=d[d['日期']<dt]
        store['recent7'].append((y, day['roll7'].fillna(0).values))
        store['sw4'].append((y, day['sw4'].fillna(day['roll7']).fillna(0).values))
        store['lag7'].append((y, day['lag7'].fillna(day['roll7']).fillna(0).values))
        pl=sku_model(train, day, 4, 300, logt=True)
        store['cat_lean_log'].append((y, pl if pl is not None else day['roll7'].fillna(0).values))
        pr=sku_model(train, day, 8, 800, logt=False)
        store['catRich_d8i800'].append((y, pr if pr is not None else day['roll7'].fillna(0).values))
    print(f"done {time.time()-t0:.1f}s, {len(eval_dates)} eval days, {len(skus)} SKUs (>= {MIN_DAYS}天)\n")
    rows=[]
    for m in methods:
        yy=np.concatenate([a for a,_ in store[m]]); pp=np.concatenate([b for _,b in store[m]])
        mae=np.abs(yy-pp).mean()
        rows.append((m, wmape(yy,pp)*100, mae))
    rep=pd.DataFrame(rows,columns=['method','WMAPE%','MAE(件)']).sort_values('WMAPE%')
    rep['WMAPE%']=rep['WMAPE%'].round(1); rep['MAE(件)']=rep['MAE(件)'].round(2)
    print("==== SKU 层 T+1 件数 WMAPE ====")
    print(rep.to_string(index=False))
    # 按品类聚合后再看（SKU合计到品类的误差）
    print("\n(注: SKU件数WMAPE天然高，因低计数+高离散)")
if __name__=='__main__': run()
