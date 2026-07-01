"""实验3：锁定生产用的精确特征集+超参。用生产同名特征 + 节假日因素分类列 + log目标。"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, time
from sqlalchemy import create_engine, text
from store_backtest import metrics, EVAL_DAYS
URL="mysql+pymysql://root:1234@localhost:3306/youdiantuijian?charset=utf8mb4"

def load():
    eng=create_engine(URL); c=eng.connect()
    df=pd.read_sql(text("""SELECT 日期,SUM(实际销售金额) gmv FROM 订单明细
        WHERE 商品名称 NOT LIKE '%%退%%' AND 商品名称 NOT LIKE '%%赠%%' GROUP BY 日期 ORDER BY 日期"""),c)
    df['日期']=pd.to_datetime(df['日期']); df=df.set_index('日期').asfreq('D')
    hol=pd.read_sql(text("SELECT date_name,if_holiday FROM holiday"),c); hol['日期']=pd.to_datetime(hol['date_name']); hol=hol.set_index('日期')
    hf=pd.read_sql(text("SELECT 日期,节假日因素 FROM holiday_factor"),c); hf['日期']=pd.to_datetime(hf['日期']); hf=hf.set_index('日期')
    df['是否节假日']=(hol['if_holiday'].reindex(df.index)=='1').astype(int)
    df['节假日因素']=hf['节假日因素'].reindex(df.index).fillna('普通日').astype(str)
    w=pd.read_sql(text("SELECT daytime,day_air_temperature,night_air_temperature,day_weather FROM weather WHERE district_name='小店区'"),c)
    w['日期']=pd.to_datetime(w['daytime']); w=w.dropna(subset=['日期']).drop_duplicates('日期').set_index('日期')
    df['最大温度']=pd.to_numeric(w['day_air_temperature'].reindex(df.index),errors='coerce')
    df['最小温度']=pd.to_numeric(w['night_air_temperature'].reindex(df.index),errors='coerce')
    df['是否下雨']=w['day_weather'].reindex(df.index).fillna('').str.contains('雨').astype(int)
    df[['最大温度','最小温度']]=df[['最大温度','最小温度']].ffill().bfill()
    df['周几']=df.index.weekday+1; df['是否周末']=(df.index.weekday>=5).astype(int)
    return df

def feats(df):
    f=df.copy(); g=f['gmv']
    f['昨日销售额']=g.shift(1)
    f['上周同周几销售额']=g.shift(7); f['上上周同周几销售额']=g.shift(14)
    f['近7天均销']=g.shift(1).rolling(7,min_periods=1).mean()
    f['近4周同周几均值']=g.groupby(f['周几']).transform(lambda s:s.shift(1).rolling(4,min_periods=1).mean())
    f['销量环比']=f['昨日销售额']/(f['近7天均销']+1e-6)
    f['同周几增长率_昨日除上周同周几']=f['昨日销售额']/(f['上周同周几销售额']+1e-6)
    return f

SETS={
 'lean11':['周几','是否周末','是否节假日','是否下雨','最大温度','昨日销售额','上周同周几销售额','上上周同周几销售额','近7天均销','近4周同周几均值','节假日因素'],
 'lean14':['周几','是否周末','是否节假日','是否下雨','最大温度','最小温度','昨日销售额','上周同周几销售额','上上周同周几销售额','近7天均销','近4周同周几均值','销量环比','同周几增长率_昨日除上周同周几','节假日因素'],
}
CAT=['周几','是否周末','是否节假日','是否下雨','节假日因素']
def cb(train, feat_cols, ti_row, depth, iters, lr, l2):
    from catboost import CatBoostRegressor
    tr=train.dropna(subset=['gmv']); tr=tr[tr['上周同周几销售额'].notna()]
    if len(tr)<30: return np.nan
    cc=[c for c in CAT if c in feat_cols]
    X=tr[feat_cols].copy()
    for c in cc: X[c]=X[c].astype(str)
    y=np.log1p(tr['gmv'].values.astype(float))
    m=CatBoostRegressor(iterations=iters,depth=depth,learning_rate=lr,l2_leaf_reg=l2,loss_function='RMSE',
        random_seed=42,verbose=False,allow_writing_files=False)
    m.fit(X,y,cat_features=cc)
    xr=ti_row[feat_cols].copy()
    for c in cc: xr[c]=xr[c].astype(str)
    return float(np.expm1(m.predict(xr)[0]))

def run():
    df=load(); f=feats(df); idx=f.index; start=len(idx)-EVAL_DAYS
    configs={
      'lean11_d4_i400':('lean11',4,400,0.04,8),
      'lean14_d4_i400':('lean14',4,400,0.04,8),
      'lean14_d4_i500':('lean14',4,500,0.04,10),
      'lean14_d3_i400':('lean14',3,400,0.05,8),
      'lean14_d5_i600':('lean14',5,600,0.04,6),
    }
    res={k:[] for k in configs}; act=[]; dates=[]
    t0=time.time()
    for i in range(start,len(idx)):
        ti=idx[i]; act.append(f.loc[ti,'gmv']); dates.append(ti)
        ti_row=f.loc[[ti]]
        for k,(s,d,it,lr,l2) in configs.items():
            res[k].append(cb(f.iloc[:i], SETS[s], ti_row, d,it,lr,l2))
    print(f"done {time.time()-t0:.1f}s\n")
    act=pd.Series(act,index=dates); preds=pd.DataFrame(res,index=dates)
    rows=[]
    for col in preds.columns:
        mt=metrics(act,preds[col]); mt['model']=col; rows.append(mt)
    rep=pd.DataFrame(rows).set_index('model').sort_values('WMAPE')
    for c in ['MAE','RMSE','bias']: rep[c]=rep[c].round(0)
    for c in ['WMAPE','MAPE']: rep[c]=(rep[c]*100).round(1)
    print(rep[['MAE','RMSE','WMAPE','MAPE','bias']].to_string())
    we=act.index.weekday>=5
    print("\n周末/工作日 WMAPE%:")
    for col in preds.columns:
        print(f"  {col:18s} 周末 {metrics(act[we],preds[col][we])['WMAPE']*100:5.1f} | 工作日 {metrics(act[~we],preds[col][~we])['WMAPE']*100:5.1f}")
if __name__=='__main__': run()
