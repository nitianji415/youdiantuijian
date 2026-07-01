"""对比同周几基线定义对比值模型的影响：当前(近3均值) vs 中位数(近4) vs 去最低再平均(近4)。
walk-forward 重训，重点看最近一周 + 被5/9暴跌拖累的周末。在服务器(有最新数据)上跑。"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from catboost import CatBoostRegressor
from ml.store import compute_sales_features
from ml.common import load_weather_from_sqlite, load_holiday_from_sqlite, load_sales_data_from_sqlite

w=load_weather_from_sqlite(); h=load_holiday_from_sqlite(); s=load_sales_data_from_sqlite()
df=compute_sales_features(s,w,h).dropna(subset=["补足后销售额"]).sort_values("日期").reset_index(drop=True)
df=df[df["上周同周几销售额"].notna()].reset_index(drop=True)

# 三种 walk-forward 同周几基线(只用过去的同周几值)
g=df.groupby("周几")["补足后销售额"]
df["base_mean3"]=df[["上周同周几销售额","上上周同周几销售额","上上上周同周几销售额"]].mean(axis=1)  # 近似当前生产
df["base_med4"]=g.transform(lambda x:x.shift(1).rolling(4,min_periods=2).median())
def _dropmin_mean(x):
    x=x.shift(1).rolling(4,min_periods=2)
    return x.apply(lambda a:(a.sum()-a.min())/(len(a)-1) if len(a)>1 else a.mean(), raw=True)
df["base_dropmin4"]=g.transform(_dropmin_mean)

LEAN=["周几","是否周末","是否节假日","节假日因素","是否下雨","最大温度","昨日销售额","上周同周几销售额","上上周同周几销售额","近7天均销","近4周同周几均值"]
CAT=["节假日因素"]

def wf(base_col, n_days=25):
    d=df[df[base_col].notna()&(df[base_col]>0)].reset_index(drop=True)
    out=[]
    start=len(d)-n_days
    for i in range(start,len(d)):
        tr=d.iloc[:i].copy()
        X=tr[LEAN].copy(); X["近4周同周几均值"]=tr[base_col]  # 用变体基线替换特征
        for c in CAT: X[c]=X[c].astype(str)
        base=tr[base_col].values
        y=np.log(np.maximum(tr["补足后销售额"].values,1.0)/base)
        m=CatBoostRegressor(iterations=400,depth=4,learning_rate=0.04,l2_leaf_reg=8,random_seed=42,verbose=False,allow_writing_files=False)
        m.fit(X,y,cat_features=CAT)
        row=d.iloc[[i]].copy(); Xr=row[LEAN].copy(); Xr["近4周同周几均值"]=row[base_col]
        for c in CAT: Xr[c]=Xr[c].astype(str)
        b=row[base_col].values[0]
        pred=float(np.exp(m.predict(Xr)[0])*b)
        out.append((d.loc[i,"日期"],int(d.loc[i,"周几"]),float(d.loc[i,"补足后销售额"]),pred,float(b)))
    return pd.DataFrame(out,columns=["日期","周几","实际","预测","基线"])

def wmape(a,p): a=np.array(a,float);p=np.array(p,float); return np.abs(a-p).sum()/np.abs(a).sum()*100
res={}
for name,col in [("当前-近3均值","base_mean3"),("中位数-近4","base_med4"),("去最低-近4","base_dropmin4")]:
    res[name]=wf(col)
ref=res["当前-近3均值"]
print("== 整体/最近一周 WMAPE% (n=25天 walk-forward) ==")
for name,r in res.items():
    last7=r.tail(7)
    bias=( (r["预测"]-r["实际"]).mean() )
    print(f"  {name:14s} 整体 {wmape(r['实际'],r['预测']):5.1f}% | 最近7天 {wmape(last7['实际'],last7['预测']):5.1f}% | 平均偏差 {bias:+,.0f}")
print("\n== 关键日 实际 vs 三方案预测 ==")
key=ref.copy().rename(columns={"预测":"当前","基线":"基线_当前"})[["日期","周几","实际","当前","基线_当前"]]
key["中位数"]=res["中位数-近4"]["预测"].values; key["去最低"]=res["去最低-近4"]["预测"].values
key["基线_去最低"]=res["去最低-近4"]["基线"].values
names=["一","二","三","四","五","六","日"]
key["周"]=key["周几"].map(lambda i:names[i-1])
show=key.tail(10)[["日期","周","实际","当前","中位数","去最低","基线_当前","基线_去最低"]]
for c in ["实际","当前","中位数","去最低","基线_当前","基线_去最低"]: show[c]=show[c].round(0)
print(show.to_string(index=False))
