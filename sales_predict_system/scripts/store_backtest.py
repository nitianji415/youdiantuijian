"""
门店日 GMV 预测 —— 多模型 walk-forward 回测对比。
只用预测日之前的数据，逐日预测 T+1，评估最后 EVAL_DAYS 天。
运行: /opt/anaconda3/bin/python scripts/store_backtest.py
"""
import warnings, sys, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sqlalchemy import create_engine, text

URL = "mysql+pymysql://root:1234@localhost:3306/youdiantuijian?charset=utf8mb4"
EVAL_DAYS = 35
MIN_TRAIN = 60  # 至少这么多天才开始预测

# ---------------- 数据 ----------------
def load_data():
    eng = create_engine(URL)
    c = eng.connect()
    sql = """SELECT 日期, SUM(实际销售金额) gmv FROM 订单明细
             WHERE 商品名称 NOT LIKE '%%退%%' AND 商品名称 NOT LIKE '%%赠%%'
             GROUP BY 日期 ORDER BY 日期"""
    df = pd.read_sql(text(sql), c)
    df['日期'] = pd.to_datetime(df['日期'])
    df = df.set_index('日期').asfreq('D')
    # holiday
    hol = pd.read_sql(text("SELECT date_name,holiday_flag,if_holiday FROM holiday"), c)
    hol['日期'] = pd.to_datetime(hol['date_name'])
    hol = hol.set_index('日期')
    df['is_holiday'] = (hol['if_holiday'].reindex(df.index) == '1').astype(int)
    df['holiday_flag'] = hol['holiday_flag'].reindex(df.index).fillna('正常工作日').astype(str)
    # weather 小店区 太原
    w = pd.read_sql(text("""SELECT daytime, day_air_temperature, night_air_temperature, day_weather
                            FROM weather WHERE district_name='小店区'"""), c)
    w['日期'] = pd.to_datetime(w['daytime'])
    w = w.dropna(subset=['日期']).drop_duplicates('日期').set_index('日期')
    df['tmax'] = pd.to_numeric(w['day_air_temperature'].reindex(df.index), errors='coerce')
    df['tmin'] = pd.to_numeric(w['night_air_temperature'].reindex(df.index), errors='coerce')
    df['is_rain'] = w['day_weather'].reindex(df.index).fillna('').str.contains('雨').astype(int)
    df[['tmax','tmin']] = df[['tmax','tmin']].ffill().bfill()
    df['is_rain'] = df['is_rain'].fillna(0)
    df['wd'] = df.index.weekday
    df['is_weekend'] = (df['wd'] >= 5).astype(int)
    return df

# ---------------- 模型们 ----------------
# 每个模型: fn(train_df, target_row) -> pred (只用 train_df 历史 + target_row 的已知未来特征)
def m_lag7(tr, row):
    wd = row['wd']
    same = tr[tr['wd'] == wd]['gmv'].dropna()
    return same.iloc[-1] if len(same) else tr['gmv'].iloc[-1]

def m_sameweekday4(tr, row):
    wd = row['wd']
    same = tr[tr['wd'] == wd]['gmv'].dropna()
    return same.tail(4).mean() if len(same) else tr['gmv'].iloc[-1]

def m_dow_profile_scaled(tr, row):
    # 用全期 dow 比例 × 近14天水平
    prof = tr.groupby('wd')['gmv'].mean()
    overall = tr['gmv'].mean()
    ratio = prof.get(row['wd'], overall) / overall if overall else 1.0
    recent = tr['gmv'].dropna().tail(14).mean()
    return recent * ratio

def m_ets(tr, row):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y = tr['gmv'].dropna()
    if len(y) < 21:
        return m_sameweekday4(tr, row)
    try:
        mdl = ExponentialSmoothing(y, trend=None, seasonal='add', seasonal_periods=7,
                                   initialization_method='estimated').fit()
        return float(mdl.forecast(1).iloc[0])
    except Exception:
        return m_sameweekday4(tr, row)

def _ml_frame(df):
    """构造少量、低方差特征，避免泄漏（全部基于 shift 的历史）。"""
    f = df.copy()
    g = f['gmv']
    f['lag1'] = g.shift(1)
    f['lag7'] = g.shift(7)
    f['lag14'] = g.shift(14)
    f['roll7'] = g.shift(1).rolling(7, min_periods=1).mean()
    f['roll14'] = g.shift(1).rolling(14, min_periods=1).mean()
    # 同周几近4次均值
    f['sw4'] = g.groupby(f['wd']).transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    return f

LEAN_FEATS = ['wd','is_weekend','is_holiday','is_rain','tmax','lag1','lag7','lag14','roll7','roll14','sw4']

def m_ridge(tr_full, row, hist_idx, target_idx):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    f = _ml_frame(tr_full)
    train = f.loc[:hist_idx].dropna(subset=['gmv','lag7','sw4'])
    if len(train) < 30:
        return m_sameweekday4(tr_full.loc[:hist_idx], row)
    # one-hot weekday
    feats = ['is_weekend','is_holiday','is_rain','tmax','lag1','lag7','lag14','roll7','roll14','sw4']
    Xtr = pd.concat([train[feats], pd.get_dummies(train['wd'], prefix='wd')], axis=1).fillna(0.0)
    ytr = train['gmv'].values
    xrow = f.loc[[target_idx]]
    Xte = pd.concat([xrow[feats], pd.get_dummies(xrow['wd'], prefix='wd')], axis=1)
    Xte = Xte.reindex(columns=Xtr.columns, fill_value=0).fillna(0.0)
    sc = StandardScaler().fit(Xtr)
    mdl = Ridge(alpha=10.0).fit(sc.transform(Xtr), ytr)
    return float(mdl.predict(sc.transform(Xte))[0])

def _make_catboost(tr_full, hist_idx, target_idx, depth, iters, lr, feats):
    from catboost import CatBoostRegressor
    f = _ml_frame(tr_full)
    train = f.loc[:hist_idx].dropna(subset=['gmv'])
    train = train[train['lag7'].notna()]
    if len(train) < 30:
        return None
    Xtr = train[feats].copy(); ytr = train['gmv'].values
    cat = ['wd','is_weekend','is_holiday','is_rain'] if 'holiday_flag' not in feats else ['wd','is_weekend','is_holiday','is_rain','holiday_flag']
    cat = [c for c in cat if c in feats]
    for c in cat: Xtr[c] = Xtr[c].astype(str)
    m = CatBoostRegressor(iterations=iters, depth=depth, learning_rate=lr, l2_leaf_reg=6.0,
                          loss_function='RMSE', random_seed=42, verbose=False, allow_writing_files=False)
    m.fit(Xtr, ytr, cat_features=cat)
    xr = f.loc[[target_idx], feats].copy()
    for c in cat: xr[c] = xr[c].astype(str)
    return float(m.predict(xr)[0])

def m_cat_lean(tr_full, row, hist_idx, target_idx):
    r = _make_catboost(tr_full, hist_idx, target_idx, depth=4, iters=300, lr=0.05, feats=LEAN_FEATS)
    return r if r is not None else m_sameweekday4(tr_full.loc[:hist_idx], row)

def m_cat_rich(tr_full, row, hist_idx, target_idx):
    # 模拟当前线上：深、多迭代、特征更多 -> 展示过拟合
    rich = LEAN_FEATS + ['tmin','holiday_flag']
    r = _make_catboost(tr_full, hist_idx, target_idx, depth=8, iters=1200, lr=0.05, feats=rich)
    return r if r is not None else m_sameweekday4(tr_full.loc[:hist_idx], row)

def m_lgbm(tr_full, row, hist_idx, target_idx):
    import lightgbm as lgb
    f = _ml_frame(tr_full)
    train = f.loc[:hist_idx].dropna(subset=['gmv'])
    train = train[train['lag7'].notna()]
    if len(train) < 30:
        return m_sameweekday4(tr_full.loc[:hist_idx], row)
    Xtr = train[LEAN_FEATS]; ytr = train['gmv'].values
    m = lgb.LGBMRegressor(n_estimators=300, num_leaves=15, learning_rate=0.05,
                          min_child_samples=10, reg_lambda=5.0, random_state=42, verbose=-1)
    m.fit(Xtr, ytr)
    return float(m.predict(f.loc[[target_idx], LEAN_FEATS])[0])

def m_prophet(tr_full, row, hist_idx, target_idx):
    from prophet import Prophet
    y = tr_full.loc[:hist_idx, 'gmv'].dropna()
    if len(y) < 30:
        return m_sameweekday4(tr_full.loc[:hist_idx], row)
    d = pd.DataFrame({'ds': y.index, 'y': y.values})
    reg = tr_full.loc[:hist_idx, ['is_weekend','is_holiday']].copy()
    d['is_weekend'] = reg['is_weekend'].values; d['is_holiday'] = reg['is_holiday'].values
    m = Prophet(weekly_seasonality=True, yearly_seasonality=False, daily_seasonality=False,
                changepoint_prior_scale=0.05, seasonality_mode='additive')
    m.add_regressor('is_weekend'); m.add_regressor('is_holiday')
    m.fit(d)
    fut = pd.DataFrame({'ds':[target_idx], 'is_weekend':[row['is_weekend']], 'is_holiday':[row['is_holiday']]})
    return float(max(0.0, m.predict(fut)['yhat'].iloc[0]))

# ---------------- 回测 ----------------
def backtest(df):
    idx = df.index
    start = len(idx) - EVAL_DAYS
    simple = {'lag7': m_lag7, 'sameWD4': m_sameweekday4, 'dowProfile': m_dow_profile_scaled, 'ETS_add7': m_ets}
    ml = {'ridge': m_ridge, 'catLean': m_cat_lean, 'catRich(线上类)': m_cat_rich, 'lgbm': m_lgbm, 'prophet': m_prophet}
    results = {k: [] for k in list(simple)+list(ml)}
    actuals = []; dates = []
    t0 = time.time()
    for i in range(start, len(idx)):
        target_idx = idx[i]; hist_idx = idx[i-1]
        tr = df.iloc[:i]  # 严格只用过去
        row = df.iloc[i]
        actuals.append(row['gmv']); dates.append(target_idx)
        for k, fn in simple.items():
            results[k].append(fn(tr, row))
        for k, fn in ml.items():
            try:
                results[k].append(fn(df.iloc[:i+1] if False else df, row, hist_idx, target_idx))
            except Exception as e:
                results[k].append(np.nan)
    print(f"backtest done in {time.time()-t0:.1f}s, {len(actuals)} eval days\n")
    return pd.DataFrame(results, index=dates), pd.Series(actuals, index=dates)

def metrics(y, p):
    y = np.asarray(y,float); p = np.asarray(p,float)
    m = ~np.isnan(p)
    y,p = y[m],p[m]
    ae = np.abs(y-p)
    return dict(MAE=ae.mean(), RMSE=np.sqrt(((y-p)**2).mean()),
               WMAPE=ae.sum()/np.abs(y).sum(), MAPE=np.mean(ae/np.abs(y)),
               bias=(p-y).mean(), n=len(y))

if __name__ == '__main__':
    df = load_data()
    print(f"series: {df.index.min().date()}..{df.index.max().date()}  {len(df)} days, eval last {EVAL_DAYS}\n")
    preds, act = backtest(df)
    rows = []
    for col in preds.columns:
        mt = metrics(act, preds[col]); mt['model'] = col; rows.append(mt)
    rep = pd.DataFrame(rows).set_index('model').sort_values('WMAPE')
    rep_show = rep.copy()
    for c in ['MAE','RMSE','bias']: rep_show[c] = rep_show[c].round(0)
    for c in ['WMAPE','MAPE']: rep_show[c] = (rep_show[c]*100).round(1)
    print("==== 回测结果 (按 WMAPE 升序, WMAPE/MAPE 为%) ====")
    print(rep_show[['MAE','RMSE','WMAPE','MAPE','bias','n']].to_string())
    # 分段：周末 vs 工作日
    we = act.index.weekday >= 5
    print("\n==== 周末子集 WMAPE% ====")
    for col in preds.columns:
        print(f"  {col:16s} {metrics(act[we],preds[col][we])['WMAPE']*100:5.1f}")
    print("==== 工作日子集 WMAPE% ====")
    for col in preds.columns:
        print(f"  {col:16s} {metrics(act[~we],preds[col][~we])['WMAPE']*100:5.1f}")
    preds.assign(actual=act).to_csv('scripts/store_backtest_preds.csv')
    print("\n预测明细已存 scripts/store_backtest_preds.csv")
