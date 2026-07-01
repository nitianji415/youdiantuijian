import numpy as np
import pandas as pd

try:
    from prophet import Prophet
except Exception:  # pragma: no cover
    Prophet = None


def ensure_prophet_available():
    if Prophet is None:
        raise ImportError("未安装 prophet，请先安装依赖后再训练/预测")


def _parse_prophet_bool(value, default):
    text = str(value if value is not None else default).strip().lower()
    if text in {"auto", "default"}:
        return text
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def build_prophet_model(train_df, regressors, model_config=None):
    ensure_prophet_available()
    cfg = dict(model_config or {})
    yearly_default = len(train_df) >= 365
    yearly = _parse_prophet_bool(cfg.get("yearly_seasonality"), yearly_default)
    weekly = _parse_prophet_bool(cfg.get("weekly_seasonality"), True)
    seasonality_mode = str(cfg.get("seasonality_mode") or "additive").strip().lower()
    if seasonality_mode not in {"additive", "multiplicative"}:
        seasonality_mode = "additive"
    model = Prophet(
        yearly_seasonality=yearly,
        weekly_seasonality=weekly,
        daily_seasonality=False,
        seasonality_mode=seasonality_mode,
        changepoint_prior_scale=float(cfg.get("changepoint_prior_scale", 0.05) or 0.05),
        seasonality_prior_scale=float(cfg.get("seasonality_prior_scale", 10.0) or 10.0),
        holidays_prior_scale=float(cfg.get("holidays_prior_scale", 10.0) or 10.0),
    )
    for col in regressors:
        model.add_regressor(col)
    fit_df = train_df[["ds", "y", *regressors]].copy()
    model.fit(fit_df)
    return model


class MultiSeriesProphetBundle:
    def __init__(self, models, key_cols, regressor_cols):
        self.models = models or {}
        self.key_cols = list(key_cols or [])
        self.regressor_cols = list(regressor_cols or [])
        self.feature_names_ = [*self.key_cols, "ds", *self.regressor_cols]

    def predict(self, df):
        frame = df.copy().reset_index(drop=True)
        if frame.empty:
            return np.asarray([], dtype=float)
        if "ds" not in frame.columns:
            raise ValueError("Prophet 预测输入缺少 ds 列")
        preds = np.zeros(len(frame), dtype=float)
        grouped = frame.groupby(self.key_cols, dropna=False, sort=False) if self.key_cols else [((), frame)]
        for key, group in grouped:
            if not isinstance(key, tuple):
                key = (key,)
            key = tuple("" if pd.isna(v) else str(v).strip() for v in key)
            model = self.models.get(key)
            if model is None:
                continue
            future = group[["ds", *self.regressor_cols]].copy()
            forecast = model.predict(future)
            preds[group.index.to_numpy()] = np.clip(np.asarray(forecast["yhat"], dtype=float), a_min=0.0, a_max=None)
        return preds
