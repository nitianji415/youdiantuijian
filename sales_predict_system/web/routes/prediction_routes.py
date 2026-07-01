import json
from io import BytesIO
import re
from datetime import date, timedelta, datetime

import pandas as pd
from flask import Blueprint, redirect, render_template, request, send_file, url_for

import pipeline
from ml.store import _inverse_target
from ml.sku import apply_sku_weekday_baseline_blend, attach_sku_gmv_estimates, supplement_sku_feature_history
from ml.common import _normalize_store_no, load_sales_data_from_sqlite
from services.asset_service import load_sku_assets, load_store_assets
from services.auth_service import is_current_user_admin
from services.category_service import get_predict_enabled_categories
from services.holiday_adjustment_service import apply_adjustment, get_holiday_adjustment
from services.product_service import update_product_master
from services.prediction_service import (
    _auto_adjust_category_skus,
    apply_order_plan_category_adjustments,
    audit_category_forecast_with_llm,
    adjust_order_plan_category,
    adjust_order_plan_sku,
    build_prediction_workspace,
    build_order_recommendation,
    confirm_order_plan,
    create_or_replace_order_plan_from_workspace,
    compute_pending_anomalies,
    get_llm_advice,
    get_latest_order_plan,
    get_order_plan,
    get_prediction_workspace,
    remove_product_from_order_plan,
    save_order_plan_category_audit_map,
    save_prediction_snapshot,
)
from services.store_service import get_store_master_df

prediction_bp = Blueprint("prediction", __name__)


def _predict_enabled_store_ids():
    store_df = get_store_master_df(predict_only=True)
    if store_df.empty:
        return set()
    return set(store_df["store_code"].astype(str).apply(_normalize_store_no).tolist())


def _estimate_today_sales(df, store_id):
    target_store_id = _normalize_store_no(store_id)
    sdf = df[df["门店编号"].astype(str).apply(_normalize_store_no) == target_store_id].copy()
    if sdf.empty:
        raise ValueError("该门店暂无历史数据，无法估算前一日销售额")
    sdf["日期"] = pd.to_datetime(sdf["日期"], errors="coerce")
    sales_col = "当日销售额" if "当日销售额" in sdf.columns else "补足后销售额"
    sdf[sales_col] = pd.to_numeric(sdf.get(sales_col), errors="coerce")
    sdf = sdf.dropna(subset=["日期", sales_col]).sort_values("日期").reset_index(drop=True)
    if sdf.empty:
        raise ValueError("该门店历史销售额为空，无法估算前一日销售额")

    last_date = sdf["日期"].iloc[-1]
    target_prev_date = last_date + timedelta(days=1)
    target_weekday = int(target_prev_date.weekday()) + 1

    recent_mean_7 = float(sdf[sales_col].tail(7).mean())
    same_weekday = sdf[sdf["日期"].dt.weekday + 1 == target_weekday][sales_col].tail(1)
    if same_weekday.empty:
        same_weekday_value = recent_mean_7
    else:
        same_weekday_value = float(same_weekday.iloc[-1])

    estimated_value = 0.6 * same_weekday_value + 0.4 * recent_mean_7
    return {
        "value": float(round(estimated_value, 2)),
        "same_weekday_value": float(round(same_weekday_value, 2)),
        "recent_mean_7": float(round(recent_mean_7, 2)),
        "formula_text": f"0.6 x 上周同周几 {same_weekday_value:.2f} + 0.4 x 近7天均值 {recent_mean_7:.2f}",
    }


def _estimate_today_sales_via_model(model, meta, df, weather_df, holiday_df, store_id, target_date):
    """用门店 CatBoost 模型递推估算 target_date 的"昨日销售额"(= target_date-1 当日销售额)。
    从门店最近真实日逐日预测(每天的预测含节假日调整、并作为下一天的昨日 lag)，直到 target_date-1。
    比旧的 `0.6×上周同周几 + 0.4×近7天均值` 更准：用上了天气/节假日/同周几趋势等全部模型特征。"""
    target_prev = pd.Timestamp(target_date).normalize() - pd.Timedelta(days=1)
    tsid = _normalize_store_no(store_id)
    sdf = df[df["门店编号"].apply(_normalize_store_no) == tsid].copy()
    sdf["日期"] = pd.to_datetime(sdf["日期"], errors="coerce").dt.tz_localize(None)
    sdf = sdf.dropna(subset=["日期"]).sort_values("日期")
    if sdf.empty:
        raise ValueError("该门店暂无历史数据")
    col = "补足后销售额" if "补足后销售额" in sdf.columns else "当日销售额"
    sdf[col] = pd.to_numeric(sdf[col], errors="coerce")
    sdf = sdf.dropna(subset=[col])
    if sdf.empty:
        raise ValueError("该门店历史销售额为空")
    exist = sdf[sdf["日期"] == target_prev]
    if not exist.empty:
        return {"value": float(round(exist[col].iloc[-1], 2)), "source": "actual", "estimated": False,
                "formula_text": f"{target_prev.strftime('%Y-%m-%d')} 已有真实销售额，直接使用"}
    last_date = sdf["日期"].max()
    prev_sales = float(sdf[col].iloc[-1])
    transform = (meta or {}).get("target_transform")
    work = df.copy()
    cur, steps = last_date, 0
    while cur < target_prev and steps < 21:
        gap = cur + pd.Timedelta(days=1)
        feats, _ = pipeline.build_tomorrow_features(
            work, weather_df, holiday_df, model, store_id=store_id,
            today_sales=prev_sales, tomorrow_holiday=None, target_date=gap, meta=meta or {},
        )
        raw = float(_inverse_target(model.predict(feats), transform, frame=feats)[0])
        val = max(0.0, float(apply_adjustment(raw, get_holiday_adjustment(gap))))
        base_row = work[work["门店编号"].apply(_normalize_store_no) == tsid].iloc[-1].copy()
        base_row["日期"] = gap
        for c in ("补足后销售额", "当日销售额"):
            if c in work.columns:
                base_row[c] = val
        work = pd.concat([work, pd.DataFrame([base_row])], ignore_index=True)
        prev_sales, cur, steps = val, gap, steps + 1
    return {"value": float(round(prev_sales, 2)), "source": "model", "estimated": True,
            "model_steps": steps, "from_date": last_date.strftime("%Y-%m-%d"),
            "formula_text": f"门店模型自最近真实日 {last_date.strftime('%Y-%m-%d')} 递推 {steps} 天估算至 {target_prev.strftime('%Y-%m-%d')}"}


def _apply_holiday_adjustment_to_sku_rows(frame, adjustment):
    if frame is None or frame.empty or not adjustment:
        return frame
    factor = float(adjustment.get("factor") or 1.0)
    if abs(factor - 1.0) < 1e-6:
        return frame
    adjusted = frame.copy()
    if "预测销售量" in adjusted.columns:
        adjusted["预测销售量"] = pd.to_numeric(adjusted["预测销售量"], errors="coerce").fillna(0.0)
        adjusted["预测销售量"] = adjusted["预测销售量"].apply(lambda v: apply_adjustment(v, adjustment))
    if "预测GMV" in adjusted.columns:
        adjusted["预测GMV"] = pd.to_numeric(adjusted["预测GMV"], errors="coerce").fillna(0.0)
        adjusted["预测GMV"] = adjusted["预测GMV"].apply(lambda v: apply_adjustment(v, adjustment))
    if "原始预测GMV" in adjusted.columns:
        adjusted["原始预测GMV"] = pd.to_numeric(adjusted["原始预测GMV"], errors="coerce").fillna(0.0)
        adjusted["原始预测GMV"] = adjusted["原始预测GMV"].apply(lambda v: apply_adjustment(v, adjustment))
    return adjusted

@prediction_bp.post("/predict", endpoint="predict")
def predict():
    model, meta, cache = load_store_assets()
    if not model or not cache:
        return redirect(url_for("index"))

    store_id = request.form.get("store_id", "").strip()
    today_sales_raw = request.form.get("today_sales", "").strip()
    tomorrow_holiday = request.form.get("tomorrow_holiday", "").strip()
    predict_date_raw = request.form.get("predict_date", "").strip()
    if not store_id:
        return redirect(url_for("index"))

    if store_id not in _predict_enabled_store_ids():
        return redirect(url_for("index"))

    estimated_today_sales = False
    estimated_today_sales_detail = None

    if predict_date_raw and re.match(r"^\d{4}-\d{2}-\d{2}$", predict_date_raw):
        target_date = datetime.strptime(predict_date_raw, "%Y-%m-%d").date()
    else:
        target_date = date.today() + timedelta(days=1)

    df = cache["df"]
    weather_df = cache["weather_df"]
    holiday_df = cache["holiday_df"]
    try:
        live_sales_df = load_sales_data_from_sqlite(use_cache=True)
    except Exception:
        live_sales_df = None
    if today_sales_raw:
        try:
            today_sales = float(today_sales_raw)
        except ValueError:
            return redirect(url_for("index"))
    else:
        # 优先用门店 CatBoost 模型递推估算"昨日销售额"；失败再回退旧的同周几/均值启发式
        try:
            estimate = _estimate_today_sales_via_model(model, meta, df, weather_df, holiday_df, store_id, target_date)
        except Exception:
            estimate_source = live_sales_df if live_sales_df is not None and not live_sales_df.empty else df
            estimate = _estimate_today_sales(estimate_source, store_id)
        today_sales = float(estimate["value"])
        estimated_today_sales = True
        estimated_today_sales_detail = estimate

    tomorrow_features, tomorrow_date = pipeline.build_tomorrow_features(
        df,
        weather_df,
        holiday_df,
        model,
        store_id=store_id,
        today_sales=today_sales,
        tomorrow_holiday=tomorrow_holiday or None,
        target_date=target_date,
        meta=meta or {},
    )
    target_transform = (meta or {}).get("target_transform")
    tomorrow_pred_raw = float(_inverse_target(model.predict(tomorrow_features), target_transform, frame=tomorrow_features)[0])
    holiday_adjustment = get_holiday_adjustment(tomorrow_date)
    tomorrow_pred = float(apply_adjustment(tomorrow_pred_raw, holiday_adjustment))
    try:
        pipeline.write_gmv_prediction_debug_log(
            store_id=store_id,
            target_date=tomorrow_date,
            today_sales=today_sales,
            tomorrow_holiday=tomorrow_holiday or None,
            model=model,
            meta=meta or {},
            df=df,
            weather_df=weather_df,
            holiday_df=holiday_df,
            features=tomorrow_features,
            predicted_value=tomorrow_pred,
            request_context={
                "route": "/predict",
                "today_sales_raw": today_sales_raw,
                "today_sales_effective": today_sales,
                "today_sales_estimated": estimated_today_sales,
                "predict_date_raw": predict_date_raw,
                "target_date_resolved": tomorrow_date.isoformat(),
                "holiday_adjustment": holiday_adjustment,
                "tomorrow_pred_raw": tomorrow_pred_raw,
            },
        )
    except Exception:
        pass
    try:
        save_prediction_snapshot(
            store_id=store_id,
            predicted_for_date=tomorrow_date.isoformat(),
            base_pred=tomorrow_pred,
            model_trained_at=(meta or {}).get("trained_at"),
        )
    except Exception:
        pass
    plot_payload = pipeline.make_prediction_payload(
        df,
        weather_df,
        model,
        store_id=store_id,
        today_sales=today_sales,
        tomorrow_pred=tomorrow_pred,
        test_days=int((meta or {}).get("test_days", 14) or 14),
        total_days=90,
        target_date=target_date,
        live_sales_df=live_sales_df,
        holiday_df=cache.get("holiday_df"),
        target_transform=target_transform,
        meta=meta or {},
    )
    plot_payload["holiday_adjustment"] = holiday_adjustment
    plot_payload["tomorrow_pred_raw"] = tomorrow_pred_raw
    # 预测日真实值（历史回测场景：预测日已有真实销售额时传给前端对比）
    try:
        tomorrow_actual = None
        actual_source = live_sales_df if live_sales_df is not None and not live_sales_df.empty else None
        if actual_source is not None:
            _af = actual_source.copy()
            _af["日期"] = pd.to_datetime(_af["日期"]).dt.tz_localize(None).dt.normalize()
            _af["门店编号"] = _af["门店编号"].astype(str).apply(_normalize_store_no)
            _hit = _af[
                (_af["门店编号"] == _normalize_store_no(store_id)) &
                (_af["日期"] == pd.Timestamp(tomorrow_date).normalize())
            ]
            if not _hit.empty:
                _val = pd.to_numeric(_hit["当日销售额"], errors="coerce").dropna()
                if not _val.empty:
                    tomorrow_actual = float(_val.iloc[0])
        plot_payload["tomorrow_actual"] = tomorrow_actual
    except Exception:
        plot_payload["tomorrow_actual"] = None
    try:
        from services.holiday_adjustment_service import load_holiday_factor_calendar
        hf_cal = load_holiday_factor_calendar()
        if not hf_cal.empty:
            plot_payload["holiday_factor_dates"] = [
                {"date": str(row["日期"])[:10], "label": str(row["context_label"] or ""), "context_type": str(row["context_type"] or "")}
                for _, row in hf_cal.iterrows()
            ]
        else:
            plot_payload["holiday_factor_dates"] = []
    except Exception:
        plot_payload["holiday_factor_dates"] = []
    savings_amount = None
    savings_pct = None
    human_error = None
    model_error = None
    savings_days = 0
    dates_recent = plot_payload.get("dates_recent") or []
    actual_sales = plot_payload.get("actual_sales") or plot_payload.get("y_recent")
    pred_sales = plot_payload.get("y_pred_recent")
    order_map = {}
    if dates_recent:
        try:
            order_df_full = pipeline.fetch_order_amount_range(
                store_id=store_id,
                start_date=dates_recent[0],
                end_date=dates_recent[-1],
            )
        except Exception:
            order_df_full = pd.DataFrame()
        if not order_df_full.empty:
            order_df_full["日期"] = pd.to_datetime(order_df_full["日期"].astype(str), format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d")
            order_df_full["门店编号"] = order_df_full["门店编号"].astype(str).str.zfill(3)
            order_map = dict(zip(order_df_full["日期"], order_df_full["订货金额"]))
            plot_payload["order_amounts"] = [float(order_map.get(d)) if order_map.get(d) is not None else None for d in dates_recent]
    if dates_recent and actual_sales and pred_sales:
        if len(dates_recent) >= 33:
            window_actual = actual_sales[-33:-3]
            window_pred = pred_sales[-33:-3]
            window_dates = dates_recent[-33:-3]
        elif len(dates_recent) > 3:
            window_actual = actual_sales[:-3]
            window_pred = pred_sales[:-3]
            window_dates = dates_recent[:-3]
        else:
            window_actual, window_pred, window_dates = [], [], []
        if window_dates and order_map:
            human_error_sum = 0.0
            model_error_sum = 0.0
            for d, a, p in zip(window_dates, window_actual, window_pred):
                if a is None or p is None:
                    continue
                order_amt = order_map.get(d)
                if order_amt is None:
                    continue
                try:
                    a_val = float(a)
                    p_val = float(p)
                    o_val = float(order_amt)
                except Exception:
                    continue
                human_error_sum += abs(o_val - a_val)
                model_error_sum += abs(p_val - a_val)
                savings_days += 1
            if savings_days > 0:
                human_error = human_error_sum
                model_error = model_error_sum
                savings_amount = human_error_sum - model_error_sum
                if human_error_sum > 0:
                    savings_pct = savings_amount / human_error_sum

    pending_anomalies = compute_pending_anomalies(store_id, plot_payload)
    llm_advice, llm_advice_error = get_llm_advice(plot_payload, holiday_df)
    store_map = pipeline.get_store_map(df)
    store_name = store_map.loc[store_map["门店编号"] == str(store_id), "门店"].values
    store_name = store_name[0] if len(store_name) else store_id
    return render_template(
        "predict.html",
        store_id=store_id,
        store_name=store_name,
        today_sales=today_sales,
        tomorrow_date=tomorrow_date,
        tomorrow_holiday=tomorrow_holiday or "普通日",
        tomorrow_pred=tomorrow_pred,
        today_sales_is_estimated=estimated_today_sales,
        today_sales_estimate_detail=estimated_today_sales_detail,
        plot_payload=json.dumps(plot_payload, ensure_ascii=False),
        pending_anomalies=pending_anomalies,
        llm_advice=llm_advice,
        llm_advice_error=llm_advice_error,
        savings_amount=savings_amount,
        savings_pct=savings_pct,
        savings_days=savings_days,
        human_error=human_error,
        model_error=model_error,
        meta=meta or {},
    )


@prediction_bp.post("/category_predict", endpoint="category_predict")
def category_predict():
    model, _, cache = load_store_assets()
    if not model or not cache:
        return redirect(url_for("index"))

    store_id = request.form.get("store_id", "").strip()
    plan_id_raw = (request.form.get("plan_id", "") or request.args.get("plan_id", "") or "").strip()
    workspace_id_raw = (request.form.get("workspace_id", "") or request.args.get("workspace_id", "") or "").strip()
    confirmed_total_raw = request.form.get("confirmed_total", "").strip()
    today_sales_raw = request.form.get("today_sales", "").strip()
    tomorrow_date = request.form.get("tomorrow_date", "").strip()
    tomorrow_holiday = request.form.get("tomorrow_holiday", "").strip()
    if not store_id and not workspace_id_raw:
        return redirect(url_for("index"))

    workspace = None
    plan = None
    category_forecast = None
    category_forecast_error = None
    category_audit_map = {}

    if plan_id_raw:
        plan = get_order_plan(plan_id_raw)
        if plan is None:
            category_forecast_error = "未找到订货单草稿，请重新确认 GMV"
            confirmed_total = 0.0
            today_sales = None
        else:
            store_id = plan["store_id"]
            confirmed_total = float(plan["adjusted_store_gmv"] or 0.0)
            today_sales = plan["today_sales"]
            tomorrow_date = plan["target_date"] or tomorrow_date
            tomorrow_holiday = plan["tomorrow_holiday"] or tomorrow_holiday
            category_forecast = plan["category_payload"]
    else:
        try:
            confirmed_total = float(confirmed_total_raw)
        except ValueError:
            return redirect(url_for("index"))
        if store_id not in _predict_enabled_store_ids():
            return redirect(url_for("index"))
        try:
            today_sales = float(today_sales_raw) if today_sales_raw else None
        except ValueError:
            today_sales = None
        if tomorrow_date and re.match(r"^\d{4}-\d{2}-\d{2}$", tomorrow_date):
            category_target_date = datetime.strptime(tomorrow_date, "%Y-%m-%d").date().isoformat()
        else:
            category_target_date = (date.today() + timedelta(days=1)).isoformat()
        try:
            plan = get_latest_order_plan(store_id, category_target_date, status="draft")
            should_rebuild_plan = (
                plan is None
                or abs(float(plan.get("adjusted_store_gmv") or 0.0) - float(confirmed_total)) > 1e-6
                or float(plan.get("store_same_weekday_last_gmv") or 0.0) <= 0.0
            )
            if should_rebuild_plan:
                workspace = build_prediction_workspace(
                    store_id=store_id,
                    confirmed_total=confirmed_total,
                    target_date=category_target_date,
                    today_sales=today_sales,
                    tomorrow_holiday=tomorrow_holiday or "普通日",
                )
                plan = create_or_replace_order_plan_from_workspace(workspace, status="draft")
            category_forecast = plan["category_payload"]
            confirmed_total = float(plan["adjusted_store_gmv"] or confirmed_total)
            tomorrow_date = plan["target_date"] or category_target_date
        except Exception as exc:
            category_forecast_error = str(exc)
    if category_forecast and not category_forecast_error:
        category_audit_map = dict((plan or {}).get("category_audit_map") or {})
        if not category_audit_map and plan:
            try:
                category_audit_map, _ = audit_category_forecast_with_llm(category_forecast)
                if category_audit_map:
                    plan = save_order_plan_category_audit_map(plan["id"], category_audit_map)
            except Exception:
                category_audit_map = {}

    store_map_source = cache["df"]
    store_map = pipeline.get_store_map(store_map_source)
    store_name = store_map.loc[store_map["门店编号"] == str(store_id), "门店"].values
    store_name = store_name[0] if len(store_name) else store_id
    return render_template(
        "category_predict.html",
        embed=request.form.get("embed") == "1" or request.args.get("embed") == "1",
        store_id=store_id,
        store_name=store_name,
        today_sales=today_sales,
        confirmed_total=confirmed_total,
        tomorrow_date=tomorrow_date or ((category_forecast or {}).get("target_date") if category_forecast else ""),
        tomorrow_holiday=tomorrow_holiday or "普通日",
        category_forecast=category_forecast,
        category_audit_map=category_audit_map,
        category_forecast_error=category_forecast_error,
        plan_id=str((plan or {}).get("id") or plan_id_raw or ""),
    )


@prediction_bp.get("/sku_predict", endpoint="sku_predict_page")
def sku_predict_page():
    store_df = get_store_master_df(predict_only=True)
    return render_template(
        "sku_predict.html",
        embed=request.args.get("embed") == "1",
        plan_id=request.args.get("plan_id", "").strip(),
        drill_store_id=request.args.get("store_id", "").strip(),
        drill_category=request.args.get("category", "").strip(),
        drill_date=request.args.get("date", "").strip(),
        drill_gmv=request.args.get("gmv", "").strip(),
        store_options=store_df.to_dict(orient="records") if not store_df.empty else [],
        category_options=sorted(get_predict_enabled_categories()),
    )


@prediction_bp.post("/sku_predict/run", endpoint="sku_predict_run")
def sku_predict_run():
    import re

    plan_id = (request.form.get("plan_id", "") or "").strip()
    date_str = request.form.get("predict_date", "").strip()
    store_id = request.form.get("store_id", "").strip()
    drill_category = request.form.get("category", "").strip()
    target_gmv_raw = request.form.get("target_gmv", "").strip()
    horizon_raw = (request.form.get("forecast_horizon", "") or "").strip()
    if not date_str or not re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
        return {"ok": False, "error": "请选择有效日期"}, 400
    try:
        forecast_horizon = max(1, min(int(horizon_raw or 5), 5))
    except Exception:
        forecast_horizon = 5
    if plan_id:
        plan = get_order_plan(plan_id)
        if plan is None:
            return {"ok": False, "error": "未找到订货单草稿，请重新确认 GMV"}, 404
        result = pd.DataFrame(plan.get("sku_rows") or [])
        future_result = pd.DataFrame(plan.get("sku_future_rows") or [])
        trend_map = plan.get("sku_trend_map") or {}
        target_gmv = 0.0
        try:
            target_gmv = float(target_gmv_raw) if target_gmv_raw else 0.0
        except Exception:
            target_gmv = 0.0
        if drill_category and target_gmv <= 0:
            try:
                target_gmv = float(
                    next(
                        (
                            item.get("adjusted_gmv")
                            for item in (plan.get("category_payload") or {}).get("rows", [])
                            if str(item.get("category") or "").strip() == str(drill_category).strip()
                        ),
                        0.0,
                    )
                )
            except Exception:
                target_gmv = 0.0
        if drill_category:
            result = result[result["商品类别"].astype(str) == drill_category].copy()
            future_result = future_result[future_result["商品类别"].astype(str) == drill_category].copy()
            trend_map = {k: v for k, v in trend_map.items() if str(v.get("category") or "") == drill_category}
        return {
            "ok": True,
            "date": date_str,
            "forecast_horizon": forecast_horizon,
            "target_gmv": target_gmv if target_gmv > 0 else None,
            "rows": result.fillna(0).to_dict(orient="records"),
            "future_rows": future_result.fillna(0).to_dict(orient="records"),
            "trend_map": trend_map,
        }
    models, metas, cache = load_sku_assets()
    if not models or not cache:
        return {"ok": False, "error": "SKU 模型尚未训练，请先在训练页面完成训练"}, 400
    if not store_id:
        return {"ok": False, "error": "请选择门店"}, 400
    if target_gmv_raw and not drill_category:
        return {"ok": False, "error": "填写品类销售额时，请同时选择品类"}, 400
    try:
        holiday_adjustment = get_holiday_adjustment(date_str)
        available_horizon = max(int(str(k).replace("t", "")) for k in metas.keys() if str(k).startswith("t"))
        effective_horizon = min(forecast_horizon, available_horizon)
        feat_df = supplement_sku_feature_history(
            cache["df"],
            cache["weather_df"],
            cache["holiday_df"],
            target_date=date_str,
        )
        future_result = pipeline.predict_sku_multi_day_v3(
            models,
            metas,
            feat_df,
            cache["weather_df"],
            cache["holiday_df"],
            date_str,
            effective_horizon,
        )
        future_result = future_result[
            future_result["门店编码"].astype(str).apply(_normalize_store_no) == _normalize_store_no(store_id)
        ].copy()
        # 同周几基线融合：修正 SKU 模型对周末/同周几峰值的系统性欠预测（与门店/品类同理）
        future_result = apply_sku_weekday_baseline_blend(
            future_result,
            feat_df[feat_df["门店编码"].astype(str).apply(_normalize_store_no) == _normalize_store_no(store_id)],
        )
        result = future_result[future_result["预测日期"].astype(str) == date_str].copy()
        result = attach_sku_gmv_estimates(result, date_str)
        future_result = attach_sku_gmv_estimates(future_result, date_str)
        result = _apply_holiday_adjustment_to_sku_rows(result, holiday_adjustment)
        future_result = _apply_holiday_adjustment_to_sku_rows(future_result, holiday_adjustment)
        if drill_category:
            result = result[result["商品类别"].astype(str).str.strip() == str(drill_category).strip()].copy()
            future_result = future_result[future_result["商品类别"].astype(str).str.strip() == str(drill_category).strip()].copy()
            if target_gmv_raw:
                try:
                    target_gmv = float(target_gmv_raw)
                except Exception:
                    target_gmv = 0.0
                if target_gmv > 0:
                    hist_df = feat_df[
                        (feat_df["门店编码"].astype(str).apply(_normalize_store_no) == _normalize_store_no(store_id))
                        & (feat_df["商品类别"].astype(str).str.strip() == str(drill_category).strip())
                    ].copy()
                    result, future_result, _ = _auto_adjust_category_skus(
                        target_rows=result,
                        category_future=future_result,
                        category_target_gmv=target_gmv,
                        hist_df=hist_df,
                        target_date=date_str,
                    )
        feature_cols_t1 = metas["t1"]["feature_cols"]
        cat_cols = metas["t1"]["cat_cols"]
        trend_map = pipeline.build_sku_trend_map_v2(
            models["t1"],
            feat_df[feat_df["门店编码"].astype(str).apply(_normalize_store_no) == _normalize_store_no(store_id)].copy(),
            result,
            feature_cols_t1,
            cat_cols,
            date_str,
        )
        for item in (trend_map or {}).values():
            item["holiday_adjustment"] = holiday_adjustment
        if drill_category:
            trend_map = {k: v for k, v in trend_map.items() if str(v.get("category") or "").strip() == str(drill_category).strip()}
        return {
            "ok": True,
            "date": date_str,
            "forecast_horizon": effective_horizon,
            "target_gmv": target_gmv if (drill_category and target_gmv_raw) else None,
            "rows": result.fillna(0).to_dict(orient="records"),
            "future_rows": future_result.fillna(0).to_dict(orient="records"),
            "trend_map": trend_map,
            "holiday_adjustment": holiday_adjustment,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}, 500


@prediction_bp.post("/order_plan/category_adjust", endpoint="order_plan_category_adjust")
def order_plan_category_adjust():
    plan_id = (request.form.get("plan_id", "") or "").strip()
    category_name = (request.form.get("category_name", "") or "").strip()
    scale_pct = float(request.form.get("scale_pct", "0") or 0)
    plan = adjust_order_plan_category(plan_id, category_name, scale_pct)
    return {
        "ok": True,
        "plan_id": plan["id"],
        "header": {
            "adjusted_store_gmv": plan["adjusted_store_gmv"],
        },
        "category_rows": plan["category_payload"]["rows"],
        "category_audit_map": None,
        "sku_rows": plan["sku_rows"],
        "future_rows": plan.get("sku_future_rows") or [],
        "trend_map": plan.get("sku_trend_map") or {},
    }


@prediction_bp.post("/order_plan/category_adjust_batch", endpoint="order_plan_category_adjust_batch")
def order_plan_category_adjust_batch():
    plan_id = (request.form.get("plan_id", "") or "").strip()
    adjustments_raw = (request.form.get("adjustments_json", "") or "").strip()
    if not adjustments_raw:
        return {"ok": False, "error": "缺少调整内容"}, 400
    try:
        adjustments = json.loads(adjustments_raw)
    except Exception:
        return {"ok": False, "error": "调整内容格式错误"}, 400
    plan = apply_order_plan_category_adjustments(plan_id, adjustments)
    return {
        "ok": True,
        "plan_id": plan["id"],
        "header": {
            "adjusted_store_gmv": plan["adjusted_store_gmv"],
        },
        "category_rows": plan["category_payload"]["rows"],
        "category_audit_map": None,
        "sku_rows": plan["sku_rows"],
        "future_rows": plan.get("sku_future_rows") or [],
        "trend_map": plan.get("sku_trend_map") or {},
    }


@prediction_bp.post("/order_plan/sku_adjust", endpoint="order_plan_sku_adjust")
def order_plan_sku_adjust():
    plan_id = (request.form.get("plan_id", "") or "").strip()
    sku_key = (request.form.get("sku_key", "") or "").strip()
    scale_pct = float(request.form.get("scale_pct", "0") or 0)
    plan = adjust_order_plan_sku(plan_id, sku_key, scale_pct)
    return {
        "ok": True,
        "plan_id": plan["id"],
        "header": {
            "adjusted_store_gmv": plan["adjusted_store_gmv"],
        },
        "category_rows": plan["category_payload"]["rows"],
        "sku_rows": plan["sku_rows"],
    }


@prediction_bp.post("/sku_predict/disable_product", endpoint="sku_predict_disable_product")
def sku_predict_disable_product():
    if not is_current_user_admin():
        return {"ok": False, "error": "无权限操作"}, 403
    product_code = (request.form.get("product_code", "") or "").strip()
    plan_id = (request.form.get("plan_id", "") or "").strip()
    if not product_code:
        return {"ok": False, "error": "缺少商品代码"}, 400
    try:
        update_product_master(
            product_code=product_code,
            is_train_enabled=False,
            is_predict_enabled=False,
            is_eval_enabled=False,
        )
        plan = remove_product_from_order_plan(plan_id, product_code) if plan_id else None
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}, 400
    except Exception as exc:
        return {"ok": False, "error": f"停用商品失败：{exc}"}, 500
    payload = {"ok": True, "product_code": product_code}
    if plan:
        payload.update(
            {
                "plan_id": plan["id"],
                "header": {"adjusted_store_gmv": plan["adjusted_store_gmv"]},
                "category_rows": plan["category_payload"]["rows"],
                "sku_rows": plan["sku_rows"],
                "future_rows": plan.get("sku_future_rows") or [],
                "trend_map": plan.get("sku_trend_map") or {},
            }
        )
    return payload


@prediction_bp.get("/order_plan/recommendation", endpoint="order_plan_recommendation_page")
def order_plan_recommendation_page():
    plan_id = (request.args.get("plan_id", "") or "").strip()
    if not plan_id:
        return render_template(
            "order_recommendation.html",
            embed=request.args.get("embed") == "1",
            recommendation=None,
            recommendation_error="缺少订货单编号",
        )
    try:
        recommendation = build_order_recommendation(plan_id)
    except Exception as exc:
        return render_template(
            "order_recommendation.html",
            embed=request.args.get("embed") == "1",
            recommendation=None,
            recommendation_error=str(exc),
        )
    return render_template(
        "order_recommendation.html",
        embed=request.args.get("embed") == "1",
        recommendation=recommendation,
        recommendation_error=None,
    )


@prediction_bp.get("/order_plan/recommendation/export", endpoint="order_plan_recommendation_export")
def order_plan_recommendation_export():
    plan_id = (request.args.get("plan_id", "") or "").strip()
    if not plan_id:
        return redirect(url_for("prediction.order_plan_recommendation_page", plan_id=plan_id))
    recommendation = build_order_recommendation(plan_id)
    plan = get_order_plan(plan_id)
    rows = []
    for item in recommendation.get("rows") or []:
        coverage_rows = item.get("coverage_rows") or []
        rows.append(
            {
                "商品编码": str(item.get("product_code") or ""),
                "商品名称": str(item.get("product_name") or ""),
                "品类": str(item.get("category_name") or ""),
                "提前下单(天)": int(item.get("delivery_cycle_days") or 0),
                "下单日期": str(item.get("order_date") or ""),
                "配送模板": str(item.get("delivery_template_name") or ""),
                "安全库存": float(item.get("safety_stock") or 0.0),
                "当前库存": float(item.get("current_stock") or 0.0),
                "覆盖预测量": float(item.get("coverage_qty") or 0.0),
                "建议订货量": float(item.get("recommended_qty") or 0.0),
                "覆盖日期明细": " / ".join(
                    f"{str(row.get('predict_date') or '')} 预测 {round(float(row.get('forecast_qty') or 0.0), 2):g}"
                    for row in coverage_rows
                ),
                "计算过程": str(item.get("explain_text") or ""),
            }
        )
    df = pd.DataFrame(rows)

    future_rows = pd.DataFrame(plan.get("sku_future_rows") or []) if plan else pd.DataFrame()
    future_export_cols = [
        "门店编码",
        "商品类别",
        "商品代码",
        "商品名称",
        "预测日期",
        "预测销售量",
        "预测GMV",
        "原始预测GMV",
        "估算均价",
        "近7天均销",
        "上周同周几",
        "sku_key",
    ]
    if future_rows.empty:
        future_df = pd.DataFrame(columns=future_export_cols)
    else:
        future_rows = future_rows.copy()
        future_rows["预测日期"] = future_rows["预测日期"].astype(str)
        for col in future_export_cols:
            if col not in future_rows.columns:
                future_rows[col] = None
        future_df = future_rows[future_export_cols].copy()
        future_df = future_df.sort_values(["商品类别", "商品代码", "预测日期"]).reset_index(drop=True)

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="建议订货量")
        future_df.to_excel(writer, index=False, sheet_name="SKU后续预测明细")
    output.seek(0)
    filename = f"建议订货量_{recommendation.get('store_id')}_{recommendation.get('target_date')}.xlsx"
    return send_file(
        output,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        as_attachment=True,
        download_name=filename,
    )


@prediction_bp.post("/order_plan/confirm", endpoint="order_plan_confirm")
def order_plan_confirm():
    plan_id = (request.form.get("plan_id", "") or "").strip()
    plan = confirm_order_plan(plan_id)
    return {"ok": True, "plan_id": plan["id"], "status": plan["status"]}


@prediction_bp.get("/order_plan/snapshot", endpoint="order_plan_snapshot")
def order_plan_snapshot():
    plan_id = (request.args.get("plan_id", "") or "").strip()
    plan = get_order_plan(plan_id)
    if not plan:
        return {"ok": False, "error": "订货单不存在"}, 404
    return {
        "ok": True,
        "plan_id": plan["id"],
        "header": {
            "adjusted_store_gmv": plan["adjusted_store_gmv"],
        },
        "category_rows": plan["category_payload"]["rows"],
        "category_audit_map": None,
        "sku_rows": plan["sku_rows"],
    }
