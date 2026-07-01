from flask import Blueprint, redirect, render_template, request, url_for

import pipeline
from services.prediction_service import list_annotations, save_annotation, seed_annotations
from .admin_routes import is_admin_password_valid

annotation_bp = Blueprint("annotation", __name__)


@annotation_bp.post("/annotation", endpoint="submit_annotation")
def submit_annotation():
    store_id = request.form.get("store_id", "").strip()
    sale_date = request.form.get("sale_date", "").strip()
    reason = request.form.get("reason", "").strip()
    note = request.form.get("note", "").strip()
    if not store_id or not sale_date or not reason:
        return {"ok": False, "error": "缺少必要参数"}, 400
    if reason == "自定义" and not note:
        return {"ok": False, "error": "自定义原因必须填写备注"}, 400

    def _to_float(val):
        try:
            return float(val)
        except Exception:
            return None

    save_annotation(
        store_id=store_id,
        sale_date=sale_date,
        reason=reason,
        note=note,
        actual=_to_float(request.form.get("actual", "").strip()),
        pred=_to_float(request.form.get("pred", "").strip()),
        error_pct=_to_float(request.form.get("error_pct", "").strip()),
    )
    return {"ok": True}


@annotation_bp.get("/annotations", endpoint="annotations_page")
def annotations_page():
    store_id = request.args.get("store_id", "").strip()
    return render_template(
        "annotations.html",
        records=list_annotations(store_id),
        store_id=store_id,
        seed_error=request.args.get("seed_error") == "1",
        seed_done=request.args.get("seed_done") == "1",
    )


@annotation_bp.post("/annotations_seed", endpoint="annotations_seed")
def annotations_seed():
    if not is_admin_password_valid(request.form.get("admin_password", "")):
        return redirect(url_for("annotation.annotations_page", seed_error="1"))
    try:
        count = int(request.form.get("count", "40"))
    except ValueError:
        count = 40
    count = max(1, min(count, 500))
    seed_annotations(count=count, store_ids=None, store_list_loader=pipeline.get_store_list_from_db)
    return redirect(url_for("annotation.annotations_page", seed_done="1"))
