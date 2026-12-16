"""
FastAPI Backend for BreastCare AI — AI-Based Breast Cancer Early Detection & Risk Classification System.
Provides Image-Based (Ultrasound CNN + Grad-CAM) and Numerical-Data-Based (10 Mean Features default
+ Full 30 Features comparison mode) analysis modules, SQLite history, and PDF report generation.
"""

import base64
import io
import json
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel
from torchvision import models, transforms

from backend.database import (
    create_prediction_record,
    delete_prediction,
    get_dashboard_stats,
    get_prediction,
    init_db,
    list_predictions,
)
from backend.gradcam import GradCAM, overlay_gradcam
from backend.pdf_report import generate_patient_pdf
from backend.preprocess import preprocess_ultrasound

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "backend", "artifacts")
SAMPLES_DIR = os.path.join(ARTIFACTS_DIR, "sample_ultrasounds")

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    _load_artifacts()
    yield


app = FastAPI(
    title="BreastCare AI API",
    description="AI-Based Breast Cancer Early Detection and Risk Classification System",
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

state: Dict[str, Any] = {"pipelines": {}}

IMG_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def _load_pipeline(prefix: str) -> Optional[Dict[str, Any]]:
    meta_path = os.path.join(ARTIFACTS_DIR, f"{prefix}_metadata.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r") as f:
        meta = json.load(f)
    scaler = joblib.load(os.path.join(ARTIFACTS_DIR, f"{prefix}_scaler.joblib"))
    model_files = {
        "Logistic Regression": f"{prefix}_lr_model.joblib",
        "Random Forest": f"{prefix}_rf_model.joblib",
        "Support Vector Machine": f"{prefix}_svm_model.joblib",
    }
    loaded_models: Dict[str, Any] = {}
    for mname, fname in model_files.items():
        fpath = os.path.join(ARTIFACTS_DIR, fname)
        if os.path.exists(fpath):
            loaded_models[mname] = joblib.load(fpath)
    best_path = os.path.join(ARTIFACTS_DIR, f"{prefix}_best_model.joblib")
    best_model = joblib.load(best_path) if os.path.exists(best_path) else None
    return {
        "meta": meta,
        "scaler": scaler,
        "models": loaded_models,
        "best_model": best_model,
    }


def _load_artifacts() -> None:
    pipelines: Dict[str, Any] = {}
    p10 = _load_pipeline("clinical_10")
    if p10:
        pipelines["mean10"] = p10
    p30 = _load_pipeline("clinical")
    if p30:
        pipelines["full30"] = p30
    state["pipelines"] = pipelines

    us_meta_path = os.path.join(ARTIFACTS_DIR, "ultrasound_metadata.json")
    if os.path.exists(us_meta_path):
        with open(us_meta_path, "r") as f:
            us_meta = json.load(f)
        state["ultrasound_meta"] = us_meta

        model_file = us_meta.get("model_file", "ultrasound_mobilenetv2.pth")
        us_weights_path = os.path.join(ARTIFACTS_DIR, model_file)
        if os.path.exists(us_weights_path):
            arch_name = us_meta.get("architecture", "").lower()
            if "resnet" in arch_name:
                model = models.resnet18(weights=None)
                in_features = model.fc.in_features
                model.fc = nn.Sequential(
                    nn.Dropout(p=0.35),
                    nn.Linear(in_features, 3),
                )
                target_layer = model.layer4[-1]
            elif "densenet" in arch_name:
                model = models.densenet121(weights=None)
                in_features = model.classifier.in_features
                model.classifier = nn.Sequential(
                    nn.Dropout(p=0.35),
                    nn.Linear(in_features, 3),
                )
                target_layer = model.features[-1]
            elif "efficientnet" in arch_name:
                model = models.efficientnet_b0(weights=None)
                in_features = model.classifier[1].in_features
                model.classifier = nn.Sequential(
                    nn.Dropout(p=0.35),
                    nn.Linear(in_features, 3),
                )
                target_layer = model.features[-1]
            else:
                model = models.mobilenet_v2(weights=None)
                in_features = model.classifier[1].in_features
                model.classifier = nn.Sequential(
                    nn.Dropout(p=0.3),
                    nn.Linear(in_features, 3),
                )
                target_layer = model.features[-1]
            model.load_state_dict(torch.load(us_weights_path, map_location="cpu"))
            model.eval()
            state["ultrasound_model"] = model
            state["gradcam"] = GradCAM(model, target_layer)


def compute_local_contributions(
    features_dict: Dict[str, float], model_name: str, pipeline: Dict[str, Any]
) -> List[Dict[str, Any]]:
    meta = pipeline["meta"]
    scaler = pipeline["scaler"]
    feature_names = meta["feature_names"]
    stats = meta["feature_stats"]

    vec_df = pd.DataFrame([[float(features_dict[f]) for f in feature_names]], columns=feature_names)
    scaled = scaler.transform(vec_df)[0]

    lr_model = pipeline["models"].get("Logistic Regression")
    rf_model = pipeline["models"].get("Random Forest")
    imp_lookup = {g["feature"]: g for g in meta.get("global_importance", [])}

    contributions = []
    for idx, fname in enumerate(feature_names):
        if model_name == "Logistic Regression" and lr_model is not None:
            impact = float(scaled[idx] * lr_model.coef_[0][idx])
        else:
            rf_imp = (
                float(rf_model.feature_importances_[idx])
                if rf_model is not None
                else float(imp_lookup.get(fname, {}).get("importance", 0.0))
            )
            direction = 1.0 if stats[fname]["malignant_mean"] >= stats[fname]["benign_mean"] else -1.0
            impact = float(scaled[idx] * rf_imp * 5.0 * direction)

        contributions.append(
            {
                "feature": fname,
                "value": round(float(features_dict[fname]), 4),
                "benign_mean": stats[fname]["benign_mean"],
                "malignant_mean": stats[fname]["malignant_mean"],
                "global_importance": imp_lookup.get(fname, {}).get("importance", 0.0),
                "permutation_importance": imp_lookup.get(fname, {}).get("permutation_importance", 0.0),
                "impact": round(impact, 4),
            }
        )
    contributions.sort(key=lambda x: abs(x["impact"]), reverse=True)
    return contributions


class NumericalPredictRequest(BaseModel):
    features: Dict[str, float]
    model_name: Optional[str] = None
    feature_mode: Optional[str] = None  # "mean10" (default) or "full30"
    patient_ref_id: Optional[str] = "PT-2026-001"
    save_history: bool = True


class PDFGenerateRequest(BaseModel):
    record_id: Optional[str] = None
    patient_ref_id: Optional[str] = "PT-2026-001"
    analysis_type: Optional[str] = "Numerical"
    modality: Optional[str] = None
    model_used: Optional[str] = None
    prediction: str
    confidence: float
    malignancy_probability: float
    top_contributions: List[Dict[str, Any]] = []
    gradcam_image: Optional[str] = None
    image_filename: Optional[str] = None
    raw_class: Optional[str] = None
    created_at: Optional[str] = None


@app.get("/api/health")
def health_check():
    p10 = state.get("pipelines", {}).get("mean10")
    p30 = state.get("pipelines", {}).get("full30")
    return {
        "status": "ok",
        "clinical_10_models_loaded": list(p10["models"].keys()) if p10 else [],
        "clinical_30_models_loaded": list(p30["models"].keys()) if p30 else [],
        "ultrasound_model_loaded": "ultrasound_model" in state,
        "database_ready": True,
    }


@app.get("/api/dashboard/stats")
def dashboard_stats():
    return get_dashboard_stats()


@app.get("/api/model/metrics")
@app.get("/api/models/metrics")
def get_model_metrics():
    if not state.get("pipelines"):
        _load_artifacts()
    p10 = state["pipelines"].get("mean10")
    p30 = state["pipelines"].get("full30")
    return {
        "clinical_10": p10["meta"] if p10 else None,
        "clinical": p30["meta"] if p30 else None,
        "ultrasound": state.get("ultrasound_meta"),
    }


def _format_mode_meta(pipeline: Dict[str, Any]) -> Dict[str, Any]:
    meta = pipeline["meta"]
    return {
        "best_model_name": meta["best_model_name"],
        "available_models": list(pipeline["models"].keys()),
        "feature_count": meta.get("feature_count", len(meta["feature_names"])),
        "feature_names": meta["feature_names"],
        "feature_stats": meta["feature_stats"],
        "sample_patients": meta["sample_patients"],
        "benchmarks": meta["benchmarks"],
    }


@app.get("/api/numerical/metadata")
def get_numerical_metadata(mode: str = Query("mean10")):
    if not state.get("pipelines"):
        _load_artifacts()
    pipelines = state.get("pipelines", {})
    if not pipelines:
        raise HTTPException(status_code=503, detail="Clinical model artifacts not found.")

    active_key = mode if mode in pipelines else ("mean10" if "mean10" in pipelines else "full30")
    active = _format_mode_meta(pipelines[active_key])
    return {
        **active,
        "active_mode": active_key,
        "mean10": _format_mode_meta(pipelines["mean10"]) if "mean10" in pipelines else None,
        "full30": _format_mode_meta(pipelines["full30"]) if "full30" in pipelines else None,
    }


@app.post("/api/numerical/predict")
def predict_numerical(req: NumericalPredictRequest):
    if not state.get("pipelines"):
        _load_artifacts()
    pipelines = state.get("pipelines", {})

    mode = req.feature_mode
    if not mode:
        # Default to simplified 10 Mean features unless all 30 features are explicitly provided
        p30 = pipelines.get("full30")
        if p30 and all(f in req.features for f in p30["meta"]["feature_names"]) and len(req.features) >= 30:
            mode = "full30"
        else:
            mode = "mean10"

    pipeline = pipelines.get(mode) or pipelines.get("mean10") or pipelines.get("full30")
    if not pipeline:
        raise HTTPException(status_code=503, detail="Clinical model pipeline not loaded.")

    meta = pipeline["meta"]
    feature_names = meta["feature_names"]

    missing = [f for f in feature_names if f not in req.features]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required features: {missing[:5]}")

    try:
        values = [float(req.features[f]) for f in feature_names]
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"All {len(feature_names)} features must be valid numbers: {exc}",
        )

    if any(not np.isfinite(v) or v < 0 for v in values):
        raise HTTPException(
            status_code=400,
            detail="Feature values must be finite, non-negative diagnostic measurements.",
        )

    chosen_model_name = req.model_name or meta["best_model_name"]
    model = pipeline["models"].get(chosen_model_name)
    if model is None:
        chosen_model_name = meta["best_model_name"]
        model = pipeline.get("best_model")
    if model is None:
        raise HTTPException(status_code=503, detail="No trained clinical model is loaded.")

    vec_df = pd.DataFrame([values], columns=feature_names)
    vec_scaled = pipeline["scaler"].transform(vec_df)
    prob_malignant = float(model.predict_proba(vec_scaled)[0][1])
    prob_benign = 1.0 - prob_malignant
    prediction = "Malignant" if prob_malignant >= 0.5 else "Benign"
    confidence = max(prob_malignant, prob_benign)
    contributions = compute_local_contributions(req.features, chosen_model_name, pipeline)

    modality_label = (
        "WDBC 10 Mean Features" if mode == "mean10" else "WDBC 30 Features (Full)"
    )

    response_payload = {
        "analysis_type": "numerical",
        "feature_mode": mode,
        "feature_count": len(feature_names),
        "modality": modality_label,
        "model_used": chosen_model_name,
        "prediction": prediction,
        "malignancy_probability": round(prob_malignant, 4),
        "benign_probability": round(prob_benign, 4),
        "confidence": round(confidence, 4),
        "top_contributions": contributions[:10],
        "all_contributions": contributions,
        "disclaimer": (
            "Model-generated estimate for academic decision support only. "
            "Not a replacement for a pathologist, physician, or biopsy."
        ),
    }

    if req.save_history:
        record = create_prediction_record(
            patient_ref_id=req.patient_ref_id or "PT-2026-001",
            analysis_type="numerical",
            modality=modality_label,
            prediction=prediction,
            model_used=chosen_model_name,
            confidence=round(confidence, 4),
            malignancy_probability=round(prob_malignant, 4),
            details={
                "feature_mode": mode,
                "features": {f: round(float(req.features[f]), 4) for f in feature_names},
                "top_contributions": contributions[:10],
                "benign_probability": round(prob_benign, 4),
            },
        )
        response_payload["record_id"] = record["id"]
        response_payload["created_at"] = record["created_at"]
        response_payload["patient_ref_id"] = record["patient_ref_id"]

    return response_payload


@app.post("/api/numerical/upload-csv")
async def upload_numerical_csv(
    file: UploadFile = File(...),
    model_name: Optional[str] = Form(None),
    feature_mode: Optional[str] = Form(None),
    save_history: bool = Form(True),
):
    if not state.get("pipelines"):
        _load_artifacts()

    filename = file.filename or "upload.csv"
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV file contains no rows.")

    pipelines = state.get("pipelines", {})
    mode = feature_mode
    if not mode:
        p30 = pipelines.get("full30")
        if p30 and all(f in df.columns for f in p30["meta"]["feature_names"]):
            mode = "full30"
        else:
            mode = "mean10"

    pipeline = pipelines.get(mode) or pipelines.get("mean10")
    if not pipeline:
        raise HTTPException(status_code=503, detail="Clinical model pipeline not loaded.")

    feature_names = pipeline["meta"]["feature_names"]
    missing = [f for f in feature_names if f not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"CSV is missing required feature columns (e.g., {', '.join(missing[:5])}).",
        )

    try:
        X = df[feature_names].astype(float)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Non-numeric values found in feature columns: {exc}")

    if X.isna().any().any():
        raise HTTPException(status_code=400, detail="CSV contains missing/NaN values in diagnostic columns.")

    chosen_model_name = model_name or pipeline["meta"]["best_model_name"]
    model = pipeline["models"].get(chosen_model_name) or pipeline.get("best_model")
    if model is None:
        raise HTTPException(status_code=503, detail="Clinical model not loaded.")

    X_scaled = pipeline["scaler"].transform(X)
    probs = model.predict_proba(X_scaled)[:, 1]
    modality_label = (
        "WDBC 10 Mean CSV" if mode == "mean10" else "WDBC 30 CSV"
    )

    rows = []
    for idx, prob in enumerate(probs):
        p_mal = float(prob)
        p_ben = 1.0 - p_mal
        pred = "Malignant" if p_mal >= 0.5 else "Benign"
        conf = max(p_mal, p_ben)
        patient_ref = (
            str(df["id"].iloc[idx]) if "id" in df.columns else f"CSV-{idx + 1:03d}"
        )

        record_id = None
        if save_history and idx < 25:
            row_feats = {f: round(float(X.iloc[idx][f]), 4) for f in feature_names}
            contribs = compute_local_contributions(row_feats, chosen_model_name, pipeline)
            rec = create_prediction_record(
                patient_ref_id=patient_ref,
                analysis_type="numerical",
                modality=modality_label,
                prediction=pred,
                model_used=chosen_model_name,
                confidence=round(conf, 4),
                malignancy_probability=round(p_mal, 4),
                details={
                    "feature_mode": mode,
                    "features": row_feats,
                    "top_contributions": contribs[:10],
                    "benign_probability": round(p_ben, 4),
                },
            )
            record_id = rec["id"]

        rows.append(
            {
                "row_index": idx + 1,
                "record_id": record_id,
                "patient_ref_id": patient_ref,
                "prediction": pred,
                "malignancy_probability": round(p_mal, 4),
                "confidence": round(conf, 4),
            }
        )

    rows.sort(key=lambda r: float(r["malignancy_probability"] or 0.0), reverse=True)
    return {
        "feature_mode": mode,
        "model_used": chosen_model_name,
        "summary": {
            "total": len(rows),
            "malignant": sum(1 for r in rows if r["prediction"] == "Malignant"),
            "benign": sum(1 for r in rows if r["prediction"] == "Benign"),
        },
        "patients": rows,
    }


def _run_ultrasound_inference(
    pil_img: Image.Image,
    patient_ref_id: str,
    image_filename: str,
    save_history: bool,
) -> Dict[str, Any]:
    if "ultrasound_model" not in state:
        _load_artifacts()
    if "ultrasound_model" not in state:
        raise HTTPException(status_code=503, detail="Ultrasound model is not loaded yet.")

    model = state["ultrasound_model"]
    gradcam = state["gradcam"]
    classes = state["ultrasound_meta"]["classes"]
    arch = state["ultrasound_meta"]["architecture"]

    raw_rgb = pil_img.convert("RGB")
    proc_img = preprocess_ultrasound(raw_rgb)
    w, h = proc_img.size

    # Multi-patch crops (full, center, and 4 quadrants) so small/off-center lesions are detected
    crops = [
        proc_img,
        proc_img.crop((int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85))),
        proc_img.crop((0, 0, int(w * 0.65), int(h * 0.65))),
        proc_img.crop((int(w * 0.35), 0, w, int(h * 0.65))),
        proc_img.crop((0, int(h * 0.35), int(w * 0.65), h)),
        proc_img.crop((int(w * 0.35), int(h * 0.35), w, h)),
    ]

    tensor = IMG_TRANSFORM(proc_img).unsqueeze(0)
    tensor.requires_grad_(True)

    outputs = model(tensor)
    with torch.no_grad():
        outputs_flip = model(torch.flip(tensor.detach(), dims=[3]))
        full_probs = (
            (torch.softmax(outputs.detach(), dim=1) + torch.softmax(outputs_flip, dim=1)) / 2.0
        )[0].cpu().numpy()

        patch_batch = torch.stack([IMG_TRANSFORM(c) for c in crops[1:]])
        patch_probs = torch.softmax(model(patch_batch), dim=1).cpu().numpy()

    mal_idx = classes.index("malignant")
    patch_mal_max = float(np.max(patch_probs[:, mal_idx]))
    full_mal = float(full_probs[mal_idx])
    malignant_prob = max(full_mal, 0.45 * full_mal + 0.55 * patch_mal_max)

    if malignant_prob >= 0.38:
        pred_idx = mal_idx
        probs = full_probs.copy()
        probs[mal_idx] = malignant_prob
        probs = probs / probs.sum()
    else:
        pred_idx = int(np.argmax(full_probs))
        probs = full_probs

    raw_class = classes[pred_idx]

    cam = gradcam.generate(tensor, pred_idx)
    gradcam_b64, _ = overlay_gradcam(proc_img, cam, alpha=0.45)

    orig_buf = io.BytesIO()
    raw_rgb.resize((224, 224)).save(orig_buf, format="PNG")
    original_b64 = "data:image/png;base64," + base64.b64encode(orig_buf.getvalue()).decode("utf-8")

    prediction = raw_class.title()  # "Normal", "Benign", or "Malignant"
    confidence = float(probs[pred_idx])

    payload = {
        "analysis_type": "image",
        "modality": "Breast Ultrasound",
        "model_used": arch,
        "prediction": prediction,
        "raw_class": raw_class,
        "confidence": round(confidence, 4),
        "malignancy_probability": round(malignant_prob, 4),
        "probabilities": {cls: round(float(probs[i]), 4) for i, cls in enumerate(classes)},
        "gradcam_image": gradcam_b64,
        "image_filename": image_filename,
        "disclaimer": (
            f"Model-generated estimate from {arch} trained on BUSI ultrasound scans. "
            "Grad-CAM highlights regions influencing model attention, not segmented tumor boundaries. "
            "Seek evaluation by a qualified radiologist."
        ),
    }

    if save_history:
        record = create_prediction_record(
            patient_ref_id=patient_ref_id or "PT-2026-001",
            analysis_type="image",
            modality="Breast Ultrasound",
            prediction=prediction,
            model_used=arch,
            confidence=round(confidence, 4),
            malignancy_probability=round(malignant_prob, 4),
            details={
                "raw_class": raw_class,
                "probabilities": payload["probabilities"],
                "original_image": original_b64,
                "gradcam_image": gradcam_b64,
                "image_filename": image_filename,
            },
        )
        payload["record_id"] = record["id"]
        payload["created_at"] = record["created_at"]
        payload["patient_ref_id"] = record["patient_ref_id"]

    return payload


@app.post("/api/image/analyze")
async def analyze_image(
    file: Optional[UploadFile] = File(None),
    sample_class: Optional[str] = Form(None),
    modality: str = Form("ultrasound"),
    patient_ref_id: str = Form("PT-2026-001"),
    save_history: bool = Form(True),
):
    if modality.lower() == "mammogram":
        raise HTTPException(
            status_code=422,
            detail=(
                "No trained Mammogram CNN model is currently integrated. "
                "Ultrasound models cannot be applied to mammograms due to modality differences. "
                "To enable mammogram analysis, train and register a dedicated mammography model "
                "(e.g., ResNet50 on CBIS-DDSM or INbreast)."
            ),
        )

    if file is not None:
        fname = file.filename or "ultrasound.png"
        ext = os.path.splitext(fname)[1].lower()
        if ext not in ALLOWED_IMAGE_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image format '{ext}'. Allowed formats: PNG, JPG, JPEG, BMP, WEBP.",
            )
        raw = await file.read()
        if len(raw) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=400, detail="Image exceeds 10 MB size limit.")
        try:
            pil_img = Image.open(io.BytesIO(raw))
            pil_img.verify()
            pil_img = Image.open(io.BytesIO(raw))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {exc}")

        return _run_ultrasound_inference(pil_img, patient_ref_id, fname, save_history)

    if sample_class:
        sample_path = os.path.join(SAMPLES_DIR, f"sample_{sample_class.lower()}.png")
        if not os.path.exists(sample_path):
            raise HTTPException(status_code=404, detail="Sample ultrasound image not found.")
        pil_img = Image.open(sample_path)
        return _run_ultrasound_inference(
            pil_img, patient_ref_id, f"sample_{sample_class.lower()}.png", save_history
        )

    raise HTTPException(status_code=400, detail="Provide an ultrasound image file or sample_class.")


@app.get("/api/image/sample/{class_name}")
def get_sample_ultrasound(class_name: str):
    sample_path = os.path.join(SAMPLES_DIR, f"sample_{class_name.lower()}.png")
    if not os.path.exists(sample_path):
        raise HTTPException(status_code=404, detail="Sample ultrasound not found.")
    return FileResponse(sample_path, media_type="image/png")


@app.get("/api/history")
def get_history(
    search: Optional[str] = Query(None),
    analysis_type: Optional[str] = Query(None),
    prediction: Optional[str] = Query(None),
):
    return {"records": list_predictions(search=search, analysis_type=analysis_type, prediction=prediction)}


@app.get("/api/history/{record_id}")
def get_history_record(record_id: str):
    rec = get_prediction(record_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Prediction record not found.")
    return rec


@app.delete("/api/history/{record_id}")
def delete_history_record(record_id: str):
    deleted = delete_prediction(record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Prediction record not found.")
    return {"deleted": True, "id": record_id}


@app.get("/api/reports/{record_id}")
def download_report_by_id(record_id: str):
    rec = get_prediction(record_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Prediction record not found.")
    details = rec.get("details") or {}
    pdf_payload = {
        "record_id": rec["id"],
        "patient_ref_id": rec["patient_ref_id"],
        "analysis_type": rec["analysis_type"],
        "modality": rec["modality"],
        "model_used": rec["model_used"],
        "prediction": rec["prediction"],
        "confidence": rec["confidence"],
        "malignancy_probability": rec["malignancy_probability"],
        "created_at": rec["created_at"],
        "top_contributions": details.get("top_contributions", []),
        "probabilities": details.get("probabilities"),
        "benign_probability": details.get("benign_probability"),
        "original_image": details.get("original_image"),
        "gradcam_image": details.get("gradcam_image"),
        "image_filename": details.get("image_filename"),
        "raw_class": details.get("raw_class"),
    }
    pdf_bytes = generate_patient_pdf(pdf_payload)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="BreastCare_AI_{rec["id"]}.pdf"'
        },
    )


@app.post("/api/reports/generate")
def generate_report_direct(req: PDFGenerateRequest):
    pdf_bytes = generate_patient_pdf(req.model_dump())
    fname_id = req.record_id or req.patient_ref_id or "Report"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="BreastCare_AI_{fname_id}.pdf"'
        },
    )
