"""
Train and evaluate ML models on the Breast Cancer Wisconsin (Diagnostic) dataset.
Trains both:
  1. Simplified 10 Mean Features pipeline (default numerical-analysis mode)
  2. Full 30 Features pipeline (advanced / comparison mode)
on the exact same stratified 80/20 held-out test split.
"""

import json
import os
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "data.csv")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "backend", "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

MEAN_10_FEATURES = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "concavity_mean",
    "concave points_mean",
    "symmetry_mean",
    "fractal_dimension_mean",
]


def load_clinical_data(path: str):
    df = pd.read_csv(path)
    drop_cols = [c for c in df.columns if c.lower() == "id" or c.startswith("Unnamed")]
    df = df.drop(columns=drop_cols, errors="ignore")
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="any")

    y = (df["diagnosis"].astype(str).str.upper() == "M").astype(int)
    X = df.drop(columns=["diagnosis"])
    return X, y


def train_pipeline(
    X_train_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    prefix: str,
    include_extra_benchmarks: bool = True,
) -> Dict[str, Any]:
    feature_names = list(X_train_df.columns)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_df)
    X_test_scaled = scaler.transform(X_test_df)

    models: Dict[str, Any] = {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=1.0, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, random_state=42
        ),
        "Support Vector Machine": SVC(
            kernel="rbf", C=2.0, probability=True, random_state=42
        ),
    }
    if include_extra_benchmarks:
        models["Gradient Boosting"] = GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
        )
        models["Neural Network (MLP)"] = MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42
        )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    benchmarks: List[Dict[str, Any]] = []
    best_model_name = ""
    best_model = None
    best_auc = -1.0

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred))
        rec = float(recall_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred))
        auc = float(roc_auc_score(y_test, y_prob))
        cm = confusion_matrix(y_test, y_pred).tolist()
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        step = max(1, len(fpr) // 25)
        roc_points = [
            {"fpr": round(float(f), 4), "tpr": round(float(t), 4)}
            for f, t in zip(fpr[::step], tpr[::step])
        ]
        if roc_points[-1]["fpr"] != 1.0:
            roc_points.append({"fpr": 1.0, "tpr": 1.0})

        cv_auc = float(
            cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="roc_auc").mean()
        )

        benchmarks.append(
            {
                "name": name,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(auc, 4),
                "cv_roc_auc": round(cv_auc, 4),
                "confusion_matrix": cm,
                "roc_curve": roc_points,
            }
        )

        if name in ("Logistic Regression", "Random Forest", "Support Vector Machine") and auc > best_auc:
            best_auc = auc
            best_model_name = name
            best_model = model

    assert best_model is not None
    rf_model = models["Random Forest"]
    lr_model = models["Logistic Regression"]
    svm_model = models["Support Vector Machine"]

    perm_res: Any = permutation_importance(
        best_model, X_test_scaled, y_test, n_repeats=10, random_state=42, scoring="roc_auc"
    )
    global_importance = []
    for idx, fname in enumerate(feature_names):
        global_importance.append(
            {
                "feature": fname,
                "importance": round(float(rf_model.feature_importances_[idx]), 4),
                "permutation_importance": round(float(max(0.0, perm_res.importances_mean[idx])), 4),
                "lr_coef": round(float(lr_model.coef_[0][idx]), 4),
            }
        )
    global_importance.sort(key=lambda x: x["importance"], reverse=True)

    feature_stats = {}
    benign_mask = y_train == 0
    malignant_mask = y_train == 1
    for fname in feature_names:
        col = X_train_df[fname]
        feature_stats[fname] = {
            "min": round(float(col.min()), 4),
            "max": round(float(col.max()), 4),
            "mean": round(float(col.mean()), 4),
            "std": round(float(col.std()), 4),
            "benign_mean": round(float(col[benign_mask].mean()), 4),
            "malignant_mean": round(float(col[malignant_mask].mean()), 4),
        }

    best_probs = best_model.predict_proba(X_test_scaled)[:, 1]
    sorted_idx = np.argsort(best_probs)
    low_idx = int(sorted_idx[2])
    mid_idx = int(np.argmin(np.abs(best_probs - 0.50)))
    high_idx = int(sorted_idx[-3])

    sample_patients = []
    for label, idx in [
        ("Low Risk Case (Benign Profile)", low_idx),
        ("Moderate / Borderline Case", mid_idx),
        ("High Risk Case (Malignant Profile)", high_idx),
    ]:
        row_dict = {k: round(float(v), 4) for k, v in X_test_df.iloc[idx].to_dict().items()}
        sample_patients.append(
            {
                "label": label,
                "actual_diagnosis": "Malignant" if int(y_test.iloc[idx]) == 1 else "Benign",
                "features": row_dict,
            }
        )

    # Save artifacts
    joblib.dump(best_model, os.path.join(ARTIFACTS_DIR, f"{prefix}_best_model.joblib"))
    joblib.dump(lr_model, os.path.join(ARTIFACTS_DIR, f"{prefix}_lr_model.joblib"))
    joblib.dump(rf_model, os.path.join(ARTIFACTS_DIR, f"{prefix}_rf_model.joblib"))
    joblib.dump(svm_model, os.path.join(ARTIFACTS_DIR, f"{prefix}_svm_model.joblib"))
    joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, f"{prefix}_scaler.joblib"))

    metadata = {
        "best_model_name": best_model_name,
        "feature_count": len(feature_names),
        "dataset_size": len(X_train_df) + len(X_test_df),
        "train_size": len(X_train_df),
        "test_size": len(X_test_df),
        "malignant_count": int(y_train.sum() + y_test.sum()),
        "benign_count": int((1 - y_train).sum() + (1 - y_test).sum()),
        "feature_names": feature_names,
        "feature_stats": feature_stats,
        "global_importance": global_importance,
        "benchmarks": benchmarks,
        "sample_patients": sample_patients,
    }

    with open(os.path.join(ARTIFACTS_DIR, f"{prefix}_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def main():
    X, y = load_clinical_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("=== Training Full 30-Feature Models ===")
    meta_30 = train_pipeline(
        X_train, X_test, y_train, y_test, prefix="clinical", include_extra_benchmarks=True
    )
    for b in meta_30["benchmarks"]:
        print(f"  - {b['name']}: Acc={b['accuracy']:.4f}, F1={b['f1_score']:.4f}, AUC={b['roc_auc']:.4f}")

    print("\n=== Training Simplified 10-Mean-Feature Models ===")
    meta_10 = train_pipeline(
        X_train[MEAN_10_FEATURES],
        X_test[MEAN_10_FEATURES],
        y_train,
        y_test,
        prefix="clinical_10",
        include_extra_benchmarks=False,
    )
    print(f"Best 10-Feature Model: {meta_10['best_model_name']}")
    for b in meta_10["benchmarks"]:
        print(f"  - {b['name']}: Acc={b['accuracy']:.4f}, F1={b['f1_score']:.4f}, AUC={b['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
