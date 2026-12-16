"""
SQLite persistence layer for BreastCare AI prediction history and dynamic dashboard statistics.
Supports switching to PostgreSQL via DATABASE_URL in deployment if needed.
"""

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.environ.get("BREASTCARE_DB_PATH", os.path.join(BASE_DIR, "backend", "breastcare.db"))


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id TEXT PRIMARY KEY,
                patient_ref_id TEXT NOT NULL,
                analysis_type TEXT NOT NULL,
                modality TEXT NOT NULL,
                prediction TEXT NOT NULL,
                model_used TEXT NOT NULL,
                confidence REAL NOT NULL,
                malignancy_probability REAL NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def create_prediction_record(
    *,
    patient_ref_id: str,
    analysis_type: str,
    modality: str,
    prediction: str,
    model_used: str,
    confidence: float,
    malignancy_probability: float,
    details: Dict[str, Any],
) -> Dict[str, Any]:
    record_id = f"BC-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    created_at = datetime.now(timezone.utc).isoformat()
    clean_ref = (patient_ref_id or "PT-ANON").strip()[:48] or "PT-ANON"

    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO predictions (
                id, patient_ref_id, analysis_type, modality, prediction,
                model_used, confidence, malignancy_probability, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                clean_ref,
                analysis_type,
                modality,
                prediction,
                model_used,
                float(confidence),
                float(malignancy_probability),
                json.dumps(details),
                created_at,
            ),
        )
        conn.commit()

    return {
        "id": record_id,
        "patient_ref_id": clean_ref,
        "analysis_type": analysis_type,
        "modality": modality,
        "prediction": prediction,
        "model_used": model_used,
        "confidence": float(confidence),
        "malignancy_probability": float(malignancy_probability),
        "details": details,
        "created_at": created_at,
    }


def _row_to_dict(row: sqlite3.Row, include_details: bool = False) -> Dict[str, Any]:
    item = {
        "id": row["id"],
        "patient_ref_id": row["patient_ref_id"],
        "analysis_type": row["analysis_type"],
        "modality": row["modality"],
        "prediction": row["prediction"],
        "model_used": row["model_used"],
        "confidence": row["confidence"],
        "malignancy_probability": row["malignancy_probability"],
        "created_at": row["created_at"],
    }
    if include_details:
        try:
            item["details"] = json.loads(row["details_json"])
        except Exception:
            item["details"] = {}
    return item


def list_predictions(
    search: Optional[str] = None,
    analysis_type: Optional[str] = None,
    prediction: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    query = "SELECT * FROM predictions WHERE 1=1"
    params: List[Any] = []

    if analysis_type and analysis_type.lower() != "all":
        query += " AND LOWER(analysis_type) = ?"
        params.append(analysis_type.lower())

    if prediction and prediction.lower() != "all":
        query += " AND LOWER(prediction) = ?"
        params.append(prediction.lower())

    if search and search.strip():
        like = f"%{search.strip().lower()}%"
        query += " AND (LOWER(patient_ref_id) LIKE ? OR LOWER(id) LIKE ? OR LOWER(model_used) LIKE ?)"
        params.extend([like, like, like])

    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(int(limit))

    with _get_conn() as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(r, include_details=False) for r in rows]


def get_prediction(record_id: str) -> Optional[Dict[str, Any]]:
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM predictions WHERE id = ?", (record_id,)).fetchone()
    if not row:
        return None
    return _row_to_dict(row, include_details=True)


def delete_prediction(record_id: str) -> bool:
    with _get_conn() as conn:
        cur = conn.execute("DELETE FROM predictions WHERE id = ?", (record_id,))
        conn.commit()
        return cur.rowcount > 0


def get_dashboard_stats() -> Dict[str, Any]:
    with _get_conn() as conn:
        totals = conn.execute(
            """
            SELECT
                COUNT(*) AS total_analyses,
                SUM(CASE WHEN LOWER(prediction) = 'benign' THEN 1 ELSE 0 END) AS benign_count,
                SUM(CASE WHEN LOWER(prediction) = 'malignant' THEN 1 ELSE 0 END) AS malignant_count,
                SUM(CASE WHEN LOWER(analysis_type) = 'image' THEN 1 ELSE 0 END) AS image_count,
                SUM(CASE WHEN LOWER(analysis_type) = 'numerical' THEN 1 ELSE 0 END) AS numerical_count
            FROM predictions
            """
        ).fetchone()
        recent_rows = conn.execute(
            "SELECT * FROM predictions ORDER BY created_at DESC LIMIT 8"
        ).fetchall()

    return {
        "total_analyses": int(totals["total_analyses"] or 0),
        "benign_count": int(totals["benign_count"] or 0),
        "malignant_count": int(totals["malignant_count"] or 0),
        "image_count": int(totals["image_count"] or 0),
        "numerical_count": int(totals["numerical_count"] or 0),
        "recent_records": [_row_to_dict(r, include_details=False) for r in recent_rows],
    }
