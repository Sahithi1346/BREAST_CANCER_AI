import torch

torch.set_num_threads(2)

from fastapi.testclient import TestClient
from backend.main import app

with TestClient(app) as client:
    h = client.get("/api/health")
    assert h.status_code == 200, h.text
    print("health:", h.status_code, h.json())

    meta = client.get("/api/numerical/metadata").json()
    assert meta["feature_count"] == 10, f"Expected 10 default features, got {meta['feature_count']}"

    # Test 10 Mean Features (Simplified)
    p10 = client.post(
        "/api/numerical/predict",
        json={
            "features": meta["mean10"]["sample_patients"][2]["features"],
            "feature_mode": "mean10",
            "model_name": "Random Forest",
            "patient_ref_id": "PT-TEST-10",
            "save_history": True,
        },
    )
    assert p10.status_code == 200, p10.text
    p10j = p10.json()
    print("numerical_10:", p10.status_code, p10j["prediction"], p10j["model_used"], p10j["feature_count"])

    # Test 30 Features (Advanced)
    p30 = client.post(
        "/api/numerical/predict",
        json={
            "features": meta["full30"]["sample_patients"][2]["features"],
            "feature_mode": "full30",
            "model_name": "Support Vector Machine",
            "patient_ref_id": "PT-TEST-30",
            "save_history": True,
        },
    )
    assert p30.status_code == 200, p30.text
    p30j = p30.json()
    print("numerical_30:", p30.status_code, p30j["prediction"], p30j["model_used"], p30j["feature_count"])

    u = client.post(
        "/api/image/analyze",
        data={"sample_class": "malignant", "modality": "ultrasound", "patient_ref_id": "PT-TEST-IMG"},
    )
    assert u.status_code == 200, u.text
    uj = u.json()
    print("image:", u.status_code, uj["prediction"], uj["raw_class"])

    pdf = client.get(f"/api/reports/{p10j['record_id']}")
    assert pdf.status_code == 200, pdf.text
    print("pdf:", pdf.status_code, len(pdf.content), "bytes")

    # Clean up test records
    client.delete(f"/api/history/{p10j['record_id']}")
    client.delete(f"/api/history/{p30j['record_id']}")
    client.delete(f"/api/history/{uj['record_id']}")
    print("cleanup: OK")
