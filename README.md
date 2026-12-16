# BreastCare AI — Multimodal Breast Cancer Early Detection & Risk Classification System

An **AI in Healthcare** full-stack clinical decision support system combining **Tabular Biopsy Machine Learning** (Wisconsin Diagnostic Breast Cancer Dataset) and **Ultrasound Deep Learning + Grad-CAM** (BUSI Ultrasound Dataset) into a unified React + FastAPI web application.

## Key Features
- **Multimodal Screening & Risk Fusion:** Combines 30 FNA clinical biopsy biomarkers with ultrasound CNN malignancy probabilities into a unified 3-tier risk stratification (**Low**, **Moderate**, **High Risk**).
- **Ultrasound AI + Grad-CAM Heatmaps:** Transfer learning (`MobileNetV2`) trained on 780 BUSI ultrasound scans (`normal`, `benign`, `malignant`) with visual Grad-CAM attention overlays highlighting suspicious regions.
- **Explainable AI (XAI):** Local per-patient feature contribution breakdown showing *why* a patient received their risk score.
- **Interactive "What-If" Simulator:** Real-time biomarker sliders demonstrating how morphological changes shift malignancy risk.
- **Batch Clinic Triage:** Upload a patient CSV to score and rank patients by urgency.
- **Downloadable Clinical PDF Reports:** One-click Patient Risk Assessment PDF export with risk banner, clinical next steps, XAI table, and Grad-CAM image.
- **Model Benchmarking Dashboard:** Compares Logistic Regression, Random Forest, Gradient Boosting, SVM, MLP, and MobileNetV2.

## Project Structure
```
BREASTCANCER/
├── data/
│   ├── data.csv                      # Wisconsin Diagnostic Breast Cancer dataset
│   └── Dataset_BUSI_with_GT/         # BUSI Ultrasound dataset (benign, malignant, normal)
├── backend/
│   ├── train_clinical.py             # Trains 5 tabular ML models & saves artifacts
│   ├── train_ultrasound.py           # Trains MobileNetV2 CNN on BUSI images
│   ├── gradcam.py                    # Grad-CAM visual explanation generator
│   ├── pdf_report.py                 # ReportLab clinical PDF generator
│   ├── main.py                       # FastAPI REST API
│   └── artifacts/                    # Saved models, scalers, metadata & sample scans
├── frontend/                         # React + Vite web application
└── requirements.txt
```

## How to Run Locally

### 1. Train Models (if not already trained)
```powershell
python backend/train_clinical.py
python backend/train_ultrasound.py
```

### 2. Start the FastAPI Backend
```powershell
uvicorn backend.main:app --reload --port 8000
```

### 3. Start the React Frontend
```powershell
cd frontend
npm run dev
```
Open `http://localhost:5173` in your browser.
