"""
Generate a downloadable BreastCare AI Patient Assessment PDF report using ReportLab.
Includes full probability breakdown, side-by-side Original Scan + Grad-CAM heatmap,
XAI diagnostic feature contributions, and questions to discuss with a doctor.
"""

import base64
import io
from datetime import datetime
from typing import Any, Dict, List, Optional

from reportlab.lib import colors  # type: ignore
from reportlab.lib.pagesizes import letter  # type: ignore
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # type: ignore
from reportlab.lib.units import inch  # type: ignore
from reportlab.platypus import (  # type: ignore
    Flowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PRIMARY_TEAL = colors.HexColor("#0F766E")
ACCENT_TEAL = colors.HexColor("#0D9488")
LIGHT_MINT = colors.HexColor("#CCFBF1")
TEXT_SLATE = colors.HexColor("#0F172A")


def _prediction_color(prediction: str):
    p = (prediction or "").lower()
    if "malignant" in p:
        return colors.HexColor("#DC2626")
    if "normal" in p:
        return colors.HexColor("#0D9488")
    return colors.HexColor("#059669")


def _b64_to_rl_image(data_uri: str, width: float, height: float) -> RLImage:
    raw_b64 = data_uri.split("base64,", 1)[1] if "base64," in data_uri else data_uri
    img_bytes = base64.b64decode(raw_b64)
    return RLImage(io.BytesIO(img_bytes), width=width, height=height)


def generate_patient_pdf(payload: Dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    story: List[Flowable] = []

    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=PRIMARY_TEAL,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "SubCustom",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "SecCustom",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=PRIMARY_TEAL,
        spaceBefore=12,
        spaceAfter=6,
    )

    story.append(
        Paragraph(
            "BreastCare AI — Early Detection &amp; Risk Classification Report",
            title_style,
        )
    )
    analysis_date = payload.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
    record_id = payload.get("record_id") or payload.get("id") or "LIVE-SESSION"
    story.append(
        Paragraph(
            f"Record ID: <b>{record_id}</b> &nbsp;|&nbsp; Analysis Date: {analysis_date}",
            subtitle_style,
        )
    )

    # Patient & Analysis Metadata Table
    patient_ref_id = payload.get("patient_ref_id") or payload.get("patient_id") or "PT-2026-001"
    analysis_type = payload.get("analysis_type") or "Numerical"
    modality = payload.get("modality") or (
        "Breast Ultrasound" if str(analysis_type).lower() == "image" else "WDBC 10 Mean Features"
    )
    model_used = payload.get("model_used") or "BreastCare AI Model"

    meta_table = Table(
        [
            ["Patient Reference ID", str(patient_ref_id), "Analysis Type", str(analysis_type).title()],
            ["Modality / Input", str(modality), "Model Used", str(model_used)],
        ],
        colWidths=[1.45 * inch, 2.15 * inch, 1.3 * inch, 2.3 * inch],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_MINT),
                ("BACKGROUND", (2, 0), (2, -1), LIGHT_MINT),
                ("TEXTCOLOR", (0, 0), (-1, -1), TEXT_SLATE),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#99F6E4")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 12))

    # Classification Banner
    prediction = payload.get("prediction") or "Benign"
    malignancy_prob = float(payload.get("malignancy_probability", 0.0)) * 100
    confidence = float(payload.get("confidence", 0.0)) * 100
    banner_color = _prediction_color(prediction)

    pred_table = Table(
        [
            [
                Paragraph(
                    f"<b>MODEL PREDICTION: {prediction.upper()}</b>",
                    ParagraphStyle("PredBanner", fontSize=12, textColor=colors.white),
                ),
                Paragraph(
                    f"<b>Confidence: {confidence:.1f}% &nbsp;|&nbsp; Malignancy Prob: {malignancy_prob:.1f}%</b>",
                    ParagraphStyle("PredVal", fontSize=10, textColor=colors.white, alignment=2),
                ),
            ]
        ],
        colWidths=[3.4 * inch, 3.8 * inch],
    )
    pred_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), banner_color),
                ("PADDING", (0, 0), (-1, -1), 10),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(pred_table)
    story.append(Spacer(1, 10))

    # Full Probability Breakdown
    probs_dict: Dict[str, Any] = payload.get("probabilities") or {}
    story.append(Paragraph("Full Probability Breakdown", section_style))
    if probs_dict:
        prob_rows = [["Class", "Model Probability"]]
        for cls_name in ["normal", "benign", "malignant"]:
            if cls_name in probs_dict:
                prob_rows.append([cls_name.title(), f"{float(probs_dict[cls_name]) * 100:.1f}%"])
        for cls_name, val in probs_dict.items():
            if cls_name not in ("normal", "benign", "malignant"):
                prob_rows.append([str(cls_name).title(), f"{float(val) * 100:.1f}%"])
    else:
        benign_prob = float(
            payload.get("benign_probability", max(0.0, 1.0 - float(payload.get("malignancy_probability", 0.0))))
        ) * 100
        prob_rows = [
            ["Classification", "Model Probability"],
            ["Benign", f"{benign_prob:.1f}%"],
            ["Malignant", f"{malignancy_prob:.1f}%"],
        ]

    prob_table = Table(prob_rows, colWidths=[3.6 * inch, 3.6 * inch])
    prob_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_TEAL),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#99F6E4")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3FAFA")]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(prob_table)

    # Numerical Feature Contributions (XAI)
    contributions: List[Dict[str, Any]] = payload.get("top_contributions") or []
    if contributions:
        story.append(Paragraph("Explainable AI (XAI) — Diagnostic Feature Contributions", section_style))
        rows = [["Diagnostic Feature", "Measured Value", "Benign Mean", "Model Impact"]]
        for item in contributions[:10]:
            impact = float(item.get("impact", 0.0))
            direction = "Toward Malignant (+)" if impact > 0 else "Toward Benign (-)"
            rows.append(
                [
                    str(item.get("feature", "")),
                    f"{float(item.get('value', 0.0)):.4f}",
                    f"{float(item.get('benign_mean', 0.0)):.4f}",
                    f"{direction} ({impact:+.3f})",
                ]
            )
        feat_table = Table(rows, colWidths=[2.3 * inch, 1.3 * inch, 1.3 * inch, 2.3 * inch])
        feat_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_TEAL),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#99F6E4")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3FAFA")]),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(feat_table)

    # Side-by-Side Original Scan + Grad-CAM Heatmap
    original_b64: Optional[str] = payload.get("original_image")
    gradcam_b64: Optional[str] = payload.get("gradcam_image")
    image_ref = payload.get("image_filename")

    if (original_b64 and "base64," in original_b64) or (gradcam_b64 and "base64," in gradcam_b64):
        story.append(
            Paragraph("Ultrasound Imaging &amp; Explainable AI (Grad-CAM Attention)", section_style)
        )
        if image_ref:
            story.append(Paragraph(f"Uploaded Image Reference: <b>{image_ref}</b>", styles["Normal"]))
            story.append(Spacer(1, 6))

        if original_b64 and "base64," in original_b64 and gradcam_b64 and "base64," in gradcam_b64:
            img_table = Table(
                [
                    [
                        _b64_to_rl_image(original_b64, width=3.1 * inch, height=2.3 * inch),
                        _b64_to_rl_image(gradcam_b64, width=3.1 * inch, height=2.3 * inch),
                    ],
                    [
                        Paragraph("<b>Original Uploaded Scan</b>", ParagraphStyle("Cap1", fontSize=9, alignment=1)),
                        Paragraph("<b>Grad-CAM (Model Attention)</b>", ParagraphStyle("Cap2", fontSize=9, alignment=1, textColor=PRIMARY_TEAL)),
                    ],
                ],
                colWidths=[3.6 * inch, 3.6 * inch],
            )
            img_table.setStyle(
                TableStyle(
                    [
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("BOX", (0, 0), (0, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("BOX", (1, 0), (1, -1), 0.5, colors.HexColor("#99F6E4")),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(img_table)
        elif gradcam_b64 and "base64," in gradcam_b64:
            story.append(_b64_to_rl_image(gradcam_b64, width=3.2 * inch, height=2.4 * inch))

        if payload.get("raw_class"):
            story.append(Spacer(1, 4))
            story.append(
                Paragraph(
                    f"CNN Raw Class Output: <b>{str(payload['raw_class']).upper()}</b> "
                    f"(mapped to {prediction} for screening).",
                    styles["Normal"],
                )
            )

    # Questions to Discuss With Your Doctor
    story.append(Paragraph("Questions to Discuss With Your Doctor", section_style))
    questions = [
        "Based on my clinical exam and imaging, do you recommend follow-up diagnostic imaging (such as targeted ultrasound or mammography)?",
        "Is a tissue biopsy or fine-needle aspiration needed to confirm these screening findings?",
        "How do these measurements or scan patterns compare with my prior screening history?",
        "What is the appropriate timeline for my next routine or follow-up breast screening?",
    ]
    for q in questions:
        story.append(Paragraph(f"• {q}", styles["Normal"]))

    story.append(Spacer(1, 14))
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=8.5,
        textColor=colors.HexColor("#475569"),
    )
    story.append(
        Paragraph(
            "<b>MEDICAL DISCLAIMER:</b> BreastCare AI is an academic AI research prototype and clinical "
            "decision-support demonstration. It is NOT a clinically validated diagnostic system and does not "
            "replace a radiologist, physician, or biopsy. Predictions are model-generated statistical estimates "
            "and do not represent cancer staging or treatment recommendations.",
            disclaimer_style,
        )
    )

    doc.build(story)
    return buf.getvalue()
