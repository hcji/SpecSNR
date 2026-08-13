# -*- coding: utf-8 -*-
"""
make_supplementary_pdf.py
=========================
Merge all 8 supplementary figures into a single A4 PDF document.
Each figure occupies one A4 page, with its figure caption placed
directly below the image.

Output: supplementary/Supplementary_Figures.pdf
Captions: supplementary/supplementary_figure_captions.txt

Captions are written in English following the style of the manuscript
(Nature-style: "Supplementary Figure X | Title. A. ... B. ...").
"""

import os
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Frame

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PDF = os.path.join(SCRIPT_DIR, "Supplementary_Figures.pdf")
OUTPUT_TXT = os.path.join(SCRIPT_DIR, "supplementary_figure_captions.txt")

# ── A4 layout ──────────────────────────────────────────────────────────
PAGE_W, PAGE_H = A4                     # 595.27 x 841.89 pt
MARGIN = 1.6 * cm                       # left/right margin
MARGIN_TOP = 1.6 * cm
MARGIN_BOTTOM = 1.6 * cm
CAPTION_GAP = 0.45 * cm                 # space between image and caption

# ── Figure captions (English, matching the manuscript) ────────────────
CAPTIONS = {
    1: ("Supplementary Figure 1 | Overview of the spectral-matching benchmark "
        "pipeline and dataset statistics. a, Flow chart of the MassSpecGym "
        "data-processing and NIST23 spectral-matching pipeline, including "
        "InChIKey standardization, adduct and peak filtering, redundancy removal, "
        "query/library splitting, similarity scoring, candidate ranking and "
        "SpecSNR-based confidence evaluation. b, Number of spectra in the "
        "MassSpecGym query set and the preprocessed NIST23 library. c, Number of "
        "unique short InChIKeys. d, Precursor m/z distributions. e, "
        "Collision-energy distributions."),

    2: ("Supplementary Figure 2 | Impact of the precursor mass tolerance window "
        "on SpecSNR-based confidence estimation. For each precursor tolerance "
        "(rows: ±1 Da, ±5 Da and ±10 Da), the left panels show top-1 annotation "
        "accuracy across matching-score quantiles stratified by SpecSNR tertiles "
        "(high, mid, low), with per-tier counts and significance summaries; the "
        "right panels show ROC curves of logistic-regression confidence models "
        "based on the matching score alone or on the score plus SpecSNR, with "
        "ROC AUC, PR AUC, Brier score and log loss reported in the insets."),

    3: ("Supplementary Figure 3 | Per-metric annotation accuracy stratified by "
        "SpecSNR (±10 Da precursor tolerance). Each panel shows top-1 accuracy "
        "across matching-score quantiles stratified by SpecSNR tertiles (high, "
        "mid, low) for a different similarity metric: a, cosine; b, euclidean; "
        "c, manhattan; d, chebyshev; e, fidelity; f, jaccard. Shaded areas "
        "denote bootstrap 95% confidence intervals."),

    4: ("Supplementary Figure 4 | Confidence-model ROC analysis for each "
        "similarity metric (±10 Da precursor tolerance). For each metric "
        "(a, cosine; b, euclidean; c, manhattan; d, chebyshev; e, fidelity; "
        "f, jaccard), ROC curves compare logistic-regression confidence models "
        "based on the matching score alone with models incorporating SpecSNR; "
        "the insets report ROC AUC, PR AUC, Brier score and log loss for both "
        "models."),

    5: ("Supplementary Figure 5 | SpecSNR provides increasing confidence "
        "information as candidate pools become larger (MassSpecGym, ±5 Da). "
        "a, Top-1 annotation accuracy across candidate-count bins stratified by "
        "SpecSNR tertile. b, ΔAUC (score+SpecSNR minus score-only) across "
        "candidate-count bins for each similarity metric. c, ROC curves for "
        "small (100–500) versus large (2k+) candidate pools based on entropy "
        "similarity. d, ROC AUC of score-only and score+SpecSNR models across "
        "candidate-count bins."),

    6: ("Supplementary Figure 6 | Comparison of confidence metrics on in silico "
        "annotations (CASMI). a–c, ROC curves for the top-two score margin, "
        "SpecSNR with uniform background and SpecSNR with Tanimoto-weighted "
        "background, evaluated as single-feature logistic-regression confidence "
        "models for DeepMass (a), MetFrag (b) and SIRIUS (c). d, PR AUC of each "
        "confidence metric across the three annotation methods."),

    7: ("Supplementary Figure 7 | Tanimoto-weighted background improves the "
        "chemical interpretability of SpecSNR. a–c, Distributions of "
        "log10(1+SpecSNR) for incorrect top-1 annotations across bins of "
        "structural similarity (Tanimoto) between the predicted top-1 candidate "
        "and the true compound, comparing the Tanimoto-weighted (full) and "
        "uniform-background formulations for DeepMass (a), MetFrag (b) and "
        "SIRIUS (c). d, Spearman correlation between SpecSNR and the structural "
        "similarity of incorrect predictions for the full and uniform "
        "formulations across methods."),

    8: ("Supplementary Figure 8 | Representative pseudo-library annotations "
        "across diverse compound classes. For each compound class (lipids, "
        "peptides, flavonoids, nucleosides and carbohydrates), mirror spectra "
        "compare the GNPS pseudo-library spectrum (green) with the corresponding "
        "NIST23 reference spectrum (red), together with the annotated molecular "
        "structure and the entropy similarity, cosine similarity and SpecSNR "
        "values of each case."),
}


def main():
    # ── 1. Save captions as a plain-text file for easy reuse ──
    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        for i in range(1, 9):
            f.write(CAPTIONS[i] + "\n\n")
    print(f"Captions written → {OUTPUT_TXT}")

    # ── 2. Caption paragraph style (Nature-like) ──
    cap_style = ParagraphStyle(
        "Caption",
        fontName="Helvetica",
        fontSize=9,
        leading=11.6,
        alignment=TA_JUSTIFY,
        spaceBefore=0,
        spaceAfter=0,
    )

    # ── 3. Build one A4 page per figure ──
    c = canvas.Canvas(OUTPUT_PDF, pagesize=A4)
    avail_w = PAGE_W - 2 * MARGIN

    for i in range(1, 9):
        png_path = os.path.join(SCRIPT_DIR, f"plot_supp_fig_{i}.png")
        if not os.path.exists(png_path):
            print(f"  ! missing {png_path}, skipping")
            continue

        # Caption height from actual word-wrapped paragraph
        para = Paragraph(CAPTIONS[i], cap_style)
        cap_w, cap_h = para.wrap(avail_w, PAGE_H)

        # Image area = page minus margins minus caption block
        img_area_h = PAGE_H - MARGIN_TOP - MARGIN_BOTTOM - cap_h - CAPTION_GAP
        with Image.open(png_path) as im:
            pw, ph = im.size
        scale = min(avail_w / pw, img_area_h / ph)
        img_w, img_h = pw * scale, ph * scale

        # Vertically centre the (image + gap + caption) block on the page;
        # the caption sits immediately below the image.
        block_h = img_h + CAPTION_GAP + cap_h
        block_bottom = (PAGE_H - block_h) / 2
        img_x = (PAGE_W - img_w) / 2
        img_y = block_bottom + cap_h + CAPTION_GAP

        c.drawImage(png_path, img_x, img_y, img_w, img_h,
                    preserveAspectRatio=False, mask="auto")
        para.drawOn(c, MARGIN, block_bottom)   # caption right below the image

        # Page number
        c.setFont("Helvetica", 8)
        c.setFillColorRGB(0.45, 0.45, 0.45)
        c.drawCentredString(PAGE_W / 2, 0.55 * cm, f"{i}")

        c.showPage()
        print(f"  page {i}: image {img_w:.0f}×{img_h:.0f} pt, "
              f"caption {cap_h:.0f} pt")

    c.save()
    print(f"Done → {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
