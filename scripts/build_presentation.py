"""Build the MidTerm evaluation presentation from recorded submission results."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
SUB_DIR = ROOT / "submission"
RES_DIR = ROOT / "results" / "submission"
OUT_PPTX = SUB_DIR / "Leak_Localization_Presentation.pptx"

# Palette matching reports/Leak_Localization_Report.pdf
NAVY = RGBColor(0x10, 0x2D, 0x3B)
TEAL = RGBColor(0x12, 0x82, 0x77)
TEAL_SOFT = RGBColor(0xE8, 0xF4, 0xF3)
CORAL = RGBColor(0xDB, 0x6D, 0x47)
CORAL_SOFT = RGBColor(0xFD, 0xF0, 0xEB)
SLATE = RGBColor(0x46, 0x61, 0x6F)
MUTED = RGBColor(0x5A, 0x72, 0x7F)
CARD_BG = RGBColor(0xF4, 0xF8, 0xFA)
BORDER = RGBColor(0xCF, 0xDF, 0xE6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PIPE_BLUE = RGBColor(0x5F, 0x87, 0x95)

FONT = "Arial"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def load_data() -> dict:
    summary = json.loads((RES_DIR / "summary.json").read_text(encoding="utf-8"))
    example_meta = json.loads((RES_DIR / "example_metadata.json").read_text(encoding="utf-8"))

    def read_single_csv(path: Path) -> dict[str, float]:
        with path.open(encoding="utf-8") as fh:
            row = next(csv.DictReader(fh))
        return {k: float(v) for k, v in row.items()}

    demo_cc = read_single_csv(RES_DIR / "demo_cc.csv")
    demo_deep = read_single_csv(RES_DIR / "demo_deep_gcc.csv")

    snr_bins: dict[str, dict[str, float]] = {}
    with (RES_DIR / "snr_bins.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = f"{row['method']}:{row['snr_low']}..{row['snr_high']}"
            snr_bins[key] = float(row["median_m"])

    return {
        "summary": summary,
        "example_meta": example_meta,
        "demo_cc": demo_cc,
        "demo_deep": demo_deep,
        "snr_bins": snr_bins,
    }


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill: RGBColor | None = None,
    border: RGBColor | None = None,
    border_pt: float = 1.0,
    shape_type=MSO_SHAPE.ROUNDED_RECTANGLE,
):
    shape = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if shape_type == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            shape.adjustments[0] = 0.06
        except Exception:
            pass
    if fill is not None:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    else:
        shape.fill.background()
    if border is not None:
        shape.line.color.rgb = border
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    return shape


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    size: int = 18,
    color: RGBColor = NAVY,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]] | list[str],
    size: int = 18,
    color: RGBColor = NAVY,
    space_after: int = 8,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)

    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15
        if isinstance(item, tuple):
            lead, rest = item
            r0 = p.add_run()
            r0.text = "• " + lead + " "
            r0.font.name = FONT
            r0.font.size = Pt(size)
            r0.font.bold = True
            r0.font.color.rgb = TEAL

            r1 = p.add_run()
            r1.text = rest
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = False
            r1.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = "• " + item
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.color.rgb = color
    return tb


def add_header(slide, section: str, title: str, subtitle: str = ""):
    # Top accent bar
    add_rect(slide, 0, 0, 13.333, 0.08, fill=TEAL, shape_type=MSO_SHAPE.RECTANGLE)
    add_textbox(slide, 0.65, 0.22, 11.8, 0.30, section.upper(), size=12, color=TEAL, bold=True)
    add_textbox(slide, 0.65, 0.48, 12.0, 0.55, title, size=26, color=NAVY, bold=True)
    if subtitle:
        add_textbox(slide, 0.65, 1.02, 12.0, 0.38, subtitle, size=16, color=SLATE)
    add_rect(slide, 0.65, 1.44, 12.03, 0.02, fill=BORDER, shape_type=MSO_SHAPE.RECTANGLE)


def add_footer(slide, slide_num: int, total: int, source: str, notes: str):
    add_rect(slide, 0.65, 6.94, 12.03, 0.015, fill=BORDER, shape_type=MSO_SHAPE.RECTANGLE)
    add_textbox(slide, 0.65, 6.98, 10.8, 0.35, source, size=10, color=MUTED)
    add_textbox(
        slide, 11.6, 6.98, 1.08, 0.35, f"{slide_num} / {total}", size=10, color=MUTED, bold=True, align=PP_ALIGN.RIGHT
    )
    slide.notes_slide.notes_text_frame.text = notes


def add_card(slide, left: float, top: float, width: float, height: float, title: str, accent: RGBColor = TEAL, bg: RGBColor = CARD_BG):
    add_rect(slide, left, top, width, height, fill=bg, border=BORDER, border_pt=1.0)
    add_rect(slide, left, top, width, 0.07, fill=accent, shape_type=MSO_SHAPE.RECTANGLE)
    add_textbox(slide, left + 0.16, top + 0.14, width - 0.32, 0.38, title, size=18, color=accent, bold=True)


def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float):
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    w = max_w
    h = w / aspect
    if h > max_h:
        h = max_h
        w = h * aspect
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def style_table(table, col_widths: list[float], headers: list[str], rows: list[list[str]], highlight_row: int | None = None, font_size: int = 16):
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)

    for c, h in enumerate(headers):
        cell = table.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.RIGHT
        r = p.add_run()
        r.text = h
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows, start=1):
        is_hl = highlight_row is not None and r_idx == highlight_row
        bg = TEAL_SOFT if is_hl else (WHITE if r_idx % 2 == 1 else CARD_BG)
        for c, val in enumerate(row):
            cell = table.cell(r_idx, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.RIGHT
            run = p.add_run()
            run.text = val
            run.font.name = FONT
            run.font.size = Pt(font_size)
            run.font.bold = is_hl or (c == 0)
            run.font.color.rgb = TEAL if (is_hl and c == 0) else NAVY


def build_presentation(data: dict) -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    S = data["summary"]
    meta = data["example_meta"]
    demo_cc = data["demo_cc"]
    demo_deep = data["demo_deep"]
    snr_bins = data["snr_bins"]
    metrics = S["metrics"]
    nom = S["nominal_wave_speed_metrics"]
    lat = S["latency"]
    total_slides = 12

    # ------------------------------------------------------------------
    # Slide 1: Title
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    add_rect(s1, 0, 0, 13.333, 7.5, fill=NAVY, shape_type=MSO_SHAPE.RECTANGLE)
    add_rect(s1, 0, 0, 0.28, 7.5, fill=TEAL, shape_type=MSO_SHAPE.RECTANGLE)
    add_rect(s1, 0.28, 5.25, 13.053, 0.04, fill=CORAL, shape_type=MSO_SHAPE.RECTANGLE)

    add_textbox(s1, 0.95, 0.95, 11.4, 0.45, "MIDTERM EVALUATION  •  AI COURSE PROJECT", size=16, color=TEAL_SOFT, bold=True)
    add_textbox(
        s1,
        0.95,
        1.55,
        11.4,
        1.65,
        "Leak Localization with Hydrophone Pairs\nClassical GCC Baselines & Deep-GCC",
        size=38,
        color=WHITE,
        bold=True,
    )
    add_textbox(
        s1,
        0.95,
        3.55,
        11.4,
        0.9,
        "Estimating water pipe leak positions from acoustic Time Difference of Arrival (TDOA)\n"
        "using reproducible pipe-acoustics simulation, classical correlation, and a 1-D CNN.",
        size=20,
        color=RGBColor(0xC9, 0xDC, 0xE3),
    )

    add_textbox(
        s1,
        0.95,
        5.55,
        7.5,
        1.25,
        "Author: Alykulov Alydin (Group COMSE-23)\nInstructor: Dr. Tauheed Khan  |  Course: AI\nDate: 8 December 2026",
        size=18,
        color=WHITE,
    )
    add_textbox(
        s1,
        7.85,
        5.55,
        4.85,
        1.25,
        f"Scope: Synthetic simulation + WAV demo\nSeed: {S['seed']}  |  Test pairs: {metrics['cc']['n']}\nRepo: github.com/alydinus/leak-localization",
        size=15,
        color=TEAL_SOFT,
        align=PP_ALIGN.RIGHT,
    )
    s1.notes_slide.notes_text_frame.text = (
        "Introduce the project: localizing water pipe leaks using pairs of hydrophones, comparing classical "
        "Generalized Cross-Correlation (CC, PHAT, SCOT) against a lightweight Deep-GCC neural network."
    )

    # ------------------------------------------------------------------
    # Slide 2: Introduction
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_header(
        s2,
        "1. Introduction",
        "Problem, Objectives & Project Scope",
        "Acoustic Time Difference of Arrival (TDOA) enables non-invasive leak pinpointing along pressurized water pipes.",
    )
    add_card(s2, 0.65, 1.72, 3.82, 4.98, "Problem Motivation", accent=CORAL)
    add_bullets(
        s2,
        0.82,
        2.26,
        3.48,
        4.30,
        [
            ("Water loss:", "Buried pipe leaks waste treated water and damage surrounding infrastructure."),
            ("Acoustics:", "Pressurized leaks emit broadband noise that travels in both directions."),
            ("Challenge:", "Low SNR, reflections, attenuation, and clock/gain mismatch distort delay peaks."),
        ],
        size=16,
        space_after=10,
    )

    add_card(s2, 4.75, 1.72, 3.82, 4.98, "Project Objectives", accent=TEAL)
    add_bullets(
        s2,
        4.92,
        2.26,
        3.48,
        4.30,
        [
            ("Target:", "Locate leaks within 1.0 m using two synchronized hydrophones."),
            ("Baselines:", "Implement and benchmark CC, PHAT, and SCOT estimators."),
            ("Neural TDOA:", "Train Deep-GCC under realistic acoustic perturbations."),
            ("Reproducibility:", "Deliver offline scripts, tests, and a stereo-WAV CLI demo."),
        ],
        size=16,
        space_after=8,
    )

    add_card(s2, 8.85, 1.72, 3.83, 4.98, "Scope & Boundaries", accent=NAVY, bg=TEAL_SOFT)
    add_bullets(
        s2,
        9.02,
        2.26,
        3.48,
        4.30,
        [
            ("Included:", "Pipe-acoustics simulator, classical + neural TDOA, 600-pair test, WAV CLI."),
            ("Assumptions:", "Single stationary leak is assumed present; known calibrated speed c."),
            ("Out of scope:", "Not a leak-presence detector, field hardware, or MCU firmware yet."),
        ],
        size=16,
        space_after=10,
    )
    add_footer(
        s2,
        2,
        total_slides,
        "Source: Project specification, README.md, and configs/submission.yaml.",
        "Highlight the clear scope boundary: the system estimates leak location conditional on an assumed leak.",
    )

    # ------------------------------------------------------------------
    # Slide 3: System Model (Pipe Geometry & Equations)
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_header(
        s3,
        "2. System Model",
        "Pipe Geometry & TDOA Localization Physics",
        "Delay τ = t₂ − t₁ maps linearly to leak position x along a pipe span of length D.",
    )

    # Pipe diagram canvas
    add_rect(s3, 0.65, 1.72, 12.03, 2.75, fill=CARD_BG, border=BORDER)
    # Pipe cylinder
    add_rect(s3, 1.45, 2.72, 10.4, 0.30, fill=PIPE_BLUE, shape_type=MSO_SHAPE.RECTANGLE)
    # Sensor 1
    add_rect(s3, 1.32, 2.52, 0.34, 0.70, fill=TEAL, border=NAVY, border_pt=1.5, shape_type=MSO_SHAPE.OVAL)
    add_textbox(s3, 0.85, 1.92, 2.1, 0.55, "Hydrophone 1\nx = 0", size=17, color=TEAL, bold=True, align=PP_ALIGN.CENTER)
    # Leak
    add_rect(s3, 4.75, 2.50, 0.38, 0.74, fill=CORAL, border=NAVY, border_pt=1.5, shape_type=MSO_SHAPE.OVAL)
    add_textbox(s3, 4.00, 1.92, 1.9, 0.55, "Leak Source\nx ∈ (0, D)", size=17, color=CORAL, bold=True, align=PP_ALIGN.CENTER)
    # Sensor 2
    add_rect(s3, 11.65, 2.52, 0.34, 0.70, fill=TEAL, border=NAVY, border_pt=1.5, shape_type=MSO_SHAPE.OVAL)
    add_textbox(s3, 10.65, 1.92, 2.0, 0.55, "Hydrophone 2\nx = D", size=17, color=TEAL, bold=True, align=PP_ALIGN.CENTER)

    # Travel paths & labels
    add_rect(s3, 1.68, 3.22, 3.05, 0.05, fill=TEAL, shape_type=MSO_SHAPE.RECTANGLE)
    add_textbox(s3, 1.70, 3.30, 3.0, 0.40, "t₁ = x / c", size=18, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_rect(s3, 5.15, 3.22, 6.48, 0.05, fill=CORAL, shape_type=MSO_SHAPE.RECTANGLE)
    add_textbox(s3, 6.80, 3.30, 3.3, 0.40, "t₂ = (D − x) / c", size=18, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(
        s3,
        1.45,
        3.82,
        10.4,
        0.45,
        "Sensor spacing D ∈ [10 m, 60 m]   |   Physical delay bound: |τ| ≤ D / c   |   Output clipped to [0, D]",
        size=16,
        color=SLATE,
        align=PP_ALIGN.CENTER,
    )

    # Equations & wave speed cards
    add_card(s3, 0.65, 4.70, 5.85, 1.95, "Core TDOA Equations", accent=TEAL, bg=TEAL_SOFT)
    add_textbox(
        s3,
        0.85,
        5.25,
        5.45,
        1.25,
        "τ  =  t₂ − t₁  =  (D − 2x) / c\nx̂  =  (D − c · τ̂) / 2\nPositive τ  ⇒  leak is closer to Hydrophone 1",
        size=19,
        color=NAVY,
        bold=True,
    )

    add_card(s3, 6.83, 4.70, 5.85, 1.95, "Effective Pipe Wave Speed c", accent=NAVY)
    add_bullets(
        s3,
        7.00,
        5.22,
        5.50,
        1.30,
        [
            ("Plastic pipes (PVC, PE):", "Lower wave speed (~350–500 m/s), steeper attenuation."),
            ("Metallic pipes (cast/ductile iron, steel):", "Higher c (~1,100–1,400 m/s), stronger reflections."),
        ],
        size=17,
        space_after=8,
    )
    add_footer(
        s3,
        3,
        total_slides,
        "Source: src/leakloc/physics.py and submission/Leak_Localization_Report.pdf.",
        "Explain the linear mapping between TDOA and distance, and why accurate wave speed c matters.",
    )

    # ------------------------------------------------------------------
    # Slide 4: Methodology - Classical Signal & GCC Pipeline
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    add_header(
        s4,
        "3. Methodology — Classical Signal Processing",
        "Band-Pass Filtering & Generalized Cross-Correlation (GCC)",
        "Each 0.512 s stereo window is filtered, correlated in the frequency domain, masked by |τ| ≤ D/c, and interpolated.",
    )

    stages = [
        ("1. Windowing", "8,000 Hz stereo\n4,096 samples\n(0.512 s)\nHann taper", NAVY),
        ("2. Band-Pass", "4th-order\nButterworth\n100–2,000 Hz\nzero-phase", TEAL),
        ("3. Cross-Spec.", "Cross-spectrum\nG₁₂(f) with\nCC / PHAT / SCOT\nweighting", TEAL),
        ("4. Lag Search", "Inverse FFT\nMask |τ| ≤ D/c\nParabolic peak\nsub-sample τ̂", CORAL),
        ("5. Position", "x̂ = (D − c·τ̂)/2\nClipped to [0, D]\n~0.6 ms / window", NAVY),
    ]
    x_pos = 0.65
    box_w = 2.18
    gap = 0.28
    for idx, (st_title, st_body, col) in enumerate(stages):
        add_card(s4, x_pos, 1.78, box_w, 2.35, st_title, accent=col)
        add_textbox(s4, x_pos + 0.14, 2.34, box_w - 0.28, 1.65, st_body, size=16, color=NAVY)
        if idx < len(stages) - 1:
            add_textbox(s4, x_pos + box_w, 2.68, gap, 0.50, "→", size=24, color=TEAL, bold=True, align=PP_ALIGN.CENTER)
        x_pos += box_w + gap

    # Three estimator cards
    estimators = [
        (
            "CC (Unwhitened)",
            "ψ(f) = 1. Preserves high-SNR spectral bands; robust when high frequencies are strongly attenuated.",
            TEAL,
        ),
        (
            "PHAT (Phase Transform)",
            "ψ(f) = 1 / |G₁₂(f)|. Sharpens peaks in ideal conditions, but amplifies low-SNR frequency bins.",
            CORAL,
        ),
        (
            "SCOT (Coherence)",
            "ψ(f) = 1 / √(G₁₁(f)·G₂₂(f)). Balances whitening by normalizing against each channel's auto-spectrum.",
            NAVY,
        ),
    ]
    for i, (etitle, ebody, ecol) in enumerate(estimators):
        left = 0.65 + i * 4.10
        add_card(s4, left, 4.42, 3.83, 2.20, etitle, accent=ecol)
        add_textbox(s4, left + 0.16, 4.98, 3.51, 1.50, ebody, size=18, color=NAVY)

    add_footer(
        s4,
        4,
        total_slides,
        "Source: src/leakloc/tdoa/gcc.py, src/leakloc/tdoa/baseline.py, Knapp & Carter (1976).",
        "Walk through the 5-stage classical pipeline and contrast unwhitened CC vs. whitened PHAT and SCOT.",
    )

    # ------------------------------------------------------------------
    # Slide 5: Methodology - Deep-GCC Neural Model
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    add_header(
        s5,
        "3. Methodology — Neural Network",
        "Deep-GCC Architecture, Physics Priors & Training",
        f"Lightweight shift-equivariant 1-D CNN ({S['parameter_count']:,} parameters) combining learned filtering with correlation priors.",
    )

    add_card(s5, 0.65, 1.72, 5.95, 4.98, "Model Architecture (Deep-GCC)", accent=TEAL)
    add_bullets(
        s5,
        0.82,
        2.26,
        5.60,
        4.30,
        [
            ("Shared Encoder:", "Per-channel 1-D conv (2 ch, kernel 15) keeps shift equivariance."),
            ("Spectral Masks:", "2 learned frequency masks (hidden 16, stride 8) damp noisy bands."),
            ("Correlation Prior:", "Combines neural maps with classical CC and coherence maps."),
            ("Lag-Map Refiner:", "3 conv blocks (hidden 16, kernel 7) + physical mask |τ| ≤ D/c."),
            ("Dual Readout:", "Soft readout for training; parabolic peak at inference."),
        ],
        size=16,
        space_after=8,
    )

    add_card(s5, 6.85, 1.72, 5.83, 4.98, "Training Protocol & Augmentations", accent=NAVY, bg=TEAL_SOFT)
    dg = S["config"]["deep_gcc"]
    add_bullets(
        s5,
        7.02,
        2.26,
        5.48,
        4.30,
        [
            ("Training budget:", f"{dg['epochs']} epochs on {S['config']['synthetic']['n_train']:,} synthetic pairs, batch {dg['batch_size']}, LR {dg['lr']}."),
            ("Loss function:", f"Cross-entropy over soft lag distribution + Huber delay loss (δ = {dg['huber_delta_ms']} ms)."),
            ("Augmentations:", f"Channel swap ({dg['swap_prob']}), coherence drop ({dg['coherence_drop_prob']}), interferer ({dg['interferer_prob']}), gain jitter (±{dg['gain_jitter_db']} dB)."),
            ("Model selection:", f"Selected on validation set only (Epoch {S['best_epoch']} selected); zero test leakage."),
        ],
        size=16,
        space_after=9,
    )
    add_footer(
        s5,
        5,
        total_slides,
        "Source: src/leakloc/models/deep_gcc.py, train.py, configs/submission.yaml, Berg et al. (2022).",
        "Note that Deep-GCC has only 6,297 parameters and embeds the physical |tau| <= D/c delay constraint.",
    )

    # ------------------------------------------------------------------
    # Slide 6: Simulator & Dataset
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    add_header(
        s6,
        "4. Simulation & Data",
        "Pipe-Acoustics Simulator & Experimental Setup",
        "Offline reproducible dataset generated from seed 42 across five pipe materials and realistic perturbations.",
    )

    tbl_shape = s6.shapes.add_table(8, 2, Inches(0.65), Inches(1.75), Inches(5.60), Inches(4.85))
    style_table(
        tbl_shape.table,
        [2.20, 3.40],
        ["Simulator Setting", "Value"],
        [
            ["Sampling / Window", "8,000 Hz / 4,096 samples (0.512 s)"],
            ["Analysis Band", "100 – 2,000 Hz"],
            ["Spacing / Leak Pos.", "10 – 60 m / 5% – 95% of D"],
            ["Pipe Materials", "PVC, PE, Cast Iron, Ductile Iron, Steel"],
            ["Noise & SNR", "White / Pink noise, −10 to +20 dB"],
            ["Perturbations", "Reflections, wall var., gain & clock offset"],
            ["Split (Seed 42)", "1,500 train / 300 val / 600 test pairs"],
        ],
        font_size=15,
    )

    add_card(s6, 6.45, 1.75, 6.23, 4.85, "Example Simulated Pair & GCC Output", accent=TEAL, bg=WHITE)
    add_picture_fit(s6, RES_DIR / "figures" / "signals.png", 6.55, 2.28, 6.03, 3.80)
    add_textbox(
        s6,
        6.60,
        6.10,
        5.93,
        0.42,
        f"Sample example_pair.wav: D = {meta['spacing']:.2f} m, {meta['material']}, SNR = {meta['snr_db']:.2f} dB, x = {meta['x_leak']:.2f} m",
        size=13,
        color=SLATE,
        align=PP_ALIGN.CENTER,
    )
    add_footer(
        s6,
        6,
        total_slides,
        "Source: src/leakloc/sim/simulator.py, results/submission/figures/signals.png, Gao et al. (2004).",
        "Explain how the simulator models direct and first-order reflected acoustic paths with material attenuation.",
    )

    # ------------------------------------------------------------------
    # Slide 7: Results - Accuracy Comparison & CDF
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_header(
        s7,
        "5. Results & Discussion",
        "Localization Accuracy on Synthetic Test Set (N = 600)",
        "Calibrated wave speed c; Deep-GCC evaluated at validation-selected Epoch 1.",
    )

    tbl7 = s7.shapes.add_table(5, 5, Inches(0.65), Inches(1.75), Inches(6.05), Inches(3.20))
    rows7 = []
    for key, label in [("cc", "CC"), ("deep_gcc", "Deep-GCC"), ("scot", "SCOT"), ("phat", "PHAT")]:
        m = metrics[key]
        rows7.append(
            [
                label,
                f"{m['median_m']:.4f}",
                f"{m['p90_m']:.3f}",
                f"{m['mean_m']:.3f}",
                f"{100.0 * m['within_1m']:.1f}%",
            ]
        )
    style_table(
        tbl7.table,
        [1.35, 1.25, 1.10, 1.10, 1.25],
        ["Method", "Median (m)", "p90 (m)", "Mean (m)", "≤ 1.0 m"],
        rows7,
        highlight_row=1,
        font_size=16,
    )

    add_card(s7, 0.65, 5.15, 6.05, 1.50, "Key Findings (Test Set)", accent=TEAL, bg=TEAL_SOFT)
    add_bullets(
        s7,
        0.80,
        5.62,
        5.75,
        0.95,
        [
            ("CC is strongest:", f"{100*metrics['cc']['within_1m']:.1f}% within 1 m (p90 = {metrics['cc']['p90_m']:.3f} m)."),
            ("Deep-GCC beats PHAT/SCOT:", f"{100*metrics['deep_gcc']['within_1m']:.1f}% vs. {100*metrics['scot']['within_1m']:.1f}% (SCOT) & {100*metrics['phat']['within_1m']:.1f}% (PHAT)."),
        ],
        size=16,
        space_after=4,
    )

    add_card(s7, 6.88, 1.75, 5.80, 4.90, "Cumulative Error Distribution (CDF)", accent=NAVY, bg=WHITE)
    add_picture_fit(s7, RES_DIR / "figures" / "error_cdf.png", 6.98, 2.30, 5.60, 4.20)
    add_footer(
        s7,
        7,
        total_slides,
        "Source: results/submission/summary.json and results/submission/figures/error_cdf.png.",
        "Highlight that CC leads overall, while Deep-GCC substantially closes the tail error compared to PHAT and SCOT.",
    )

    # ------------------------------------------------------------------
    # Slide 8: Results - SNR & Speed Sensitivity
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    add_header(
        s8,
        "5. Results & Discussion",
        "SNR Robustness, Pipe Material & Wave-Speed Sensitivity",
        "Why unwhitened CC and Deep-GCC outperform whitened baselines under attenuation and low SNR.",
    )

    add_card(s8, 0.65, 1.75, 6.75, 4.88, "Median Error Across SNR Bins (−10 to +20 dB)", accent=TEAL, bg=WHITE)
    add_picture_fit(s8, RES_DIR / "figures" / "error_by_snr.png", 0.78, 2.30, 6.50, 4.18)

    add_card(s8, 7.60, 1.72, 5.08, 1.56, "1. Low-SNR Behavior (−10 to −5 dB)", accent=CORAL)
    add_textbox(
        s8,
        7.76,
        2.22,
        4.76,
        0.96,
        f"Median error: CC {snr_bins['cc:-10..-5.0']:.3f} m, Deep-GCC {snr_bins['deep_gcc:-10..-5.0']:.3f} m\n"
        f"SCOT {snr_bins['scot:-10..-5.0']:.3f} m | PHAT {snr_bins['phat:-10..-5.0']:.3f} m",
        size=15,
        color=NAVY,
    )

    add_card(s8, 7.60, 3.42, 5.08, 1.56, "2. Plastic Pipe Attenuation (PE)", accent=TEAL)
    pe_cc = 100 * S["by_material"]["cc"]["pe"]["within_1m"]
    pe_dg = 100 * S["by_material"]["deep_gcc"]["pe"]["within_1m"]
    pe_ph = 100 * S["by_material"]["phat"]["pe"]["within_1m"]
    add_textbox(
        s8,
        7.76,
        3.92,
        4.76,
        0.96,
        f"Within 1 m on PE: CC {pe_cc:.1f}% | Deep-GCC {pe_dg:.1f}% vs. PHAT {pe_ph:.1f}%.\n"
        "High-frequency attenuation hurts whitening.",
        size=15,
        color=NAVY,
    )

    add_card(s8, 7.60, 5.12, 5.08, 1.56, "3. Nominal Wave-Speed Sensitivity", accent=NAVY, bg=TEAL_SOFT)
    add_textbox(
        s8,
        7.76,
        5.62,
        4.76,
        0.96,
        f"With nominal c, CC median shifts {metrics['cc']['median_m']:.4f} → {nom['cc']['median_m']:.3f} m\n"
        f"({100*nom['cc']['within_1m']:.1f}% ≤ 1 m). Field use needs calibrated c.",
        size=15,
        color=NAVY,
    )
    add_footer(
        s8,
        8,
        total_slides,
        "Source: results/submission/snr_bins.csv, summary.json, figures/error_by_snr.png.",
        "Discuss how noise amplification in PHAT/SCOT causes failures at low SNR and on PE pipes, and note wave-speed sensitivity.",
    )

    # ------------------------------------------------------------------
    # Slide 9: Real-Time Application & Demo
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_header(
        s9,
        "6. Real-Time Application",
        "Streaming Deployment Concept, Measured Latency & WAV Demo",
        "Sub-10 ms per-window inference easily satisfies 256 ms streaming hop intervals on CPU.",
    )

    rt_steps = [
        ("Hydrophones", "2 sensors D m apart\non pipe / hydrant", NAVY),
        ("8 kHz ADC", "Synchronized\nstereo sampling", TEAL),
        ("Sliding Buffer", "0.512 s window\n0.256 s hop", TEAL),
        ("TDOA Engine", "Band-pass +\nCC / Deep-GCC", CORAL),
        ("Alert & GIS", "x̂ = (D−cτ)/2\nDispatch crew", NAVY),
    ]
    rx = 0.65
    rw = 2.18
    rgap = 0.28
    for idx, (rt_t, rt_b, col) in enumerate(rt_steps):
        add_card(s9, rx, 1.72, rw, 1.55, rt_t, accent=col)
        add_textbox(s9, rx + 0.12, 2.26, rw - 0.24, 0.90, rt_b, size=15, color=NAVY)
        if idx < len(rt_steps) - 1:
            add_textbox(s9, rx + rw, 2.25, rgap, 0.45, "→", size=22, color=TEAL, bold=True, align=PP_ALIGN.CENTER)
        rx += rw + rgap

    add_card(s9, 0.65, 3.55, 5.85, 3.12, "CPU Latency (50 Repeats / Window)", accent=TEAL)
    tbl9 = s9.shapes.add_table(5, 3, Inches(0.85), Inches(4.14), Inches(5.45), Inches(1.88))
    style_table(
        tbl9.table,
        [1.85, 1.80, 1.80],
        ["Method", "Median (ms)", "p95 (ms)"],
        [
            ["CC", f"{lat['cc']['median_ms']:.2f}", f"{lat['cc']['p95_ms']:.2f}"],
            ["PHAT", f"{lat['phat']['median_ms']:.2f}", f"{lat['phat']['p95_ms']:.2f}"],
            ["SCOT", f"{lat['scot']['median_ms']:.2f}", f"{lat['scot']['p95_ms']:.2f}"],
            ["Deep-GCC", f"{lat['deep_gcc']['median_ms']:.2f}", f"{lat['deep_gcc']['p95_ms']:.2f}"],
        ],
        highlight_row=1,
        font_size=15,
    )
    add_textbox(
        s9,
        0.85,
        6.16,
        5.45,
        0.40,
        "256 ms hop budget: CC uses <0.3%, Deep-GCC uses ~3.0% on CPU.",
        size=14,
        color=TEAL,
        bold=True,
    )

    add_card(s9, 6.78, 3.55, 5.90, 3.08, "Verified Stereo-WAV CLI & Use Cases", accent=NAVY, bg=TEAL_SOFT)
    add_bullets(
        s9,
        6.95,
        4.10,
        5.55,
        2.42,
        [
            ("CLI Demo:", "python scripts/localize_wav.py pair.wav --spacing 30 --speed 470 --method cc"),
            ("Demo Output:", f"Truth {meta['x_leak']:.3f} m → CC {demo_cc['position_m']:.3f} m | Deep-GCC {demo_deep['position_m']:.3f} m."),
            ("Municipal Use:", "Continuous acoustic monitoring, night-flow district alerts, targeted excavation."),
        ],
        size=16,
        space_after=10,
    )
    add_footer(
        s9,
        9,
        total_slides,
        "Source: results/submission/summary.json, scripts/demo.py, scripts/localize_wav.py.",
        "Connect the latency numbers to real-time feasibility: 0.58 ms (CC) and 7.66 ms (Deep-GCC) fit well inside a 256 ms hop.",
    )

    # ------------------------------------------------------------------
    # Slide 10: Project Progress
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_header(
        s10,
        "7. Project Progress",
        "Development Timeline & Milestone Status",
        "Tracked across Weeks 1–7 in Git plus the reproducible MidTerm submission package.",
    )

    tbl10 = s10.shapes.add_table(7, 3, Inches(0.65), Inches(1.75), Inches(7.70), Inches(4.85))
    style_table(
        tbl10.table,
        [1.55, 4.90, 1.25],
        ["Stage", "Deliverable & Technical Scope", "Status"],
        [
            ["Week 1", "Repo skeleton, environment, literature review", "Done"],
            ["Week 2 (M1)", "Data catalog, topology×leak group split, EDA, proposal", "Done"],
            ["Week 3", "Pipe-acoustics simulator & spectral/reflection validation", "Done"],
            ["Weeks 4–5 (M2)", "Classical CC/PHAT/SCOT baselines & baseline report", "Done"],
            ["Weeks 6–7 (M3)", "Deep-GCC model, augmentations & training pipeline", "Done"],
            ["Submission", "Reproducible runner, 43 tests, WAV demo, report & slides", "Done"],
        ],
        highlight_row=6,
        font_size=15,
    )

    add_card(s10, 8.60, 1.75, 4.08, 4.85, "Next Phase (Post-MidTerm)", accent=CORAL, bg=CORAL_SOFT)
    add_bullets(
        s10,
        8.76,
        2.32,
        3.75,
        4.10,
        [
            ("Real-data validation:", "Re-run and audit on external Aghashahi hydrophone recordings."),
            ("Leak detection:", "Add leak/no-leak classifier before localization."),
            ("Edge deployment:", "INT8 quantization & latency profiling on target MCU."),
            ("Field testing:", "Multi-seed uncertainty & calibrated wave-speed estimation."),
        ],
        size=17,
        space_after=12,
    )
    add_footer(
        s10,
        10,
        total_slides,
        "Source: Git commit history (41a8ffa..0fa5c35) and final submission artifacts.",
        "Show clear progress from foundation to working Deep-GCC and transparent remaining validation steps.",
    )

    # ------------------------------------------------------------------
    # Slide 11: Conclusion & Future Work
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    add_header(
        s11,
        "8. Conclusion",
        "Summary of Findings & Key Limitations",
        "A fully reproducible acoustic localization baseline with transparent evaluation boundaries.",
    )

    add_card(s11, 0.65, 1.78, 5.85, 4.85, "Key Conclusions", accent=TEAL, bg=TEAL_SOFT)
    add_bullets(
        s11,
        0.82,
        2.35,
        5.50,
        4.10,
        [
            ("Reproducible software:", "43/43 tests pass; offline simulation, training, report, and slides rebuild from seed 42."),
            ("Baseline strength:", f"Classical CC achieves {metrics['cc']['median_m']:.4f} m median error and {100*metrics['cc']['within_1m']:.1f}% ≤ 1 m."),
            ("Deep-GCC value:", f"6,297-param CNN reaches {100*metrics['deep_gcc']['within_1m']:.1f}% ≤ 1 m, outperforming PHAT and SCOT."),
            ("Real-time ready:", f"CC ({lat['cc']['median_ms']:.2f} ms) and Deep-GCC ({lat['deep_gcc']['median_ms']:.2f} ms) run cleanly on CPU."),
        ],
        size=18,
        space_after=12,
    )

    add_card(s11, 6.83, 1.78, 5.85, 4.85, "Limitations & Future Improvements", accent=CORAL)
    add_bullets(
        s11,
        7.00,
        2.35,
        5.50,
        4.10,
        [
            ("Simulation gap:", "Current metrics are synthetic-only; physical testbed validation is required."),
            ("Single source assumption:", "Assumes one stationary leak and no simultaneous multi-leak interference."),
            ("Wave-speed dependency:", "Errors in pipe material speed c shift position estimates linearly."),
            ("Future improvements:", "Joint leak detection + TDOA, multi-seed CIs, and MCU deployment."),
        ],
        size=18,
        space_after=12,
    )
    add_footer(
        s11,
        11,
        total_slides,
        "Source: submission/Leak_Localization_Report.pdf and results/submission/summary.json.",
        "Summarize honestly: CC is currently best on synthetic data; Deep-GCC beats whitened methods; field validation is next.",
    )

    # ------------------------------------------------------------------
    # Slide 12: References
    # ------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    add_header(
        s12,
        "9. References",
        "Literature, Dataset & Codebase Sources",
        "External references verified as part of the submission package.",
    )

    refs = [
        "[1] C. H. Knapp & G. C. Carter (1976). The generalized correlation method for estimation of time delay. IEEE Trans. ASSP, 24(4), 320–327.  doi:10.1109/TASSP.1976.1162830",
        "[2] Y. Gao, M. J. Brennan, P. F. Joseph, J. M. Muggleton & O. Hunaidi (2004). A model of the correlation function of leak noise in buried plastic pipes. J. Sound & Vibration, 277(1–2), 133–148.",
        "[3] A. Berg, M. O'Connor, K. Astrom & M. Oskarsson (2022). Extending GCC-PHAT using Shift Equivariant Neural Networks. Interspeech 2022, 1791–1795.  arXiv:2208.04654",
        "[4] M. Aghashahi, L. Sela & M. K. Banks (2023). Benchmarking dataset for leak detection and localization in water distribution systems. Data in Brief, 48, 109148.",
        "[5] M. Aghashahi, L. Sela & M. K. Banks (2022). Dataset of Leak Simulations in Experimental Testbed Water Distribution System. Mendeley Data v1 (CC BY 4.0): data.mendeley.com/datasets/tbrnp6vrnj/1",
        "[6] A. Alykulov (2026). leak-localization source repository (starting rev 0fa5c35 + reproducible submission pipeline): github.com/alydinus/leak-localization",
    ]
    add_card(s12, 0.65, 1.75, 12.03, 4.90, "Cited Works & Artifacts", accent=NAVY, bg=CARD_BG)
    tb = s12.shapes.add_textbox(Inches(0.85), Inches(2.28), Inches(11.63), Inches(4.25))
    tf = tb.text_frame
    tf.word_wrap = True
    for idx, ref in enumerate(refs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        p.line_spacing = 1.15
        r = p.add_run()
        r.text = ref
        r.font.name = FONT
        r.font.size = Pt(15)
        r.font.color.rgb = NAVY

    add_footer(
        s12,
        12,
        total_slides,
        "All figures and numerical tables are original outputs of scripts/run_submission.py.",
        "Closing slide with all six references matching the written report.",
    )

    return prs


def main() -> None:
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    prs = build_presentation(data)
    prs.save(str(OUT_PPTX))
    print(f"Saved {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
