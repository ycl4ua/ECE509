"""Build the ECE 509 seminar PPTX in the paper-seminar template style."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
SLIDES = ROOT / "slides"
FIG = ROOT / "figures"
SLIDE_FIG = SLIDES / "figures"

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
GRAY = RGBColor(0x66, 0x66, 0x66)
DARK = RGBColor(0x1A, 0x1A, 0x1A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEADER = RGBColor(0xE7, 0xE6, 0xE6)
BORDER = RGBColor(0xBF, 0xBF, 0xBF)
FONT = "Calibri"


def add_text(slide, text, x, y, w, h, size, bold=False, color=DARK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    lines = text.split("\n")
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = lines[0]
    for line in lines[1:]:
        p = tf.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = line
    for p in tf.paragraphs:
        for run in p.runs:
            run.font.name = FONT
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = color
    return box


def add_header(slide, section, title, section_no, page):
    add_text(slide, section.upper(), 0.75, 0.42, 6.0, 0.28, 10.5, False, GRAY)
    add_text(slide, title, 0.75, 0.72, 11.83, 0.75, 27, True, NAVY)
    add_text(slide, section_no, 0.75, 1.42, 11.83, 0.24, 10.5, False, GRAY)
    add_text(slide, str(page), 12.25, 7.08, 0.5, 0.25, 9.5, False, GRAY, PP_ALIGN.RIGHT)


def add_bullets(slide, items, x, y, w, h, size=19):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP

    for index, (bold, rest) in enumerate(items):
        p = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        p.line_spacing = 1.05
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.30))))
        pPr.set("indent", str(int(-Inches(0.22))))
        buFont = pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"})
        buChar = pPr.makeelement(qn("a:buChar"), {"char": "•"})
        pPr.append(buFont)
        pPr.append(buChar)
        if bold:
            run = p.add_run()
            run.text = bold
            run.font.name = FONT
            run.font.size = Pt(size)
            run.font.bold = True
            run.font.color.rgb = DARK
        if rest:
            run = p.add_run()
            run.text = rest
            run.font.name = FONT
            run.font.size = Pt(size)
            run.font.bold = False
            run.font.color.rgb = DARK


def add_picture(slide, path, x, y, width, caption):
    picture = slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(width))
    caption_y = y + picture.height / 914400 + 0.08
    add_text(slide, caption, x, caption_y, width, 0.3, 9.5, False, GRAY)


def set_cell_border(cell, color="BFBFBF", width=6350):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnB", "a:lnT", "a:lnR", "a:lnL"):
        line = tcPr.find(qn(tag))
        if line is None:
            line = tcPr.makeelement(qn(tag), {})
            tcPr.insert(0, line)
        line.set("w", str(width))
        for child in list(line):
            line.remove(child)
        fill = line.makeelement(qn("a:solidFill"), {})
        color_node = fill.makeelement(qn("a:srgbClr"), {"val": color})
        fill.append(color_node)
        line.append(fill)


def add_table(slide, rows, x, y, w, h, col_widths, font_size=13):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h))
    table = shape.table
    table.first_row = True
    table.horz_banding = False
    for index, width in enumerate(col_widths):
        table.columns[index].width = Inches(width)
    for row_index, row in enumerate(rows):
        for col_index, value in enumerate(row):
            cell = table.cell(row_index, col_index)
            cell.text = str(value)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = HEADER if row_index == 0 else WHITE
            for paragraph in cell.text_frame.paragraphs:
                paragraph.alignment = PP_ALIGN.LEFT
                for run in paragraph.runs:
                    run.font.name = FONT
                    run.font.size = Pt(font_size)
                    run.font.bold = row_index == 0
                    run.font.color.rgb = DARK
            set_cell_border(cell)


def new_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def title_slide(prs):
    slide = new_slide(prs)
    add_text(
        slide,
        "PAPER SEMINAR",
        1.0,
        1.45,
        6.0,
        0.3,
        11,
        False,
        GRAY,
    )
    add_text(
        slide,
        "Reproducing WaNet: An Imperceptible Warping-based Backdoor Attack",
        1.0,
        1.85,
        11.2,
        1.7,
        40,
        True,
        NAVY,
    )
    add_text(slide, "Yicheng Leng, Zhuo Wang", 1.0, 3.95, 11.2, 0.4, 19, False, DARK)
    add_text(
        slide,
        "ECE 509  ·  Track A (Reproduction)  ·  2026",
        1.0,
        4.48,
        11.2,
        0.4,
        14.5,
        False,
        GRAY,
    )


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333333)
    prs.slide_height = Inches(7.5)

    title_slide(prs)

    # 2. Introduction
    slide = new_slide(prs)
    add_header(slide, "INTRODUCTION", "Does the stealth claim survive reproduction?", "Section 1", 2)
    add_bullets(
        slide,
        [
            (
                "WaNet (ICLR 2021):",
                " a backdoor that warps the whole image instead of adding a patch; a noise mode teaches the model to ignore random warps.",
            ),
            (
                "The claim:",
                " clean accuracy is preserved, attack success is near 100%, humans barely see the trigger, and Neural Cleanse, Fine-Pruning, and STRIP fail.",
            ),
            (
                "This project:",
                " an independent re-implementation, not a wrapper around the official code.",
            ),
            (
                "Roadmap:",
                " mechanism → pixel-identical reproduction → defenses → weaker attacker and tighter budget → real deployment.",
            ),
        ],
        0.75,
        1.82,
        11.83,
        4.9,
        19,
    )

    # 3. Background
    slide = new_slide(prs)
    add_header(slide, "BACKGROUND", "A warp, not a patch", "Section 2", 3)
    add_bullets(
        slide,
        [
            (
                "Trigger:",
                " a fixed elastic warp M from a k×k control grid; warp the image and relabel it to the target class.",
            ),
            (
                "Noise mode:",
                " with probability ρn, apply a random warp but keep the clean label; the model must learn the specific warp.",
            ),
            (
                "Threat model:",
                " the attacker controls training and ships the weights; the victim validates on clean data only.",
            ),
        ],
        0.75,
        1.82,
        5.55,
        4.85,
        18,
    )
    add_picture(slide, FIG / "trigger_cifar10.png", 6.55, 2.55, 6.05, "Clean / warped / residual (CIFAR-10).")

    # 4. Methodology: setup
    slide = new_slide(prs)
    add_header(slide, "METHODOLOGY", "Reproduction setup", "Section 3.1", 4)
    add_bullets(
        slide,
        [
            (
                "Scope:",
                " WaNet all-to-one; four released checkpoints; three seeds on MNIST, CIFAR-10, and GTSRB.",
            ),
            (
                "Models and data:",
                " NetC_MNIST for MNIST; PreActResNet18 for CIFAR-10 and GTSRB; 32×32 inputs; CelebA at 64×64.",
            ),
            (
                "Training:",
                " SGD, lr 0.01, batch 128, 200 epochs (100 for MNIST); poisoning rate 0.1, noise rate 0.2, s=0.5, k=4; target 0.",
            ),
            (
                "Metrics:",
                " clean accuracy, attack success rate, and noise accuracy; Neural Cleanse Anomaly Index, STRIP entropy, Fine-Pruning curves.",
            ),
            (
                "Compute:",
                " 47 GPU-hours on one RTX 4070 Laptop (8 GB).",
            ),
        ],
        0.75,
        1.82,
        11.83,
        4.9,
        18,
    )

    # 5. Methodology: re-implementation and cross-check
    slide = new_slide(prs)
    add_header(slide, "METHODOLOGY", "Re-implementation and cross-check", "Section 3.2", 5)
    add_bullets(
        slide,
        [
            (
                "Independent implementation:",
                " our own warping field, poisoning, noise mode, training, and evaluation in PyTorch 2.2.2.",
            ),
            (
                "Why cross-check:",
                " Track A requires a re-implementation, not just running the official code; we need evidence that ours is correct.",
            ),
            (
                "What we compared:",
                " trigger images, poisoned batches, and labels, using the released CIFAR-10 grids and the same seed.",
            ),
            (
                "Result:",
                " max diff 0.0 on triggered and poisoned images; 0/256 label mismatches; the identity grid differs by 3e-8.",
            ),
        ],
        0.75,
        1.82,
        6.0,
        4.9,
        17,
    )
    add_table(
        slide,
        [
            ["Check", "Result"],
            ["Triggered images", "0.0"],
            ["Poisoned split", "0.0"],
            ["Label mismatches", "0 / 256"],
            ["Identity grid", "3e-8"],
        ],
        7.2,
        2.0,
        5.3,
        2.6,
        [3.2, 2.1],
        14,
    )
    add_text(
        slide,
        "Pixel-wise agreement with the official code path; not a wrapper.",
        7.2,
        4.85,
        5.3,
        0.6,
        9.5,
        False,
        GRAY,
    )

    # 5. Main result
    slide = new_slide(prs)
    add_header(slide, "EVALUATION", "The main result reproduces", "Section 4.1", 6)
    add_table(
        slide,
        [
            ["Dataset", "Clean", "Attack", "Noise", "Paper (C / A)"],
            ["MNIST", "99.52", "99.86", "98.4–98.5", "99.52 / 99.86"],
            ["CIFAR-10", "94.14", "99.55", "92.1–92.3", "94.15 / 99.55"],
            ["GTSRB", "98.99", "98.96", "99.03", "98.97 / 98.78"],
            ["CelebA", "79.01", "99.04", "77.60", "78.99 / 99.33"],
        ],
        0.75,
        1.72,
        11.8,
        2.45,
        [2.8, 1.9, 1.9, 2.2, 3.0],
        14,
    )
    add_bullets(
        slide,
        [
            (
                "Clean and attack:",
                " within 0.3 pp on all four datasets; 3-seed std ≤ 0.28.",
            ),
            (
                "Noise accuracy:",
                " random by construction; we report ranges rather than a single number.",
            ),
            (
                "GTSRB discrepancy:",
                " paper 98.78 attack vs. README 99.33; ours 98.96.",
            ),
        ],
        0.75,
        4.55,
        11.8,
        1.9,
        16,
    )

    # 6. Defenses
    slide = new_slide(prs)
    add_header(slide, "EVALUATION", "Defenses: real but fragile", "Section 4.2", 7)
    add_bullets(
        slide,
        [
            (
                "Neural Cleanse:",
                " official CIFAR-10 0.89 (passes); MNIST 1.99 single / 2.08±0.06 over three runs (threshold); no-noise 5.14 (caught).",
            ),
            (
                "Our model:",
                " 2.40 marginal; a 5-epoch scan gives 37.4 (detected).",
            ),
            (
                "STRIP:",
                " clean and backdoor entropy overlap (0.356±0.118 vs. 0.377±0.128 on MNIST).",
            ),
            (
                "Fine-Pruning:",
                " clean 9.89 vs. attack 99.98 at 63/64 filters.",
            ),
        ],
        0.75,
        1.82,
        5.55,
        4.9,
        16,
    )
    add_picture(slide, SLIDE_FIG / "nc_bars.png", 6.55, 2.15, 6.05, "Neural Cleanse Anomaly Index (threshold 2).")

    # 7. Noise mode
    slide = new_slide(prs)
    add_header(slide, "EVALUATION", "Noise mode is the mechanism", "Section 4.3", 8)
    add_bullets(
        slide,
        [
            (
                "With noise mode:",
                " clean 94.23 / attack 99.53 / noise 92.22.",
            ),
            (
                "Without noise mode:",
                " clean 94.53 / attack 99.73 / noise 75.24.",
            ),
            (
                "Reading:",
                " clean and attack are unchanged; noise accuracy drops 17 pp; Neural Cleanse goes from 0.89 to 5.14.",
            ),
            (
                "Why it matters:",
                " the model learns the specific warp, not pixel-level artifacts.",
            ),
        ],
        0.75,
        1.82,
        11.83,
        4.9,
        19,
    )

    # 8. V1
    slide = new_slide(prs)
    add_header(slide, "EVALUATION", "A weaker attacker still works", "Section 5.1", 9)
    add_table(
        slide,
        [
            ["Victim", "Clean", "ASR"],
            ["PreActResNet18", "93.96", "97.01"],
            ["ResNet18", "93.78", "96.16"],
            ["VGG16", "92.29", "90.02"],
            ["MobileNetV2", "85.21", "62.39"],
        ],
        0.75,
        1.72,
        5.3,
        2.45,
        [2.5, 1.4, 1.4],
        14,
    )
    add_bullets(
        slide,
        [
            (
                "Data-only attacker:",
                " a fixed poisoned dataset; the victim trains an unknown architecture with standard augmentation.",
            ),
            (
                "Reading:",
                " residual networks survive; MobileNetV2 is a failure case (clean 85.21, hyperparameters tuned for PreActResNet18).",
            ),
        ],
        6.55,
        1.82,
        6.05,
        4.8,
        16,
    )

    # 9. V2
    slide = new_slide(prs)
    add_header(slide, "EVALUATION", "A tighter budget still works", "Section 5.2", 10)
    add_bullets(
        slide,
        [
            (
                "Poisoning rate:",
                " ASR 98.56 at 0.05, 96.23 at 0.02, 84.57 at 0.01.",
            ),
            (
                "Warp strength:",
                " ASR 97.53 at 0.35, 85.45 at 0.25.",
            ),
            (
                "Reading:",
                " 5× less poison and a 30% weaker warp still work; the breaking point is around 0.01 and 0.25.",
            ),
        ],
        0.75,
        1.82,
        5.55,
        4.9,
        18,
    )
    add_picture(slide, SLIDE_FIG / "v2_budget.png", 6.55, 2.25, 6.05, "ASR vs. poisoning rate and warp strength (CIFAR-10).")

    # 10. Real world
    slide = new_slide(prs)
    add_header(slide, "EVALUATION", "Does it survive real practice?", "Section 6", 11)
    add_bullets(
        slide,
        [
            (
                "Input pipeline:",
                " GTSRB 98.9→29.2, CIFAR-10 99.5→60.9; JPEG-50 4.8/15.0; blur ≈100.",
            ),
            (
                "Fine-tuning:",
                " 20% clean, 10 epochs: 99.5→83.1 official / 84.3 ours; clean unchanged.",
            ),
            (
                "Deployment:",
                " INT8 and TorchScript keep ASR ≈99% / 98.9%.",
            ),
            (
                "Reading:",
                " JPEG/resize removes most of the attack; fine-tuning, blur, and quantization do not; provenance matters.",
            ),
        ],
        0.75,
        1.82,
        5.55,
        4.9,
        16,
    )
    add_picture(slide, SLIDE_FIG / "realworld_asr.png", 6.55, 2.05, 6.05, "ASR under a display/capture pipeline and JPEG-50.")

    # 11. Strengths
    slide = new_slide(prs)
    add_header(slide, "ASSESSMENT", "Strengths", "Section 7", 12)
    add_bullets(
        slide,
        [
            (
                "Exact reproduction:",
                " independent, pixel-identical; 4 datasets within 0.3 pp; 3 seeds.",
            ),
            (
                "Defense nuance:",
                " CIFAR-10 passes Neural Cleanse; MNIST sits at the threshold; noise mode is the mechanism.",
            ),
            (
                "Real-world study:",
                " JPEG/resize vs. fine-tuning and quantization; a practical takeaway beyond benchmark accuracy.",
            ),
            (
                "Artifact:",
                " pinned environment, one-command reproduction, 47 GPU-hours.",
            ),
        ],
        0.75,
        1.82,
        11.83,
        4.9,
        19,
    )

    # 12. Weaknesses
    slide = new_slide(prs)
    add_header(slide, "ASSESSMENT", "Weaknesses and what remains", "Section 8", 13)
    add_bullets(
        slide,
        [
            (
                "Training budget:",
                " 200 epochs vs. 1000; the reduced-epoch model is more detectable (2.40 vs. 0.89).",
            ),
            (
                "Coverage:",
                " no human study or physical camera capture; a simulated display/capture proxy.",
            ),
            (
                "Variations:",
                " single-seed; V1/V2 show trends, not tight confidence intervals.",
            ),
            (
                "Defenses:",
                " simplified implementations (subset scans, sampled pruning); Neural Cleanse is unstable.",
            ),
            (
                "Takeaway:",
                " the stealth claim is real but conditional; input sanitization and provenance matter.",
            ),
        ],
        0.75,
        1.82,
        11.83,
        4.9,
        18,
    )

    # 13. Backup: claims 1
    slide = new_slide(prs)
    add_header(slide, "BACKUP", "Claims and status (1/2)", "Backup", 14)
    add_table(
        slide,
        [
            ["#", "Claim", "Paper", "Ours / status"],
            ["C1", "MNIST all-to-one", "99.52 / 99.86 / 98.20", "99.52 / 99.86 / 98.4–98.5 (R)"],
            ["C2", "CIFAR-10 all-to-one", "94.15 / 99.55 / 93.55", "94.14 / 99.55 / 92.1–92.3 (R)"],
            ["C3", "GTSRB all-to-one", "98.97 / 98.78 / 98.01", "98.99 / 98.96 / 99.03 (R)"],
            ["C4", "CelebA all-to-one", "78.99 / 99.33 / 76.74", "79.01 / 99.04 / 77.60 (R)"],
            ["C5", "All-to-all", "95.90 / 93.36 / 98.31 / 78.58", "CIFAR 93.40, MNIST 98.73, GTSRB 98.05 (P)"],
            ["C6", "Noise mode needed for NC evasion", "without noise, NC detects", "no-noise 5.14 vs. official 0.89 (R)"],
            ["C7", "Passes Neural Cleanse", "Anom. index < 2", "CIFAR 0.89; MNIST 1.99–2.08 (borderline); ours 2.40 (P)"],
            ["C8", "Passes Fine-Pruning", "no clean/attack gap", "MNIST 9.89 / 99.98 at 63/64 (R)"],
        ],
        0.75,
        1.72,
        11.8,
        4.6,
        [0.55, 3.0, 3.1, 5.15],
        11,
    )

    # 14. Backup: claims 2
    slide = new_slide(prs)
    add_header(slide, "BACKUP", "Claims and status (2/2)", "Backup", 15)
    add_table(
        slide,
        [
            ["#", "Claim", "Paper", "Ours / status"],
            ["C9", "Passes STRIP", "entropy overlap", "MNIST / CIFAR-10 overlap (R)"],
            ["C10", "Human study", "28.0% vs. ≤7.7%", "not reproduced (N; optional)"],
            ["C11", "Physical screen capture", "98% / 96%", "simulated pipeline only (N; optional)"],
            ["C12", "Spectral-signature defense", "inseparable", "not reproduced (N; optional)"],
            ["C13", "Stability across 8 warps", "94.42 / 99.40 / 93.16", "not reproduced (N; optional)"],
            ["C14", "s and k ablations", "ASR rises with s, k", "s covered by V2; k pending (P)"],
            ["C15", "All-to-all defenses", "passes NC/FP/STRIP", "not reproduced (N; optional)"],
        ],
        0.75,
        1.72,
        11.8,
        4.0,
        [0.55, 3.0, 3.1, 5.15],
        11,
    )

    # 15. Backup: assumptions
    slide = new_slide(prs)
    add_header(slide, "BACKUP", "Assumptions and discrepancies", "Backup", 16)
    add_bullets(
        slide,
        [
            (
                "Noise mode:",
                " the paper says Gaussian noise; the official code uses uniform. We default to uniform and support both.",
            ),
            (
                "Training length:",
                " the paper says “until convergence”; the official code defaults to 1000 epochs. Our runs use 100–200 epochs and report the gap.",
            ),
            (
                "Poisoning:",
                " the paper describes replacing a fraction; the official code poisons the first ρa of each batch on the fly. Our online mode matches the code; precomputed matches the static-dataset interpretation.",
            ),
            (
                "GTSRB numbers:",
                " paper 98.97 / 98.78, README 98.87 / 99.33; our 98.99 / 98.96.",
            ),
            (
                "Environment:",
                " the official code pins torch 1.5.0, which cannot run on the RTX 4070 (Ada); we use torch 2.2.2+cu121 and document every patch.",
            ),
        ],
        0.75,
        1.82,
        11.83,
        4.9,
        16,
    )

    # 16. Backup: per-seed and compute
    slide = new_slide(prs)
    add_header(slide, "BACKUP", "Per-seed numbers and compute", "Backup", 17)
    add_table(
        slide,
        [
            ["Dataset", "Seeds", "Clean", "Attack"],
            ["MNIST", "0 / 1 / 2", "99.26 / 99.25 / 99.21", "99.07 / 98.80 / 99.26"],
            ["CIFAR-10", "0 / 1 / 2", "94.23 / 94.35 / 94.54", "99.53 / 99.50 / 99.85"],
            ["GTSRB", "0 / 1 / 2", "99.11 / 98.72 / 98.58", "99.75 / 99.74 / 99.75"],
        ],
        0.75,
        1.72,
        7.2,
        2.2,
        [1.8, 1.6, 2.0, 1.8],
        13,
    )
    add_bullets(
        slide,
        [
            ("Total compute:", " 47 GPU-hours on one RTX 4070 Laptop (8 GB)."),
            ("Main and variation queue:", " 30.6 h."),
            ("GTSRB all-to-all:", " 3.3 h."),
            ("Earlier main / ablation / defense:", " 11 h."),
            ("Evaluation, robustness, cross-check:", " 2 h."),
        ],
        8.25,
        1.82,
        4.3,
        4.8,
        15,
    )

    # 17. Backup: defense details
    slide = new_slide(prs)
    add_header(slide, "BACKUP", "Defense details", "Backup", 18)
    add_picture(slide, FIG / "fine_pruning_cifar10.png", 0.75, 1.95, 5.85, "Fine-Pruning: clean collapses before attack.")
    add_picture(slide, FIG / "strip_cifar10.png", 6.85, 1.95, 5.85, "STRIP: clean and backdoor entropies overlap.")

    out = SLIDES / "WaNet_Seminar.pptx"
    prs.save(out)
    print("Wrote", out)


if __name__ == "__main__":
    main()
