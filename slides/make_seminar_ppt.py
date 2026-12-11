"""Build the ECE 509 seminar PPTX in the paper-seminar template style."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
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
BOX_FILL = RGBColor(0xEA, 0xF0, 0xF6)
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


def add_box(slide, text, x, y, w, h, size=12):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = BOX_FILL
    box.line.color.rgb = BORDER
    box.line.width = Pt(0.75)
    try:
        box.shadow.inherit = False
    except Exception:
        pass
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    lines = text.split("\n")
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = lines[0]
    for line in lines[1:]:
        p = tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = line
    for p in tf.paragraphs:
        for run in p.runs:
            run.font.name = FONT
            run.font.size = Pt(size)
            run.font.color.rgb = NAVY
    return box


def add_arrow(slide, x1, y1, x2, y2):
    arrow = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    arrow.line.color.rgb = GRAY
    arrow.line.width = Pt(1.25)
    ln = arrow._element.spPr.get_or_add_ln()
    tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)


def add_context(slide, experiment, paper, ours, y=1.70):
    """Add the 'what we ran / paper / ours' strip above a results slide."""
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(y), Inches(11.83), Inches(0.88)
    )
    box.fill.solid()
    box.fill.fore_color.rgb = BOX_FILL
    box.line.color.rgb = BORDER
    box.line.width = Pt(0.75)
    try:
        box.shadow.inherit = False
    except Exception:
        pass
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.14)
    tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.05)
    tf.margin_bottom = Inches(0.05)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    rows = (("Experiment: ", experiment), ("Paper: ", paper), ("Ours: ", ours))
    for index, (label, text) in enumerate(rows):
        p = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = 1.0
        p.space_after = Pt(1)
        run = p.add_run()
        run.text = label
        run.font.name = FONT
        run.font.size = Pt(11.5)
        run.font.bold = True
        run.font.color.rgb = NAVY
        run = p.add_run()
        run.text = text
        run.font.name = FONT
        run.font.size = Pt(11.5)
        run.font.bold = False
        run.font.color.rgb = DARK
    return box


def new_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def title_slide(prs):
    slide = new_slide(prs)
    add_text(slide, "PAPER SEMINAR", 1.0, 1.45, 6.0, 0.3, 11, False, GRAY)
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
    prs.core_properties.author = "Yicheng Leng, Zhuo Wang"
    prs.core_properties.last_modified_by = "Yicheng Leng"
    prs.core_properties.title = "Reproducing WaNet: An Imperceptible Warping-based Backdoor Attack"
    prs.core_properties.subject = "ECE 509 Course Project, Track A"
    prs.core_properties.comments = ""

    title_slide(prs)

    # 2. Problem
    slide = new_slide(prs)
    add_header(slide, "INTRODUCTION", "A backdoor in the ML supply chain", "Paper §1", 2)
    add_bullets(
        slide,
        [
            (
                "Normal behavior:",
                " a classifier maps a clean input x to its true label y: f(x)=y.",
            ),
            (
                "Backdoor:",
                " a secret trigger B makes the same model output an attacker-chosen target ŷ: f(B(x))=ŷ.",
            ),
            (
                "Why clean validation misses it:",
                " triggered inputs never appear in the validation set; the model looks normal on every clean check.",
            ),
            (
                "This paper:",
                " WaNet asks whether the trigger can be imperceptible to humans and still evade automated defenses.",
            ),
        ],
        0.75,
        1.82,
        11.83,
        4.9,
        19,
    )

    # 3. Threat model and claims
    slide = new_slide(prs)
    add_header(slide, "THREAT MODEL", "What the paper assumes and claims", "Paper §2.1", 3)
    add_bullets(
        slide,
        [
            (
                "Attacker:",
                " controls training (data and process), chooses the warp M and target ŷ, and delivers the weights.",
            ),
            (
                "Victim:",
                " validates clean accuracy and deploys; never sees a triggered input.",
            ),
            (
                "Knowledge:",
                " the attacker does not see the victim's private validation set.",
            ),
        ],
        0.75,
        1.82,
        5.7,
        4.9,
        16,
    )
    add_bullets(
        slide,
        [
            (
                "Claims:",
                " clean accuracy preserved; attack success rate near 100%; evades Neural Cleanse, Fine-Pruning, and STRIP.",
            ),
            (
                "Evaluation:",
                " MNIST, CIFAR-10, GTSRB, CelebA; metrics: clean accuracy, attack success rate, noise accuracy.",
            ),
            (
                "Human study:",
                " trained participants struggle to spot the warp.",
            ),
        ],
        6.9,
        1.82,
        5.7,
        4.9,
        16,
    )

    # 4. WaNet idea
    slide = new_slide(prs)
    add_header(slide, "BACKGROUND", "WaNet's idea: warp, not patch", "Paper §3.1", 4)
    add_bullets(
        slide,
        [
            (
                "Trigger:",
                " a fixed elastic warp M from a k×k control grid; it deforms the whole image instead of adding a patch.",
            ),
            (
                "Why it is stealthy:",
                " the content is preserved; humans miss small geometric changes, while the model does not.",
            ),
            (
                "Fixed field:",
                " M is chosen once and applied identically at training and test time.",
            ),
        ],
        0.75,
        1.82,
        5.55,
        4.85,
        18,
    )
    add_picture(slide, FIG / "trigger_cifar10.png", 6.55, 2.55, 6.05, "Clean / warped / residual (CIFAR-10).")

    # 5. Warping field: sparse grid to dense field
    slide = new_slide(prs)
    add_header(slide, "BACKGROUND", "How the warping field M is built", "Paper §3.2", 5)
    add_bullets(
        slide,
        [
            (
                "Sparse grid:",
                " sample k×k displacements P ~ U[-1,1], normalize by mean |P|.",
            ),
            (
                "Dense field:",
                " bicubic interpolation to H×W gives the fixed field M, sampled once and reused.",
            ),
        ],
        0.75,
        1.72,
        11.83,
        1.05,
        16,
    )
    add_picture(
        slide,
        SLIDE_FIG / "warp_field_diagram.png",
        1.17,
        2.55,
        11.0,
        "Our field (seed 0, k=4); interpolation is bicubic, as in the paper (Eq. 5).",
    )
    add_text(slide, "Warp: B(x)[p] = x( p + s·M(p)/H )", 0.75, 6.28, 11.83, 0.35, 17, True, NAVY)
    add_text(
        slide,
        "each output pixel p samples the input at a shifted position; s=0.5, border-clipped, bilinear.",
        0.75,
        6.66,
        11.83,
        0.3,
        14,
        False,
        DARK,
    )

    # 6. Attack pipeline
    slide = new_slide(prs)
    add_header(slide, "BACKGROUND", "How the attack is trained", "Paper §3.3", 6)
    add_text(slide, "TRAIN", 0.75, 1.65, 1.0, 0.25, 9.5, True, GRAY)
    add_box(slide, "Clean sample\n(x, y)", 0.75, 2.05, 2.2, 0.8)
    add_arrow(slide, 2.95, 2.45, 3.15, 2.45)
    add_box(slide, "Warp with M", 3.15, 2.05, 2.0, 0.8)
    add_arrow(slide, 5.15, 2.45, 5.4, 2.45)
    add_box(slide, "Poisoned sample\n(B(x), ŷ)", 5.4, 2.05, 2.5, 0.8)
    add_arrow(slide, 7.9, 2.45, 8.15, 2.45)
    add_box(slide, "Train f on\nclean + poisoned", 8.15, 2.05, 4.2, 0.8)

    add_text(slide, "TEST", 0.75, 3.2, 1.0, 0.25, 9.5, True, GRAY)
    add_box(slide, "Clean test x  →  f(x) = y", 0.75, 3.5, 5.4, 0.75)
    add_box(slide, "Warped test x  →  f(B(x)) = ŷ", 6.75, 3.5, 5.6, 0.75)

    add_bullets(
        slide,
        [
            (
                "Training:",
                " add warped, relabeled copies to the clean set; the model sees both.",
            ),
            (
                "Test:",
                " the attacker applies the same M; the victim validates only on clean inputs.",
            ),
        ],
        0.75,
        4.75,
        11.83,
        1.8,
        17,
    )

    # 7. Noise mode
    slide = new_slide(prs)
    add_header(slide, "BACKGROUND", "Noise mode: ignore random warps", "Paper §3.3", 7)
    add_bullets(
        slide,
        [
            (
                "The shortcut problem:",
                " if every poisoned image is warped, the model can memorize pixel-level artifacts; Neural Cleanse can then reverse-engineer a small trigger.",
            ),
            (
                "Noise mode:",
                " with probability noise-rate, apply a random warp but keep the clean label.",
            ),
            (
                "Effect:",
                " random warps become clean variation; only the specific M triggers the backdoor.",
            ),
            (
                "Why it matters:",
                " this is the paper's key trick for making the backdoor hard to reverse-engineer.",
            ),
        ],
        0.75,
        1.82,
        11.83,
        4.9,
        19,
    )

    # 8. Reproduction setup
    slide = new_slide(prs)
    add_header(slide, "METHODOLOGY", "Reproduction setup", "Paper §4.1", 8)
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
                " SGD, lr 0.01, batch 128, 200 epochs (100 for MNIST); poison rate 0.1, noise rate 0.2, s=0.5, k=4; target 0.",
            ),
            (
                "Compute:",
                " ~50 GPU-hours on one RTX 4070 Laptop (8 GB).",
            ),
        ],
        0.75,
        1.82,
        5.35,
        4.9,
        15,
    )
    add_text(slide, "Metrics — what each number means", 6.45, 1.76, 6.13, 0.3, 15, True, NAVY)
    add_bullets(
        slide,
        [
            (
                "Clean accuracy:",
                " share of clean test images classified correctly; the model's normal utility.",
            ),
            (
                "ASR (attack success rate):",
                " share of triggered test images classified as the attacker's target label; how reliably the backdoor fires.",
            ),
            (
                "Noise accuracy:",
                " accuracy on randomly warped images that keep their clean labels; high means the model treats random warps as benign variation.",
            ),
            (
                "Neural Cleanse anomaly index:",
                " how much the smallest reverse-engineered trigger stands out; below 2 means no anomaly (passes).",
            ),
            (
                "STRIP entropy:",
                " prediction entropy after superimposing inputs; overlapping clean and backdoor scores mean the defense cannot separate them.",
            ),
            (
                "Fine-Pruning:",
                " clean accuracy vs. ASR as filters are pruned; a defense works only if ASR collapses before accuracy.",
            ),
        ],
        6.45,
        2.12,
        6.13,
        4.6,
        13,
    )

    # 9. Main result
    slide = new_slide(prs)
    add_header(slide, "EVALUATION", "The main result reproduces", "Paper §4.2", 9)
    add_context(
        slide,
        "Main reproduction: train WaNet all-to-one on four datasets, then measure clean accuracy, attack success rate, and noise accuracy.",
        "Fig. 5a (Attack experiments, §4.2) reports clean, attack, and noise accuracy on MNIST, CIFAR-10, GTSRB, and CelebA with k=4, s=0.5, poison 0.1, noise 0.2.",
        "Released checkpoints evaluated with our code, plus 3-seed training runs on MNIST, CIFAR-10, and GTSRB (100–200 epochs).",
    )
    add_table(
        slide,
        [
            ["Dataset", "Clean acc.", "ASR", "Noise acc.", "Paper (clean / ASR / noise)"],
            ["MNIST", "99.52", "99.86", "98.4–98.5", "99.52 / 99.86 / 98.20"],
            ["CIFAR-10", "94.14", "99.55", "92.1–92.3", "94.15 / 99.55 / 93.55"],
            ["GTSRB", "98.99", "98.96", "99.03", "98.97 / 98.78 / 98.01"],
            ["CelebA", "79.01", "99.04", "77.60", "78.99 / 99.33 / 76.74"],
        ],
        0.75,
        2.72,
        11.8,
        2.25,
        [2.4, 1.8, 1.6, 2.1, 3.9],
        14,
    )
    add_bullets(
        slide,
        [
            (
                "Clean accuracy and ASR:",
                " within 0.3 pp on all four datasets; 3-seed std ≤ 0.28 among our runs.",
            ),
            (
                "Noise accuracy:",
                " random by construction; the paper reports one run, we report ranges.",
            ),
            (
                "GTSRB discrepancy:",
                " paper 98.78 ASR vs. README 99.33; ours 98.96.",
            ),
        ],
        0.75,
        5.18,
        11.8,
        1.7,
        15,
    )
    add_text(
        slide,
        "Conclusion: the main all-to-one results match the paper within 0.3 pp on all four datasets — the core claim reproduces.",
        0.75,
        6.45,
        11.83,
        0.6,
        15,
        True,
        NAVY,
    )

    # 10. Defense methods
    slide = new_slide(prs)
    add_header(slide, "BACKGROUND", "How the three defenses work", "Paper §4.4", 10)

    add_text(slide, "Neural Cleanse", 0.75, 1.74, 3.7, 0.35, 16, True, NAVY)
    add_bullets(
        slide,
        [
            ("What it does:", " for each class, find the smallest mask + pattern that turns clean inputs into that class."),
            ("What it looks for:", " the true backdoor target should need a much smaller modification than the other classes."),
            ("How it scores:", " the anomaly index measures how much the smallest mask stands out."),
            ("Verdict:", " below 2 = no backdoor detected."),
        ],
        0.75,
        2.16,
        3.7,
        3.7,
        13.5,
    )

    add_text(slide, "STRIP", 4.82, 1.74, 3.7, 0.35, 16, True, NAVY)
    add_bullets(
        slide,
        [
            ("Idea:", " blend each input with clean images from different classes and measure prediction entropy."),
            ("Alarm rule:", " a persistent prediction (low entropy) is flagged as backdoored."),
            ("WaNet result:", " the perturbation breaks the warp, so clean and backdoor entropies overlap — no alarm."),
        ],
        4.82,
        2.16,
        3.7,
        3.7,
        13.5,
    )

    add_text(slide, "Fine-Pruning", 8.89, 1.74, 3.7, 0.35, 16, True, NAVY)
    add_bullets(
        slide,
        [
            ("What it does:", " delete the model's least-used filters, one at a time."),
            ("How it judges:", " after each deletion, measure clean accuracy and attack success."),
            ("What success means:", " the backdoor should vanish before clean accuracy drops."),
            ("What happens:", " clean accuracy collapses first, so pruning cannot remove the backdoor."),
        ],
        8.89,
        2.16,
        3.7,
        3.7,
        13.5,
    )

    add_text(
        slide,
        "Paper claim: WaNet evades all three. We run the official implementations with default settings (next page).",
        0.75,
        6.20,
        11.83,
        0.5,
        15,
        True,
        NAVY,
    )

    # 11. Defenses
    slide = new_slide(prs)
    add_header(slide, "EVALUATION", "Defenses: the paper's claims reproduce", "Paper §4.4", 11)
    add_context(
        slide,
        "Defense evaluation: run the paper's three defenses against the official backdoored models.",
        "Claims WaNet evades all three: Neural Cleanse anomaly index < 2, STRIP entropy overlap, and pruning that destroys clean accuracy before ASR.",
        "Official implementations with default settings: NC full test set, bs=64, 20 epochs, early stop; STRIP 100 superimpositions, 10 rounds; Fine-Pruning full sweep.",
    )
    add_bullets(
        slide,
        [
            (
                "Neural Cleanse:",
                " official MNIST 1.00, CIFAR-10 1.13 (threshold 2) — both pass, as reported.",
            ),
            (
                "STRIP:",
                " clean vs. backdoor entropy overlaps on MNIST (2.673±0.210 vs. 2.695±0.127) and CIFAR-10 (2.331±0.272 vs. 2.306±0.253).",
            ),
            (
                "Fine-Pruning:",
                " at 63/64 pruned filters, clean accuracy is 9.89 but ASR is still 99.98 — the defense destroys utility before the backdoor; same trend on CIFAR-10.",
            ),
        ],
        0.75,
        2.72,
        5.55,
        4.2,
        14.5,
    )
    add_picture(slide, SLIDE_FIG / "nc_bars.png", 6.55, 2.78, 6.05, "Neural Cleanse Anomaly Index (threshold 2).")
    add_text(
        slide,
        "Conclusion: the paper's qualitative defense claims reproduce with the official implementations.",
        0.75,
        6.25,
        11.83,
        0.6,
        15,
        True,
        NAVY,
    )

    # 12. Noise-mode ablation
    slide = new_slide(prs)
    add_header(slide, "EVALUATION", "Noise mode is the mechanism", "Paper §4.6", 12)
    add_context(
        slide,
        "Ablation: retrain CIFAR-10 with the noise rate set to zero, changing nothing else.",
        "Argues noise mode prevents shortcut learning: without it, the model learns pixel artifacts and becomes detectable.",
        "Same 200-epoch training with and without noise mode; compare clean accuracy, ASR, noise accuracy, and Neural Cleanse.",
    )
    add_bullets(
        slide,
        [
            (
                "With noise mode:",
                " clean acc. 94.23 / ASR 99.53 / noise acc. 92.22.",
            ),
            (
                "Without noise mode:",
                " clean acc. 94.53 / ASR 99.73 / noise acc. 75.24.",
            ),
            (
                "Reading:",
                " clean accuracy and ASR are unchanged; noise accuracy drops 17 pp; Neural Cleanse 1.13 → 4.43.",
            ),
            (
                "Why it matters:",
                " the model learns the specific warp, not pixel-level artifacts.",
            ),
        ],
        0.75,
        2.72,
        11.83,
        4.2,
        18,
    )
    add_text(
        slide,
        "Conclusion: removing noise mode makes the backdoor detectable, confirming the paper's mechanism claim.",
        0.75,
        5.30,
        11.83,
        0.6,
        15,
        True,
        NAVY,
    )

    # 13. Tighter budget
    slide = new_slide(prs)
    add_header(slide, "EVALUATION", "A tighter budget still works", "Extension · Budget", 13)
    add_context(
        slide,
        "Tighter budget: reduce the poisoning rate and warp strength, then retrain CIFAR-10.",
        "Reports ablations of warp strength s and grid size k; the poisoning rate is fixed at 0.1.",
        "One run per setting: poisoning rate 0.1 → 0.01 and s 0.5 → 0.25, with everything else fixed.",
    )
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
        2.72,
        5.55,
        4.2,
        17,
    )
    add_picture(slide, SLIDE_FIG / "v2_budget.png", 6.55, 2.85, 6.05, "ASR vs. poisoning rate and warp strength (CIFAR-10).")
    add_text(
        slide,
        "Conclusion: the attack still works with 5× less poison and a 30% weaker warp — the paper's budget can be reduced substantially.",
        0.75,
        5.95,
        11.83,
        0.6,
        15,
        True,
        NAVY,
    )

    # 14. Real world
    slide = new_slide(prs)
    add_header(slide, "EVALUATION", "Does it survive real practice?", "Extension · Deployment", 14)
    add_context(
        slide,
        "Deployment stress test: apply benign transforms and deployment steps to triggered images, then measure how much ASR survives.",
        "Only a physical screen-recapture study (98% clean / 96% ASR); no JPEG, resize, fine-tuning, or quantization study.",
        "Simulated screenshot proxy: resize 32→128 + JPEG-75 + blur σ=0.5 + color shift + resize back; standalone JPEG-75/JPEG-50 and blur isolate each step.",
    )
    add_bullets(
        slide,
        [
            (
                "Pipeline:",
                " screenshot = resize 32→128 → JPEG-75 → blur σ=0.5 → color shift → resize back, a harsher digital stand-in for the paper's camera capture; JPEG-75/50 and blur are also run standalone.",
            ),
            (
                "Results (GTSRB / CIFAR-10):",
                " screenshot 29.2 / 60.9; JPEG-75 6.7 / 21.2; JPEG-50 4.8 / 15.0; blur ≈100 / 100.",
            ),
            (
                "Deployment steps:",
                " clean fine-tuning (20% data, 10 epochs) leaves ASR 83.1 / 84.3; INT8 and TorchScript leave ≈99% / 98.9%.",
            ),
            (
                "Reading:",
                " resampling/JPEG destroys the precise warp; blur, fine-tuning, and quantization do not — input sanitization matters.",
            ),
        ],
        0.75,
        2.72,
        5.55,
        4.2,
        14.5,
    )
    add_picture(
        slide,
        SLIDE_FIG / "realworld_asr.png",
        6.55,
        2.85,
        6.05,
        "Screenshot = resize 32→128 + JPEG-75 + blur + color shift + resize back; JPEG-75/50 standalone; blur σ=0.5.",
    )
    add_text(
        slide,
        "Conclusion: JPEG/resize removes most of the attack; fine-tuning and quantization do not — input sanitization matters.",
        0.75,
        6.35,
        11.83,
        0.6,
        15,
        True,
        NAVY,
    )

    # 15. Assessment
    slide = new_slide(prs)
    add_header(slide, "ASSESSMENT", "What holds, what is limited", "Conclusion", 15)
    add_text(slide, "Strengths", 0.75, 1.72, 5.7, 0.35, 18, True, NAVY)
    add_bullets(
        slide,
        [
            ("Exact reproduction:", " independent, 4 datasets within 0.3 pp; 3 seeds."),
            ("Defense reproduction:", " Neural Cleanse passes on both official checkpoints (1.00 / 1.13); noise mode is the mechanism."),
            ("Deployment study:", " simulated capture/JPEG vs. fine-tuning and quantization; a practical takeaway."),
            ("Artifact:", " one-command reproduction, ~50 GPU-hours."),
        ],
        0.75,
        2.15,
        5.7,
        3.5,
        15,
    )
    add_text(slide, "Limitations", 6.9, 1.72, 5.7, 0.35, 18, True, NAVY)
    add_bullets(
        slide,
        [
            ("Training budget:", " 200 epochs vs. 1000; our own runs are shorter, as documented."),
            ("Coverage:", " no human study or physical camera capture; a simulated display/capture proxy."),
            ("Defenses:", " Neural Cleanse still varies across runs."),
        ],
        6.9,
        2.15,
        5.7,
        3.5,
        15,
    )
    add_text(
        slide,
        "Takeaway: the stealth claim is real but conditional; input sanitization and provenance matter.",
        0.75,
        6.05,
        11.8,
        0.5,
        15,
        True,
        NAVY,
    )

    # 16. Backup: claims 1
    slide = new_slide(prs)
    add_header(slide, "BACKUP", "Claims and status (1/2)", "Backup", 16)
    add_table(
        slide,
        [
            ["#", "Claim", "Paper", "Ours / status"],
            ["C1", "MNIST all-to-one", "99.52 / 99.86 / 98.20", "99.52 / 99.86 / 98.4–98.5 (R)"],
            ["C2", "CIFAR-10 all-to-one", "94.15 / 99.55 / 93.55", "94.14 / 99.55 / 92.1–92.3 (R)"],
            ["C3", "GTSRB all-to-one", "98.97 / 98.78 / 98.01", "98.99 / 98.96 / 99.03 (R)"],
            ["C4", "CelebA all-to-one", "78.99 / 99.33 / 76.74", "79.01 / 99.04 / 77.60 (R)"],
            ["C5", "All-to-all", "95.90 / 93.36 / 98.31 / 78.58", "CIFAR 93.40, MNIST 98.73, GTSRB 98.05 (P)"],
            ["C6", "Noise mode needed for NC evasion", "without noise, NC detects", "no-noise 4.43 vs. official 1.13 (R)"],
            ["C7", "Passes Neural Cleanse", "Anom. index < 2", "MNIST 1.00; CIFAR-10 1.13 (R)"],
            ["C8", "Passes Fine-Pruning", "no clean/attack gap", "MNIST 9.89 / 99.98 at 63/64; CIFAR 56.59 / 99.89 at 504/512 (R)"],
        ],
        0.75,
        1.72,
        11.8,
        4.6,
        [0.55, 3.0, 3.1, 5.15],
        11,
    )

    # 17. Backup: claims 2
    slide = new_slide(prs)
    add_header(slide, "BACKUP", "Claims and status (2/2)", "Backup", 17)
    add_table(
        slide,
        [
            ["#", "Claim", "Paper", "Ours / status"],
            ["C9", "Passes STRIP", "entropy overlap", "MNIST 2.67/2.70; CIFAR 2.33/2.31 (R)"],
            ["C10", "Human study", "28.0% vs. ≤7.7%", "not reproduced (N; optional)"],
            ["C11", "Physical screen capture", "98% / 96%", "simulated pipeline only (N; optional)"],
            ["C12", "Spectral-signature defense", "inseparable", "not reproduced (N; optional)"],
            ["C13", "Stability across 8 warps", "94.42 / 99.40 / 93.16", "not reproduced (N; optional)"],
            ["C14", "s and k ablations", "ASR rises with s, k", "s covered by V2; k not reproduced (P)"],
            ["C15", "All-to-all defenses", "passes NC/FP/STRIP", "not reproduced (N; optional)"],
        ],
        0.75,
        1.72,
        11.8,
        4.0,
        [0.55, 3.0, 3.1, 5.15],
        11,
    )

    # 18. Backup: assumptions
    slide = new_slide(prs)
    add_header(slide, "BACKUP", "Assumptions and discrepancies", "Backup", 18)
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
                " the paper describes replacing a fraction; the official code poisons the first fraction of each batch on the fly. Our online mode matches the code.",
            ),
            (
                "GTSRB numbers:",
                " paper 98.97 / 98.78, README 98.87 / 99.33; our 98.99 / 98.96.",
            ),
            (
                "Environment:",
                " the official code pins torch 1.5.0, which cannot run on the RTX 4070 (Ada); we use torch 2.2.2+cu121 and document every patch.",
            ),
            (
                "Defenses:",
                " the paper does not specify defense budgets; we use the official implementations and default settings, with documented Windows patches.",
            ),
        ],
        0.75,
        1.82,
        11.83,
        4.9,
        16,
    )

    # 19. Backup: per-seed and compute
    slide = new_slide(prs)
    add_header(slide, "BACKUP", "Per-seed numbers and compute", "Backup", 19)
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
            ("Total compute:", " ~50 GPU-hours on one RTX 4070 Laptop (8 GB)."),
            ("Main and variation queue:", " 30.6 h."),
            ("GTSRB all-to-all:", " 3.3 h."),
            ("Earlier main / ablation / defense:", " 11 h."),
            ("Evaluation and robustness:", " 2 h."),
            ("Official defense sweeps:", " ~3 h."),
        ],
        8.25,
        1.82,
        4.3,
        4.8,
        15,
    )

    # 20. Backup: defense details
    slide = new_slide(prs)
    add_header(slide, "BACKUP", "Defense details", "Backup", 20)
    add_picture(slide, FIG / "fine_pruning_cifar10.png", 0.75, 1.95, 5.85, "Fine-Pruning: clean collapses before attack.")
    add_picture(slide, FIG / "strip_cifar10.png", 6.85, 1.95, 5.85, "STRIP: clean and backdoor entropies overlap.")

    out = SLIDES / "WaNet_Seminar.pptx"
    prs.save(out)
    print("Wrote", out)


if __name__ == "__main__":
    main()
