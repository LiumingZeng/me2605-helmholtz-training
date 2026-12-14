#!/usr/bin/env python
"""Build the 90 x 120 cm poster from the template."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figs"
OUT = ROOT / "poster"

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
ORANGE = RGBColor(0xE7, 0x6F, 0x51)
GREY = RGBColor(0x8D, 0x99, 0xAE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x1A, 0x1A, 0x1A)
PALE = RGBColor(0xD9, 0xE2, 0xEC)

prs = Presentation(str(ROOT.parent / "90x120cm.pptx"))
slide = prs.slides[0]


def rect(x, y, w, h, color):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Cm(x), Cm(y), Cm(w), Cm(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def text(x, y, w, h, runs, size=21, color=DARK, bold=False,
         align=PP_ALIGN.LEFT, space_after=7):
    box = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Cm(0)
    tf.margin_top = tf.margin_bottom = Cm(0)
    first = True
    for item in runs:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        p.space_after = Pt(space_after)
        txt, opts = item if isinstance(item, tuple) else (item, {})
        r = p.add_run()
        r.text = txt
        r.font.name = "Arial"
        r.font.size = Pt(opts.get("size", size))
        r.font.bold = opts.get("bold", bold)
        r.font.color.rgb = opts.get("color", color)
    return box


def header(x, y, w, label):
    rect(x, y, w, 2.4, NAVY)
    if " · " not in label:
        text(x + 0.6, y + 0.2, w - 1.2, 2.1, [label], size=27, color=WHITE,
             bold=True)
        return
    num, _, title = label.partition(" · ")
    circ = slide.shapes.add_shape(MSO_SHAPE.OVAL, Cm(x + 0.45), Cm(y + 0.22),
                                  Cm(1.96), Cm(1.96))
    circ.fill.solid()
    circ.fill.fore_color.rgb = TEAL
    circ.line.fill.background()
    circ.shadow.inherit = False
    tf = circ.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Cm(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    par = tf.paragraphs[0]
    par.alignment = PP_ALIGN.CENTER
    run = par.add_run()
    run.text = num
    run.font.name = "Arial"
    run.font.size = Pt(15)
    run.font.bold = True
    run.font.color.rgb = WHITE
    text(x + 3.0, y + 0.2, w - 3.6, 2.1, [title], size=27, color=WHITE, bold=True)


def picture(name, x, y, width):
    slide.shapes.add_picture(str(FIG / name), Cm(x), Cm(y), width=Cm(width))


# ---------------------------------------------------------------- title
rect(0, 0, 90, 13.2, NAVY)
text(3, 0.9, 84, 6, ["Why Helmholtz PINNs Appear to Stall at High Frequency"],
     size=52, color=WHITE, bold=True)
text(3, 5.8, 84, 3.0,
     ["A plateau, modes the loss cannot see, and a preconditioned fix"],
     size=24, color=PALE)
text(3, 9.2, 84, 2.4,
     ["Liuming Zeng  ·  SLAI ID 260010268  ·  ME2605 Training Neural Networks, Fall 2026"],
     size=17, color=PALE)

# ---------------------------------------------------------------- stat band
rect(0, 13.2, 90, 10.2, RGBColor(0xF2, 0xF5, 0xF9))
text(3, 13.8, 84, 2.2,
     ["Five thousand steps is a budget, not a property of the problem."],
     size=19, color=TEAL, bold=True)

stats = [
    ("30.0%", "faster to 10⁻² at n = 2"),
    ("0.080", "n = 4 error in 5000 steps"),
    ("0.102", "n = 8 error in 5000 steps"),
    ("40/40", "configurations stuck at 1.000"),
]
for i, (big, small) in enumerate(stats):
    x = 2.5 + i * 21.8
    card = rect(x, 16.2, 20.6, 6.8, WHITE)
    card.line.color.rgb = RGBColor(0xE3, 0xE8, 0xEF)
    card.line.width = Pt(1)
    rect(x, 16.2, 20.6, 0.35, TEAL if i % 2 == 0 else NAVY)
    text(x + 0.6, 16.6, 19.4, 3.6, [big], size=40, color=NAVY, bold=True,
         align=PP_ALIGN.CENTER)
    text(x + 0.6, 20.5, 19.4, 2.4, [small], size=14, color=GREY,
         align=PP_ALIGN.CENTER)

X1, X2, X3, W = 2.0, 31.5, 61.0, 27.0

# ---------------------------------------------------------------- column 1
header(X1, 24, W, "1 · The benchmark")
text(X1, 27.0, W, 13, [
    ("−Δu − k₀²u = f on [0,1]²,  u = 0 on ∂Ω,  k₀ = 2πn,", {"bold": True}),
    "exact u = sin(k₀x) sin(k₀y),  f = k₀² sin(k₀x) sin(k₀y).",
    "Official DeepXDE setup: 3×150 sin network, hard boundary factor, "
    "10 points per wavelength, 5000 Adam steps, lr 10⁻³.",
    ("Reproduced to bitwise agreement: same points, same initial weights, same "
     "loss, ten identical Adam steps.", {"color": TEAL, "bold": True}),
], size=19, space_after=6)

header(X1, 35, W, "2 · A 30% speed-up at n = 2")
text(X1, 38.0, W, 10, [
    "Peak lr 5×10⁻³ with cosine decay, same 5000 steps: time to 10⁻² falls from "
    "44.0 s to 30.8 s (30.0%), every seed at least 10%, and the final error from "
    "4.4×10⁻³ to 1.8×10⁻³.",
], size=19)

picture("fig_recipe-1.png", X1 + 0.5, 46, 26)
text(X1, 65.3, W, 4,
     ["Seed means and ranges. The same recipe does nothing at n = 4."],
     size=17, color=GREY)

header(X1, 70, W, "Where it stops")
text(X1, 73.0, W, 20, [
    ("final relative L² at the official 5000-step budget", {"color": GREY, "size": 17}),
    ("n = 2    4.4×10⁻³", {"bold": True}),
    ("n = 4    1.000", {"bold": True}),
    ("n = 8    1.000", {"bold": True}),
    ("n = 16   1.000", {"bold": True}),
    ("n = 32   1.000", {"bold": True}),
    "1.000 is the zero function: the loss equals mean(f²) = k₀⁴/4 exactly.",
], size=19, space_after=5)

# ---------------------------------------------------------------- column 2
header(X2, 24, W, "3 · A plateau, not a wall")
picture("fig_escape-1.png", X2 + 0.5, 26.8, 26)
text(X2, 45.4, W, 4,
     ["Relative error against step. The dashed line is the official budget; it falls "
      "inside the n = 4 plateau."],
     size=17, color=GREY)

header(X2, 52, W, "4 · Modes the loss cannot see")
text(X2, 55.0, W, 23, [
    "Expand in sine modes. The Helmholtz operator multiplies mode (k,l) by "
    "μ = λk + λl − k₀².",
    "Modes with μ ≈ 0 can be added with almost no change in the residual, but they "
    "change the answer.",
    ("Target mode μ = 588, closest mode μ = 4.2 — 141× cheaper.", {"bold": True}),
    "Trained models carry spurious (1,4) modes at 35% of the target amplitude: the "
    "loss falls by three orders of magnitude while the error stalls at 0.6.",
    "So adding points does not help, and no learning rate or width does either.",
], size=19, space_after=7)

picture("fig_mu-1.png", X2 + 0.5, 66.5, 26)
text(X2, 79.0, W, 4,
     ["Modes near the circle cost a fraction of the target, so the loss barely sees "
      "them. At n = 4, all 40 learning-rate and width configurations still return 1.000."],
     size=17, color=GREY)

# ---------------------------------------------------------------- column 3
header(X3, 24, W, "5 · The fix")
text(X3, 27.0, W, 16, [
    ("Three ingredients, each answering a measured failure:", {"bold": True}),
    "• First-layer scale 20 (n = 4) / 40 (n = 8): leaves the plateau in < 400 steps.",
    "• Dirichlet preconditioner: weight each sine mode by 1/|λ − k₀²|; the residual "
    "then approximates the error.",
    "• 20 points per wavelength: on 10 points the discrete operator has its own null "
    "space and the preconditioned residual is 44× smaller than the error.",
], size=18, space_after=6)

picture("fig_ablation-1.png", X3 + 0.5, 43.5, 26)
text(X3, 55.4, W, 5,
     ["Ablation at the default smoothing. Preconditioner alone stays at 1.000; scale "
      "alone escapes but lands at 0.62; together 0.087 (0.080 after tuning)."],
     size=17, color=GREY)

header(X3, 62, W, "6 · Result")
text(X3, 65.0, W, 12, [
    ("n = 4:  1.000 → 0.080 ± 0.006", {"bold": True, "size": 23}),
    ("n = 8:  1.000 → 0.102 ± 0.002", {"bold": True, "size": 23}),
    "5,000 steps (≈80 s), three seeds, against 0.169 only after 30,000 steps at n = 4 "
    "and no escape at all at n = 8.",
], size=18, space_after=6)

header(X3, 88, W, "Takeaway")
text(X3, 91.0, W, 18, [
    "“It does not train” is a statement about a budget: 5,000 steps sits inside a "
    "plateau whose length grows ~10× per doubling of the frequency.",
    "The residual is blind near |k| = k₀. Preconditioning fixes it, but only on a grid "
    "that resolves those modes.",
    "Domain decomposition does not combine with the preconditioner.",
], size=17, space_after=6)


header(X2, 84, W, "What did not work")
text(X2, 86.8, W, 12, [
    "lr recipe at n = 4:  1.000",
    "width 256:  1.000",
    "residual normalisation:  1.000",
    "Fourier features:  1.232",
    "warm start from n = 2:  0.506",
    "domain decomposition:  0.610 (n = 4), 0.340 (n = 8)",
], size=17, space_after=4)

text(X1, 91, W, 6,
     ["All numbers come from the scripts and logs in the repository."],
     size=16, color=GREY)



rect(0, 114, 90, 6, NAVY)
text(3, 115.3, 84, 4,
     ["All runs on one Ascend 910 card (2 dies) · 200+ configurations · "
      "code, scripts and logs: github.com/LiumingZeng/me2605-helmholtz-training"],
     size=16, color=PALE, align=PP_ALIGN.CENTER)

prs.save(str(OUT / "poster.pptx"))
print("saved poster.pptx")
