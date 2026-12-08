from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.dml import MSO_THEME_COLOR
from pathlib import Path


OUT = Path(r"C:\Users\kb\Desktop\Project\AMD_ML_Project_Presentation.pptx")
PROJECT = Path(r"C:\Users\kb\Desktop\Project\ML Project")
PLOTS = PROJECT / "processed" / "plots"
GUI_SCREENSHOT = PLOTS / "gui_prediction_screenshot.png"
CONFUSION_MATRIX = PLOTS / "histgradientboosting_(engineered)_test_confusion.png"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

NAVY = RGBColor(20, 40, 68)
TEAL = RGBColor(36, 142, 145)
CORAL = RGBColor(244, 126, 94)
LIGHT = RGBColor(245, 248, 250)
MID = RGBColor(105, 125, 145)
DARK = RGBColor(38, 52, 66)
WHITE = RGBColor(255, 255, 255)
PALE_TEAL = RGBColor(226, 242, 241)
PALE_CORAL = RGBColor(252, 235, 229)


def add_bg(slide, color=WHITE):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    slide.shapes._spTree.remove(shape._element)
    slide.shapes._spTree.insert(2, shape._element)


def add_header(slide, title, section):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.18))
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()

    label = slide.shapes.add_textbox(Inches(0.65), Inches(0.34), Inches(2.2), Inches(0.28))
    p = label.text_frame.paragraphs[0]
    p.text = section.upper()
    p.font.name = "Aptos"
    p.font.size = Pt(10)
    p.font.bold = True
    p.font.color.rgb = TEAL

    box = slide.shapes.add_textbox(Inches(0.65), Inches(0.62), Inches(12), Inches(0.62))
    p = box.text_frame.paragraphs[0]
    p.text = title
    p.font.name = "Aptos Display"
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = NAVY


def add_footer(slide, number):
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(7.12), Inches(12.03), Inches(0.012))
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(220, 226, 230)
    line.line.fill.background()
    tb = slide.shapes.add_textbox(Inches(12.15), Inches(7.17), Inches(0.5), Inches(0.18))
    p = tb.text_frame.paragraphs[0]
    p.text = str(number)
    p.font.name = "Aptos"
    p.font.size = Pt(9)
    p.font.color.rgb = MID
    p.alignment = PP_ALIGN.RIGHT


def add_textbox(slide, x, y, w, h, text, size=18, color=DARK, bold=False,
                align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.text = text
    p.font.name = "Aptos"
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.alignment = align
    return tb


def add_card(slide, x, y, w, h, title, body, accent=TEAL, body_size=15):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = RGBColor(224, 230, 234)
    accent_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.08), Inches(h))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = accent
    accent_bar.line.fill.background()
    add_textbox(slide, x + 0.25, y + 0.18, w - 0.42, 0.38, title, 15, NAVY, True)
    add_textbox(slide, x + 0.25, y + 0.64, w - 0.42, h - 0.78, body, body_size, DARK)


def add_code_panel(slide, x, title, code, explanation):
    y = 1.55
    w = 3.86
    h = 4.98
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = RGBColor(224, 230, 234)
    add_textbox(slide, x + 0.2, y + 0.18, w - 0.4, 0.42, title, 16, NAVY, True)

    code_box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(x + 0.18),
        Inches(y + 0.78),
        Inches(w - 0.36),
        Inches(2.42),
    )
    code_box.fill.solid()
    code_box.fill.fore_color.rgb = NAVY
    code_box.line.fill.background()
    code_text = slide.shapes.add_textbox(
        Inches(x + 0.34), Inches(y + 0.96), Inches(w - 0.68), Inches(2.06)
    )
    code_text.text_frame.clear()
    code_text.text_frame.word_wrap = True
    code_text.text_frame.margin_left = 0
    code_text.text_frame.margin_right = 0
    code_text.text_frame.margin_top = 0
    code_text.text_frame.margin_bottom = 0
    p = code_text.text_frame.paragraphs[0]
    p.text = code
    p.font.name = "Consolas"
    p.font.size = Pt(11)
    p.font.color.rgb = RGBColor(226, 242, 241)

    add_textbox(slide, x + 0.22, y + 3.48, w - 0.44, 1.24, explanation, 13, DARK)


def add_metric(slide, x, y, w, value, label, accent=TEAL):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(1.18))
    card.fill.solid()
    card.fill.fore_color.rgb = PALE_TEAL if accent == TEAL else PALE_CORAL
    card.line.fill.background()
    add_textbox(slide, x, y + 0.12, w, 0.48, value, 25, accent, True, PP_ALIGN.CENTER)
    add_textbox(slide, x + 0.08, y + 0.69, w - 0.16, 0.32, label, 11, NAVY, True, PP_ALIGN.CENTER)


def add_picture(slide, path, x, y, w, h):
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


# Slide 1
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, NAVY)

accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.22), prs.slide_height)
accent.fill.solid()
accent.fill.fore_color.rgb = TEAL
accent.line.fill.background()

add_textbox(slide, 0.85, 0.65, 11.7, 0.35, "MACHINE LEARNING LAB PROJECT", 12, RGBColor(153, 211, 207), True)
add_textbox(slide, 0.85, 1.35, 11.2, 1.55,
            "Predicting Visual Acuity Groups\nfrom OCT Biomarkers",
            34, WHITE, True)
add_textbox(slide, 0.85, 3.18, 9.8, 0.48,
            "Longitudinal AMD OCT Classification", 19, RGBColor(210, 222, 230))

for x, title, value in [
    (0.85, "GROUP MEMBERS", "Muhammad Awais (051)\nAbdul Rafay (005)"),
    (5.05, "COURSE", "Machine Learning Lab"),
    (8.15, "INSTITUTION", "Bahria University Islamabad"),
]:
    add_textbox(slide, x, 4.65, 3.3, 0.28, title, 10, RGBColor(153, 211, 207), True)
    add_textbox(slide, x, 5.02, 3.7, 0.72, value, 16, WHITE, True)

add_textbox(slide, 0.85, 6.78, 11.7, 0.28,
            "Educational university project - not a medical device", 11, RGBColor(210, 222, 230))


# Slide 2
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_header(slide, "Project Scope & Dataset", "01 | DATA")

add_card(slide, 0.65, 1.55, 3.75, 1.55, "Prediction target",
         "Four ordered VA groups:\n0-35  |  36-52  |  53-69  |  ge70",
         TEAL, 16)
add_card(slide, 4.62, 1.55, 3.75, 1.55, "Data source",
         "Moorfields AMD longitudinal OCT dataset\n169,716 source rows",
         CORAL, 15)
add_card(slide, 8.59, 1.55, 4.09, 1.55, "Final clean data",
         "104,547 rows\n3,212 unique patients",
         TEAL, 16)

add_textbox(slide, 0.65, 3.46, 5.0, 0.38, "INPUT BIOMARKERS", 11, TEAL, True)
add_textbox(slide, 0.65, 3.86, 5.7, 1.3,
            "OCT volumes: Neurosensory, RPE, IRF, SRF,\nSHRM, Drusenoid PED, Serous PED,\nFibrovascular PED",
            17, DARK)

add_textbox(slide, 6.55, 3.46, 5.0, 0.38, "VISIT & DEMOGRAPHICS", 11, CORAL, True)
add_textbox(slide, 6.55, 3.86, 5.7, 1.3,
            "Days since baseline, eye, first-treated eye,\ngender, ethnicity, and age group",
            17, DARK)

add_card(slide, 0.65, 5.48, 12.03, 1.18, "Patient-level split",
         "Train: 73,623 rows / 2,248 patients     •     Validation: 20,909 / 642     •     Test: 10,015 / 322",
         NAVY, 15)
add_footer(slide, 2)


# Slide 3
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_header(slide, "Preprocessing & Leakage Prevention", "02 | PIPELINE")

steps = [
    ("1", "Clean", "Remove missing targets and OCT values; remove exact and visit duplicates."),
    ("2", "Transform", "Log1p OCT volumes; standardize numeric fields; encode categorical fields."),
    ("3", "Split", "Group by patient ID using a 70/20/10 train-validation-test split."),
    ("4", "Isolate", "Fit preprocessing on training data only; tune using validation macro-F1."),
]

for i, (n, title, body) in enumerate(steps):
    x = 0.65 + i * 3.02
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.62), Inches(2.72), Inches(2.25))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = RGBColor(225, 230, 234)
    circle = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.18), Inches(1.82), Inches(0.48), Inches(0.48))
    circle.fill.solid()
    circle.fill.fore_color.rgb = TEAL if i % 2 == 0 else CORAL
    circle.line.fill.background()
    add_textbox(slide, x + 0.18, 1.88, 0.48, 0.28, n, 13, WHITE, True, PP_ALIGN.CENTER)
    add_textbox(slide, x + 0.18, 2.48, 2.32, 0.38, title, 17, NAVY, True)
    add_textbox(slide, x + 0.18, 2.92, 2.32, 0.72, body, 12, DARK)

add_card(slide, 0.65, 4.36, 12.03, 1.42, "Leakage controls",
         "No patient overlap across splits  •  No previous-visit VA  •  No test-set tuning  •  No scaler or encoder refitting",
         NAVY, 15)
add_textbox(slide, 0.65, 6.18, 12.03, 0.5,
            "The model predicts from the current scan, visit interval, and basic demographics.",
            15, MID, True, PP_ALIGN.CENTER)
add_footer(slide, 3)


# Slide 4
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_header(slide, "Exploratory Analysis & Feature Engineering", "03 | INSIGHTS")

add_picture(slide, PLOTS / "target_distribution_by_split.png", 0.65, 1.45, 5.25, 4.25)
add_picture(slide, PLOTS / "correlation_heatmap.png", 6.15, 1.45, 6.53, 4.25)

add_card(slide, 0.65, 5.88, 12.03, 0.82, "Six deterministic engineered features",
         "Total fluid  •  Total PED  •  Fluid/Neurosensory ratio  •  SHRM/Total PED ratio  •  Log1p totals",
         CORAL, 13)
add_footer(slide, 4)


# Slide 5
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_header(slide, "Modeling Strategy & Selection", "04 | MODELS")

add_textbox(slide, 0.65, 1.44, 7.0, 0.32, "CANDIDATES COMPARED", 11, TEAL, True)
models = "HistGradientBoosting  •  Random Forest  •  SVM\nDecision Tree  •  KNN  •  GaussianNB"
add_textbox(slide, 0.65, 1.82, 6.2, 1.0, models, 20, NAVY, True)

add_card(slide, 0.65, 3.05, 6.2, 1.55, "Primary selection metric",
         "Validation macro-F1\nTies: higher validation accuracy, then smaller train-validation F1 gap",
         TEAL, 16)

add_card(slide, 0.65, 4.82, 6.2, 1.24, "Why this matters",
         "The ge70 class is largest; macro-F1 reduces the risk of selecting a model that ignores smaller middle classes.",
         CORAL, 14)

add_textbox(
    slide,
    7.15,
    1.42,
    5.53,
    0.25,
    "VALIDATION & HELD-OUT TEST ACCURACY",
    10,
    TEAL,
    True,
)
accuracy_rows = [
    ("HistGradientBoosting + engineered", "54.34%", "54.00%"),
    ("Random Forest + engineered", "53.70%", "53.41%"),
    ("HistGradientBoosting", "54.04%", "54.18%"),
    ("Random Forest", "54.70%", "54.48%"),
    ("SVM", "53.88%", "53.11%"),
    ("Decision Tree", "50.50%", "49.88%"),
    ("KNN", "51.77%", "51.48%"),
    ("GaussianNB", "51.60%", "51.00%"),
]
accuracy_table = slide.shapes.add_table(
    len(accuracy_rows) + 1,
    3,
    Inches(7.15),
    Inches(1.76),
    Inches(5.53),
    Inches(4.52),
).table
accuracy_table.autofit = False
for column, width in zip(accuracy_table.columns, (2.78, 1.38, 1.37)):
    column.width = Inches(width)
for row_index, values in enumerate(
    [("Model / features", "Validation", "Test"), *accuracy_rows]
):
    row = accuracy_table.rows[row_index]
    row.height = Inches(0.502)
    for column_index, value in enumerate(values):
        cell = row.cells[column_index]
        cell.text = value
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.07)
        cell.margin_right = Inches(0.07)
        cell.margin_top = Inches(0.02)
        cell.margin_bottom = Inches(0.02)
        cell.fill.solid()
        if row_index == 0:
            cell.fill.fore_color.rgb = NAVY
        elif row_index == 1:
            cell.fill.fore_color.rgb = PALE_TEAL
        else:
            cell.fill.fore_color.rgb = WHITE if row_index % 2 == 0 else LIGHT
        for paragraph in cell.text_frame.paragraphs:
            paragraph.alignment = (
                PP_ALIGN.LEFT if column_index == 0 else PP_ALIGN.CENTER
            )
            for run in paragraph.runs:
                run.font.name = "Aptos"
                run.font.size = Pt(9 if column_index == 0 else 9.5)
                run.font.bold = row_index == 0 or row_index == 1
                run.font.color.rgb = WHITE if row_index == 0 else DARK
accuracy_table.cell(4, 2).fill.fore_color.rgb = PALE_CORAL
add_textbox(
    slide,
    7.15,
    6.38,
    5.53,
    0.52,
    "Selected by validation macro-F1: HistGradientBoosting + engineered (0.4869). "
    "Highest test accuracy: Random Forest, 54.48%.",
    8.5,
    DARK,
)
add_footer(slide, 5)


# Slide 6
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_header(slide, "Final Model & Held-Out Test Performance", "05 | RESULTS")

add_textbox(slide, 0.65, 1.42, 7.0, 0.3, "SELECTED MODEL", 10, TEAL, True)
add_textbox(slide, 0.65, 1.72, 7.1, 0.58,
            "HistGradientBoosting + Engineered Features", 23, NAVY, True)

add_metric(slide, 0.65, 2.48, 1.85, "54.0%", "TEST ACCURACY")
add_metric(slide, 2.72, 2.48, 1.85, "47.77%", "TEST MACRO-F1")
add_metric(slide, 4.79, 2.48, 1.85, "86.34%", "WITHIN-ONE CLASS")

add_card(slide, 0.65, 3.92, 5.99, 1.44, "Hyperparameters",
         "learning_rate=0.03  •  max_depth=6\nmax_iter=200  •  min_samples_leaf=50",
         NAVY, 15)
add_card(slide, 0.65, 5.58, 5.99, 0.92, "Validation",
         "Macro-F1 0.4869  |  Accuracy 54.34%  |  Train-validation F1 gap 0.0885",
         CORAL, 13)

add_textbox(
    slide,
    6.95,
    1.43,
    5.73,
    0.22,
    "REAL GUI RUN · INPUTS AND MODEL OUTPUT",
    10,
    TEAL,
    True,
)
add_picture(slide, GUI_SCREENSHOT, 6.95, 1.71, 5.73, 3.22)
add_card(
    slide,
    6.95,
    5.1,
    5.73,
    1.48,
    "Held-out test confirmation",
    "Test visit #9,901 · Predicted: ge70 · Ground truth: ge70\n"
    "Class probabilities: 2.82% | 13.98% | 34.44% | 48.76%\n"
    "Ground truth verified against the held-out test CSV.",
    CORAL,
    10,
)
add_footer(slide, 6)


# Slide 7
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_header(slide, "Confusion Matrix: Held-Out Test Set", "06 | PERFORMANCE DETAIL")
add_picture(slide, CONFUSION_MATRIX, 0.65, 1.55, 7.65, 3.06)
add_textbox(
    slide,
    8.55,
    1.48,
    4.13,
    0.25,
    "PER-CLASS TEST RESULTS",
    10,
    TEAL,
    True,
)
class_table = slide.shapes.add_table(
    5,
    3,
    Inches(8.55),
    Inches(1.82),
    Inches(4.13),
    Inches(3.1),
).table
class_table.autofit = False
for column, width in zip(class_table.columns, (1.15, 1.6, 1.38)):
    column.width = Inches(width)
class_rows = [
    ("Class", "Accuracy*", "F1 score"),
    ("0-35", "57.83%", "56.87%"),
    ("36-52", "34.68%", "26.33%"),
    ("53-69", "35.43%", "36.59%"),
    ("ge70", "66.96%", "71.29%"),
]
for row_index, values in enumerate(class_rows):
    row = class_table.rows[row_index]
    row.height = Inches(0.62)
    for column_index, value in enumerate(values):
        cell = row.cells[column_index]
        cell.text = value
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.02)
        cell.margin_bottom = Inches(0.02)
        cell.fill.solid()
        if row_index == 0:
            cell.fill.fore_color.rgb = NAVY
        elif row_index == 4:
            cell.fill.fore_color.rgb = PALE_TEAL
        elif row_index == 2:
            cell.fill.fore_color.rgb = PALE_CORAL
        else:
            cell.fill.fore_color.rgb = WHITE if row_index % 2 else LIGHT
        for paragraph in cell.text_frame.paragraphs:
            paragraph.alignment = (
                PP_ALIGN.LEFT if column_index == 0 else PP_ALIGN.CENTER
            )
            for run in paragraph.runs:
                run.font.name = "Aptos"
                run.font.size = Pt(10)
                run.font.bold = row_index == 0 or row_index == 4
                run.font.color.rgb = WHITE if row_index == 0 else DARK
add_textbox(
    slide,
    0.65,
    4.7,
    7.65,
    0.38,
    "Confusion matrix: counts (left); row-normalized proportions (right).",
    9,
    MID,
)
add_textbox(
    slide,
    8.55,
    4.98,
    4.13,
    0.42,
    "*Per-class accuracy is recall: the share of actual cases correctly identified.",
    9,
    MID,
)
add_textbox(
    slide,
    0.65,
    5.32,
    12.03,
    0.45,
    "Overall test accuracy: 54.00%  |  Macro-F1: 47.77%  |  Within-one-class: 86.34%",
    16,
    NAVY,
    True,
)
add_textbox(
    slide,
    0.65,
    5.92,
    12.03,
    0.38,
    "The model identifies ge70 most reliably; the middle VA classes remain harder to distinguish.",
    11,
    DARK,
)
add_footer(slide, 7)


# Slide 7
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_header(slide, "GUI Prototype, Conclusions & Limitations", "07 | APPLICATION")

# Stylized GUI mockup
frame = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(1.48), Inches(5.35), Inches(4.95))
frame.fill.solid()
frame.fill.fore_color.rgb = RGBColor(250, 252, 253)
frame.line.color.rgb = RGBColor(205, 215, 221)

add_textbox(slide, 0.93, 1.72, 4.8, 0.38, "AMD Visual Acuity Predictor", 17, NAVY, True)
add_textbox(slide, 0.93, 2.23, 2.7, 0.26, "PATIENT & VISIT INPUTS", 10, TEAL, True)

for i in range(6):
    y = 2.58 + i * 0.45
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.93), Inches(y), Inches(2.22), Inches(0.28))
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = RGBColor(220, 227, 230)

add_card(slide, 3.45, 2.58, 2.22, 1.12, "Prediction",
         "Class: ge70\nConfidence: Moderate",
         TEAL, 12)
add_card(slide, 3.45, 3.92, 2.22, 1.12, "Output",
         "Four class probabilities\nUncertainty note",
         CORAL, 12)

add_textbox(slide, 0.93, 5.68, 4.74, 0.38,
            "Educational model - Not for clinical decisions", 10, CORAL, True, PP_ALIGN.CENTER)

add_card(slide, 6.34, 1.48, 6.34, 1.45, "Key findings",
         "Exact test accuracy is moderate, while about 86% of predictions are true or neighboring classes. The middle VA bins remain difficult.",
         TEAL, 14)
add_card(slide, 6.34, 3.16, 6.34, 1.45, "Limitations",
         "Biomarkers and basic demographics do not determine VA precisely. Middle-class overlap and class imbalance remain.",
         CORAL, 14)
add_card(slide, 6.34, 4.84, 6.34, 1.59, "Team",
         "Muhammad Awais (051)\nAbdul Rafay (005)\nCourse: Machine Learning Lab",
         NAVY, 14)

add_footer(slide, 8)


# Slide 8
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide)
add_header(slide, "Code Highlights: From OCT Data to Prediction", "08 | IMPLEMENTATION")

add_code_panel(
    slide,
    0.65,
    "1. Preprocess safely",
    "# fit on training data only\nscaler = StandardScaler().fit(train_numeric)\n\n# reuse for validation / test\nX_val = scaler.transform(val_numeric)",
    "The fitted scaler is reused for every split, so validation and test data do not influence preprocessing.",
)
add_code_panel(
    slide,
    4.74,
    "2. Engineer OCT features",
    "total_fluid = IRF + SRF\ntotal_PED = (Drusenoid_PED\n             + Serous_PED\n             + Fibrovascular_PED)\nfluid_ratio = total_fluid / (Neurosensory + 1e-8)",
    "Compact current-scan summaries capture total fluid, total PED, and fluid relative to neurosensory volume.",
)
add_code_panel(
    slide,
    8.83,
    "3. Predict in the GUI",
    "X = build_features(form_values)\nclass_id = model.predict(X)[0]\nprobabilities = model.predict_proba(X)[0]",
    "The GUI validates inputs, applies saved encoders and scaling, then returns a VA group and its class probabilities.",
)
add_textbox(
    slide,
    0.65,
    6.72,
    12.03,
    0.24,
    "Short excerpts adapted from preprocess.py, improve_models.py, and gui_app.py",
    10,
    MID,
    False,
    PP_ALIGN.CENTER,
)
add_footer(slide, 9)

prs.save(OUT)
print(OUT)
