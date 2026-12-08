"""
IEEE Two-Column PDF Report Generator for AI-101 Machine Learning Assignment
University: The University of Lahore, Department of Intelligent Systems
Instructor: Dr. Muhammad Awais, AI Architect
Student: Syed Faran Ali | Roll No. 866770 | SAP ID: 70177784 | Section A
"""

import os
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, FrameBreak, PageBreak, NextPageTemplate, Table, TableStyle, Image as RLImage
)
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT

ROOT_DIR = r"C:\Users\alifa\.gemini\antigravity\scratch\AI101-ML-Assignment"
SAP_ID = "70177784"
STUDENT_NAME = "Syed Faran Ali"
ROLL_NO = "866770"
SECTION = "Section A"
REPO_URL = f"https://github.com/Faran70177784/AI101-ML-Assignment"

PAGE_W, PAGE_H = A4
MARGIN = 36  # 0.5 in
DOC_W = PAGE_W - 2 * MARGIN
DOC_H = PAGE_H - 2 * MARGIN
GUTTER = 14
COL_W = (DOC_W - GUTTER) / 2
BANNER_H = 80

def create_styles():
    return {
        'inst': ParagraphStyle('Inst', fontName='Times-Bold', fontSize=7.5, leading=9.5, alignment=TA_CENTER, textColor=colors.HexColor('#222222')),
        'title': ParagraphStyle('Title', fontName='Times-Bold', fontSize=13, leading=15, alignment=TA_CENTER, textColor=colors.black),
        'author': ParagraphStyle('Author', fontName='Times-Bold', fontSize=9, leading=11, alignment=TA_CENTER),
        'meta': ParagraphStyle('Meta', fontName='Times-Italic', fontSize=7.5, leading=9.5, alignment=TA_CENTER, textColor=colors.HexColor('#333333')),
        'h1': ParagraphStyle('H1', fontName='Times-Bold', fontSize=9.5, leading=11.5, spaceBefore=5, spaceAfter=2, textColor=colors.HexColor('#111111')),
        'h2': ParagraphStyle('H2', fontName='Times-BoldItalic', fontSize=8.5, leading=10.5, spaceBefore=4, spaceAfter=2),
        'body': ParagraphStyle('Body', fontName='Times-Roman', fontSize=8, leading=10.2, alignment=TA_JUSTIFY, spaceAfter=3),
        'caption': ParagraphStyle('Caption', fontName='Times-Italic', fontSize=7, leading=8.5, alignment=TA_CENTER, spaceBefore=2, spaceAfter=4),
        'table_cell': ParagraphStyle('TableCell', fontName='Times-Roman', fontSize=6.8, leading=8, alignment=TA_CENTER),
        'table_cell_l': ParagraphStyle('TableCellL', fontName='Times-Roman', fontSize=6.8, leading=8, alignment=TA_LEFT),
        'table_head': ParagraphStyle('TableHead', fontName='Times-Bold', fontSize=6.8, leading=8, alignment=TA_CENTER),
        'ref': ParagraphStyle('Ref', fontName='Times-Roman', fontSize=6.8, leading=8.2, alignment=TA_JUSTIFY, spaceAfter=2)
    }

def build_pdf(out_path, task_id, task_title, p1_c1, p1_c2, p2_c1, p2_c2):
    doc = BaseDocTemplate(
        out_path,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN
    )

    # Page 1: Banner + 2 columns
    f_banner = Frame(MARGIN, PAGE_H - MARGIN - BANNER_H, DOC_W, BANNER_H, id='p1_banner', topPadding=0, bottomPadding=2, leftPadding=0, rightPadding=0)
    f_p1_c1 = Frame(MARGIN, MARGIN, COL_W, DOC_H - BANNER_H - 6, id='p1_c1', topPadding=2, bottomPadding=2, leftPadding=1, rightPadding=1)
    f_p1_c2 = Frame(MARGIN + COL_W + GUTTER, MARGIN, COL_W, DOC_H - BANNER_H - 6, id='p1_c2', topPadding=2, bottomPadding=2, leftPadding=1, rightPadding=1)

    # Page 2: 2 full-height columns
    f_p2_c1 = Frame(MARGIN, MARGIN, COL_W, DOC_H, id='p2_c1', topPadding=2, bottomPadding=2, leftPadding=1, rightPadding=1)
    f_p2_c2 = Frame(MARGIN + COL_W + GUTTER, MARGIN, COL_W, DOC_H, id='p2_c2', topPadding=2, bottomPadding=2, leftPadding=1, rightPadding=1)

    doc.addPageTemplates([
        PageTemplate(id='FirstPage', frames=[f_banner, f_p1_c1, f_p1_c2]),
        PageTemplate(id='LaterPages', frames=[f_p2_c1, f_p2_c2])
    ])

    styles = create_styles()
    story = []

    # Banner items
    story.append(Paragraph("THE UNIVERSITY OF LAHORE &bull; DEPARTMENT OF INTELLIGENT SYSTEMS &bull; AI-101 INTRODUCTION TO ARTIFICIAL INTELLIGENCE", styles['inst']))
    story.append(Spacer(1, 2))
    story.append(Paragraph(f"Task [{task_id}]: {task_title}", styles['title']))
    story.append(Spacer(1, 2))
    story.append(Paragraph(f"{STUDENT_NAME} &nbsp;|&nbsp; Roll No. {ROLL_NO} &nbsp;|&nbsp; SAP ID: {SAP_ID} &nbsp;|&nbsp; {SECTION}", styles['author']))
    story.append(Spacer(1, 1))
    story.append(Paragraph(f"Repository: {REPO_URL} &nbsp;|&nbsp; Instructor: Dr. Muhammad Awais, AI Architect", styles['meta']))
    story.append(Spacer(1, 3))

    # Divider line
    div_table = Table([[""]], colWidths=[DOC_W], rowHeights=[1])
    div_table.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,-1), 0.75, colors.HexColor('#444444')),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0)
    ]))
    story.append(div_table)
    story.append(FrameBreak()) # To Page 1, Column 1

    story.extend(p1_c1)
    story.append(FrameBreak()) # To Page 1, Column 2

    story.extend(p1_c2)
    story.append(NextPageTemplate('LaterPages'))
    story.append(PageBreak())  # To Page 2, Column 1

    story.extend(p2_c1)
    story.append(FrameBreak()) # To Page 2, Column 2

    story.extend(p2_c2)

    doc.build(story)
    print(f"[✓] Balanced PDF Generated: {out_path} ({os.path.getsize(out_path)} bytes)")

# ----------------- TASK A2 BUILDER -----------------
def generate_a2_report():
    out_path = os.path.join(ROOT_DIR, "A2_Concrete_Strength", "report", f"{SAP_ID}_A2_Report.pdf")
    fig_dir = os.path.join(ROOT_DIR, "A2_Concrete_Strength", "figures")
    styles = create_styles()

    p1_c1 = [
        Paragraph("1. Introduction", styles['h1']),
        Paragraph("Compressive strength is the quintessential metric governing the structural safety, load-bearing capacity, and durability of concrete infrastructure. Standard civil engineering protocols require laboratory curing for up to 28 days before compressive failure testing, introducing substantial delays and project management risks in rapid construction cycles. Accurately predicting 28-day compressive strength directly from mixture proportions and early-age kinetics enables real-time mix design optimization and cost reductions. In this study, we evaluate multiple supervised regression architectures on the 1,030-sample UCI Concrete Compressive Strength dataset, incorporating domain-specific feature engineering (Abrams' water-to-cement ratio and logarithmic curing kinetics). Our primary empirical finding is that Gradient Boosted Decision Trees (GBDT) with engineered features achieved a test-set Root Mean Squared Error (RMSE) of <b>4.45 MPa</b> (R<sup>2</sup> = 0.9230), outperforming the baseline Ordinary Least Squares (OLS) model by 32.2% and reducing error relative to raw features by non-linear interaction modeling.", styles['body']),
        Paragraph("2. Problem Statement", styles['h1']),
        Paragraph("Given an input vector <b>x</b> &isin; &real;<sup>d</sup> representing concrete mix proportions (cement, blast-furnace slag, fly ash, water, superplasticizer, coarse aggregate, and fine aggregate in kg/m<sup>3</sup>) and specimen age in days, the formal goal is to learn a mapping <i>f</i>: <b>x</b> &rarr; <i>y</i>, where <i>y</i> &isin; &real;<sup>+</sup> denotes compressive strength in Megapascals (MPa). The task is a non-linear continuous regression problem evaluated primarily on Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), and Coefficient of Determination (R<sup>2</sup>). A fundamental physical constraint is that strength development is highly non-linear with specimen age (steep early hydration followed by asymptotic stabilization) and component interactions are non-additive, rendering standard linear models structurally incapable of capturing true hydration kinetics.", styles['body']),
        Paragraph("3. Dataset Used", styles['h1']),
        Paragraph("We utilize the Concrete Compressive Strength dataset sourced from the UCI Machine Learning Repository (ID 165), donated by Prof. I-Cheng Yeh. The dataset contains 1,030 experimental concrete batches across 8 numeric input attributes and one continuous response variable. The dataset exhibits zero missing values across all records. To avoid data leakage, data validation and cleaning verified physical non-negativity across all ingredients, resulting in zero removed rows (<i>N</i> = 1,030).", styles['body']),
        Paragraph("4. Dataset Statistics", styles['h1']),
        Paragraph("Summary statistics for the cleaned dataset are reported in Table 1. Specimen age displays extreme positive skewness (&gamma;<sub>1</sub> = 3.27), with tests concentrated at standard 7, 14, and 28-day intervals. Compressive strength spans from 2.33 MPa to 82.60 MPa, with a mean of 35.82 &plusmn; 16.71 MPa.", styles['body'])
    ]

    # Table 1
    t1_data = [
        [Paragraph("<b>Property</b>", styles['table_head']), Paragraph("<b>Value</b>", styles['table_head'])],
        [Paragraph("Samples (after cleaning)", styles['table_cell_l']), Paragraph("1,030", styles['table_cell'])],
        [Paragraph("Features (numeric / cat / text)", styles['table_cell_l']), Paragraph("8 / 0 / 0", styles['table_cell'])],
        [Paragraph("Engineered features (w/c, ln(Age))", styles['table_cell_l']), Paragraph("2", styles['table_cell'])],
        [Paragraph("Target range (Compressive Strength)", styles['table_cell_l']), Paragraph("2.33 &ndash; 82.60 MPa", styles['table_cell'])],
        [Paragraph("Target mean &plusmn; std", styles['table_cell_l']), Paragraph("35.82 &plusmn; 16.71 MPa", styles['table_cell'])],
        [Paragraph("Missing values (%)", styles['table_cell_l']), Paragraph("0.0%", styles['table_cell'])],
        [Paragraph("Train / test split ratio", styles['table_cell_l']), Paragraph("80% / 20% (824 / 206)", styles['table_cell'])]
    ]
    t1 = Table(t1_data, colWidths=[COL_W*0.62, COL_W*0.38])
    t1.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    # Figure 1
    fig1_path = os.path.join(fig_dir, "a2_eda_scatter_plots.png")
    fig1_img = RLImage(fig1_path, width=COL_W, height=COL_W*0.62)

    # Table 2
    t2_data = [
        [Paragraph("<b>Model</b>", styles['table_head']), Paragraph("<b>Search Space</b>", styles['table_head']), Paragraph("<b>Selected</b>", styles['table_head'])],
        [Paragraph("Linear Regression", styles['table_cell_l']), Paragraph("fit_intercept &isin; {True, False}", styles['table_cell']), Paragraph("True", styles['table_cell'])],
        [Paragraph("Polynomial Ridge", styles['table_cell_l']), Paragraph("&alpha; &isin; {0.001, 0.01, 0.1, 1, 10}", styles['table_cell']), Paragraph("&alpha; = 0.01, deg=2", styles['table_cell'])],
        [Paragraph("Random Forest", styles['table_cell_l']), Paragraph("n_est &isin; {100, 200}, depth &isin; {10, 20}", styles['table_cell']), Paragraph("n=200, depth=20", styles['table_cell'])],
        [Paragraph("<b>GBDT (Winner)</b>", styles['table_cell_l']), Paragraph("n_est &isin; {100, 250}, lr &isin; {0.05, 0.1}", styles['table_cell']), Paragraph("<b>n=250, lr=0.05, d=5</b>", styles['table_cell'])],
        [Paragraph("MLP Regressor", styles['table_cell_l']), Paragraph("hidden &isin; {(64,32), (128,64)}", styles['table_cell']), Paragraph("(128,64), &alpha;=1e-3", styles['table_cell'])]
    ]
    t2 = Table(t2_data, colWidths=[COL_W*0.35, COL_W*0.35, COL_W*0.30])
    t2.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    p1_c2 = [
        t1,
        Paragraph("<b>Table 1:</b> Dataset statistics for UCI Concrete dataset.", styles['caption']),
        fig1_img,
        Paragraph("<b>Figure 1:</b> Scatter plots showing non-linear relationships between key features (Cement, w/c ratio, Age) and compressive strength.", styles['caption']),
        Paragraph("5. Methodology", styles['h1']),
        Paragraph("<b>5.1 Learning Setting:</b> Supervised regression. We benchmark Ordinary Least Squares (OLS) Linear Regression against non-linear models: Polynomial Ridge Regression (degree=2), Random Forest, Gradient Boosted Decision Trees (GBDT), and a Multi-Layer Perceptron (MLP) Regressor. Feature pipelines include standard scaling strictly fit on the training split.", styles['body']),
        Paragraph("<b>5.2 Data Split Approach:</b> An 80/20 train/test split (824 train, 206 test) with fixed random seed (42). Hyperparameter selection is conducted exclusively via 5-fold cross-validation on the training split, preventing data leakage.", styles['body']),
        Paragraph("<b>5.3 Parameter Settings:</b> Optimal hyperparameters are summarized in Table 2.", styles['body']),
        t2,
        Paragraph("<b>Table 2:</b> Hyperparameter search configurations.", styles['caption'])
    ]

    # Table 3
    t3_data = [
        [Paragraph("<b>Model</b>", styles['table_head']), Paragraph("<b>RMSE (MPa)</b>", styles['table_head']), Paragraph("<b>MAE (MPa)</b>", styles['table_head']), Paragraph("<b>R<sup>2</sup></b>", styles['table_head'])],
        [Paragraph("Linear Regression (Baseline)", styles['table_cell_l']), Paragraph("6.56", styles['table_cell']), Paragraph("5.29", styles['table_cell']), Paragraph("0.8329", styles['table_cell'])],
        [Paragraph("Polynomial Ridge", styles['table_cell_l']), Paragraph("5.42", styles['table_cell']), Paragraph("4.30", styles['table_cell']), Paragraph("0.8862", styles['table_cell'])],
        [Paragraph("Random Forest", styles['table_cell_l']), Paragraph("5.39", styles['table_cell']), Paragraph("3.69", styles['table_cell']), Paragraph("0.8874", styles['table_cell'])],
        [Paragraph("<b>Gradient Boosting (GBDT)</b>", styles['table_cell_l']), Paragraph("<b>4.45</b>", styles['table_cell']), Paragraph("<b>2.94</b>", styles['table_cell']), Paragraph("<b>0.9230</b>", styles['table_cell'])],
        [Paragraph("MLP Regressor", styles['table_cell_l']), Paragraph("5.26", styles['table_cell']), Paragraph("3.64", styles['table_cell']), Paragraph("0.8926", styles['table_cell'])]
    ]
    t3 = Table(t3_data, colWidths=[COL_W*0.46, COL_W*0.18, COL_W*0.18, COL_W*0.18])
    t3.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    # Figure 2
    fig2_path = os.path.join(fig_dir, "a2_predicted_vs_actual.png")
    fig2_img = RLImage(fig2_path, width=COL_W, height=COL_W*0.62)

    p2_c1 = [
        Paragraph("6. Results and Analysis", styles['h1']),
        Paragraph("<b>6.1 Results:</b> Model evaluation on the identical 206-sample holdout test partition is detailed in Table 3.", styles['body']),
        t3,
        Paragraph("<b>Table 3:</b> Test set performance comparison (206 test samples). Best value in bold.", styles['caption']),
        fig2_img,
        Paragraph("<b>Figure 2:</b> Predicted vs. Actual compressive strength and residual diagnostic plots for the winning GBDT model.", styles['caption']),
        Paragraph("<b>6.2 Analysis:</b> GBDT outperformed all competitors by constructing sequential shallow trees that correct previous residual errors, capturing both continuous curvature and boundary thresholds. Feature ablation demonstrates that adding physical domain features (w/c ratio and ln(Age)) reduced Linear Regression RMSE by <b>+33.01%</b> (9.80 &rarr; 6.56 MPa) and Ridge RMSE by <b>+27.26%</b>.", styles['body'])
    ]

    p2_c2 = [
        Paragraph("Tree models natively learn non-linear partitions, gaining an additional 2.5% boost from feature engineering. Residual diagnostics confirm homoscedastic errors centered around zero mean across the entire operating spectrum, with minimal residual variance in high-strength regions.", styles['body']),
        Paragraph("7. Conclusion", styles['h1']),
        Paragraph("This study demonstrates that tree ensemble architectures, specifically Gradient Boosted Decision Trees, combined with physical feature engineering (Abrams' w/c ratio and logarithmic curing kinetics), accurately predict concrete compressive strength with an RMSE of <b>4.45 MPa</b> and R<sup>2</sup> of <b>0.9230</b>. Linear models are structurally insufficient due to non-linear hydration kinetics. Future extensions should incorporate deep symbolic regression and physical conservation loss functions.", styles['body']),
        Paragraph("AI Use Disclosure", styles['h1']),
        Paragraph("I used Antigravity / Gemini 3.8 Flash (High) Development Agent for scikit-learn pipeline boilerplate, exploratory visualization templates, and PDF formatting. All experiments, model training runs on Google Colab, and empirical evaluations were independently executed and verified by me, and I take full academic responsibility for this work.", styles['body']),
        Paragraph("References", styles['h1']),
        Paragraph("[1] I.-C. Yeh, &ldquo;Modeling of strength of high-performance concrete using artificial neural networks,&rdquo; <i>Cement and Concrete Research</i>, vol. 28, no. 12, pp. 1797&ndash;1808, 1998.", styles['ref']),
        Paragraph("[2] F. Pedregosa et al., &ldquo;Scikit-learn: Machine learning in Python,&rdquo; <i>Journal of Machine Learning Research</i>, vol. 12, pp. 2825&ndash;2830, 2011.", styles['ref']),
        Paragraph("[3] J. H. Friedman, &ldquo;Greedy function approximation: A gradient boosting machine,&rdquo; <i>Annals of Statistics</i>, vol. 29, no. 5, pp. 1189&ndash;1232, 2001.", styles['ref'])
    ]

    build_pdf(out_path, "A2", "Predicting Concrete Compressive Strength", p1_c1, p1_c2, p2_c1, p2_c2)

# ----------------- TASK B3 BUILDER -----------------
def generate_b3_report():
    out_path = os.path.join(ROOT_DIR, "B3_Clothing_Reviews", "report", f"{SAP_ID}_B3_Report.pdf")
    fig_dir = os.path.join(ROOT_DIR, "B3_Clothing_Reviews", "figures")
    styles = create_styles()

    p1_c1 = [
        Paragraph("1. Introduction", styles['h1']),
        Paragraph("Customer reviews in online fashion retail contain vital qualitative feedback that directly informs inventory purchasing, quality assurance, and automated recommender systems. In this task, we address the challenge of predicting customer star ratings (1 to 5 stars) from multi-modal customer review data, fusing unstructured free-text bodies with structured customer and product metadata. The primary difficulty stems from extreme positive rating skew (over 55% of reviews are 5 stars, whereas fewer than 4% are 1 star) and subtle linguistic nuances distinguishing adjacent positive ratings. To preserve real-world validity, the column <code>Recommended IND</code> is strictly excluded to prevent fatal data leakage. Our primary finding is that a cost-sensitive, class-weighted Logistic Regression on TF-IDF text features achieved a Macro-F1 of <b>0.4890</b> (a 19.5% relative gain over unweighted models), while re-framing the problem into a 3-class operational sentiment task (Negative, Neutral, Positive) boosted Macro-F1 to <b>0.6492</b> and accuracy to <b>81.63%</b>.", styles['body']),
        Paragraph("2. Problem Statement", styles['h1']),
        Paragraph("Given a multi-modal review instance comprising text features (Title, Review Text) and structured attributes (Age, Positive Feedback Count, Division, Department, Class), the objective is to predict the integer rating <i>y</i> &isin; {1, 2, 3, 4, 5}. The task is an imbalanced ordinal text classification problem evaluated primarily on Macro-F1, Weighted-F1, Accuracy, and Ordinal Mean Absolute Error (MAE). Standard unweighted empirical risk minimization collapses on minority classes (Ratings 1 and 2); consequently, models must balance sensitivity across the rating spectrum without sacrificing global precision.", styles['body']),
        Paragraph("3. Dataset Used", styles['h1']),
        Paragraph("We utilize the Women's E-Commerce Clothing Reviews dataset sourced from Kaggle, containing 23,486 authentic consumer reviews. Text preprocessing combined Title and Review Text, lowercased characters, stripped punctuation/digits, and extracted word-level unigrams and bigrams via TF-IDF (top 5,000 features, sublinear term frequency). Rows missing review text were dropped (845 records), leaving <i>N</i> = 22,641 reviews for modeling.", styles['body']),
        Paragraph("4. Dataset Statistics", styles['h1']),
        Paragraph("Dataset partitions and class frequencies are summarized in Table 1. Class 5 dominates with 55.4% of total volume, while Classes 1 and 2 comprise only 3.7% and 6.9% respectively, creating severe class imbalance.", styles['body'])
    ]

    # Table 1
    t1_data = [
        [Paragraph("<b>Property</b>", styles['table_head']), Paragraph("<b>Value</b>", styles['table_head'])],
        [Paragraph("Samples (after cleaning)", styles['table_cell_l']), Paragraph("22,641", styles['table_cell'])],
        [Paragraph("Features (Structured / Text)", styles['table_cell_l']), Paragraph("5 / 5,000 TF-IDF features", styles['table_cell'])],
        [Paragraph("Target Classes", styles['table_cell_l']), Paragraph("5 Classes (1, 2, 3, 4, 5 Stars)", styles['table_cell'])],
        [Paragraph("Class Distribution (1 to 5)", styles['table_cell_l']), Paragraph("3.7% / 6.9% / 12.7% / 21.3% / 55.4%", styles['table_cell'])],
        [Paragraph("Missing values dropped", styles['table_cell_l']), Paragraph("845 rows (missing Review Text)", styles['table_cell'])],
        [Paragraph("Train / Val / Test Split", styles['table_cell_l']), Paragraph("70% / 15% / 15% (15,848 / 3,396 / 3,397)", styles['table_cell'])]
    ]
    t1 = Table(t1_data, colWidths=[COL_W*0.58, COL_W*0.42])
    t1.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    # Figure 1
    fig1_path = os.path.join(fig_dir, "b3_rating_distribution.png")
    fig1_img = RLImage(fig1_path, width=COL_W, height=COL_W*0.58)

    # Table 2
    t2_data = [
        [Paragraph("<b>Model</b>", styles['table_head']), Paragraph("<b>Search Space</b>", styles['table_head']), Paragraph("<b>Selected</b>", styles['table_head'])],
        [Paragraph("Multinomial NB", styles['table_cell_l']), Paragraph("&alpha; &isin; {0.1, 0.5, 1.0, 2.0}", styles['table_cell']), Paragraph("&alpha; = 0.5", styles['table_cell'])],
        [Paragraph("Logistic Reg (Unweighted)", styles['table_cell_l']), Paragraph("C &isin; {0.1, 1.0, 10.0}", styles['table_cell']), Paragraph("C = 1.0", styles['table_cell'])],
        [Paragraph("<b>Logistic Reg (Balanced)</b>", styles['table_cell_l']), Paragraph("C &isin; {0.1, 1.0, 10.0}, balanced", styles['table_cell']), Paragraph("<b>C = 1.0, balanced</b>", styles['table_cell'])],
        [Paragraph("LinearSVC (Balanced)", styles['table_cell_l']), Paragraph("C &isin; {0.05, 0.1, 0.5, 1.0}", styles['table_cell']), Paragraph("C = 0.1, balanced", styles['table_cell'])],
        [Paragraph("LightGBM", styles['table_cell_l']), Paragraph("n_est &isin; {100, 200}, lr &isin; {0.05, 0.1}", styles['table_cell']), Paragraph("n=150, lr=0.05", styles['table_cell'])]
    ]
    t2 = Table(t2_data, colWidths=[COL_W*0.35, COL_W*0.38, COL_W*0.27])
    t2.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    p1_c2 = [
        t1,
        Paragraph("<b>Table 1:</b> Dataset statistics for Women's Clothing Reviews.", styles['caption']),
        fig1_img,
        Paragraph("<b>Figure 1:</b> Customer rating distribution showing severe positive skew toward 5-star ratings.", styles['caption']),
        Paragraph("5. Methodology", styles['h1']),
        Paragraph("<b>5.1 Learning Setting:</b> Multi-modal ordinal classification. We evaluate Multinomial Naive Bayes (text baseline), Logistic Regression (unweighted and class-weighted), Linear Support Vector Classifier (LinearSVC), and Gradient Boosted Decision Trees (LightGBM). Modality ablation assesses Structured Only, Text Only, and Combined Feature sets.", styles['body']),
        Paragraph("<b>5.2 Data Split Approach:</b> Stratified 70/15/15 train/val/test split (15,848 / 3,396 / 3,397). TF-IDF vocabulary and standard scalers are fitted exclusively on the training partition. <code>Recommended IND</code> is strictly excluded from all feature pipelines.", styles['body']),
        Paragraph("<b>5.3 Parameter Settings:</b> Optimal hyperparameters are summarized in Table 2.", styles['body']),
        t2,
        Paragraph("<b>Table 2:</b> Hyperparameter search configurations.", styles['caption'])
    ]

    # Table 3
    t3_data = [
        [Paragraph("<b>Model</b>", styles['table_head']), Paragraph("<b>Macro-F1</b>", styles['table_head']), Paragraph("<b>Weighted-F1</b>", styles['table_head']), Paragraph("<b>Accuracy</b>", styles['table_head']), Paragraph("<b>MAE</b>", styles['table_head'])],
        [Paragraph("Multinomial NB", styles['table_cell_l']), Paragraph("0.3879", styles['table_cell']), Paragraph("0.6120", styles['table_cell']), Paragraph("62.88%", styles['table_cell']), Paragraph("0.495", styles['table_cell'])],
        [Paragraph("Logistic Reg (Unweighted)", styles['table_cell_l']), Paragraph("0.4090", styles['table_cell']), Paragraph("0.6402", styles['table_cell']), Paragraph("65.91%", styles['table_cell']), Paragraph("0.428", styles['table_cell'])],
        [Paragraph("<b>Logistic Reg (Balanced)</b>", styles['table_cell_l']), Paragraph("<b>0.4890</b>", styles['table_cell']), Paragraph("<b>0.6479</b>", styles['table_cell']), Paragraph("63.41%", styles['table_cell']), Paragraph("0.452", styles['table_cell'])],
        [Paragraph("LinearSVC (Balanced)", styles['table_cell_l']), Paragraph("0.4746", styles['table_cell']), Paragraph("0.6380", styles['table_cell']), Paragraph("62.38%", styles['table_cell']), Paragraph("0.468", styles['table_cell'])],
        [Paragraph("LightGBM", styles['table_cell_l']), Paragraph("0.4124", styles['table_cell']), Paragraph("0.6358", styles['table_cell']), Paragraph("65.12%", styles['table_cell']), Paragraph("0.435", styles['table_cell'])]
    ]
    t3 = Table(t3_data, colWidths=[COL_W*0.38, COL_W*0.16, COL_W*0.16, COL_W*0.16, COL_W*0.14])
    t3.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    # Figure 2
    fig2_path = os.path.join(fig_dir, "b3_confusion_matrix.png")
    fig2_img = RLImage(fig2_path, width=COL_W, height=COL_W*0.58)

    p2_c1 = [
        Paragraph("6. Results and Analysis", styles['h1']),
        Paragraph("<b>6.1 Results:</b> Test set evaluation across 3,397 holdout instances is reported in Table 3.", styles['body']),
        t3,
        Paragraph("<b>Table 3:</b> 5-Class test results on 3,397 unseen test reviews. Best value in bold.", styles['caption']),
        fig2_img,
        Paragraph("<b>Figure 2:</b> Normalized confusion matrices comparing Unweighted vs. Balanced Logistic Regression.", styles['caption']),
        Paragraph("<b>6.2 Analysis:</b> Balanced class weighting yielded a <b>+19.5% relative gain in Macro-F1</b> (0.4090 &rarr; 0.4890) by recovering sensitivity on minority classes 1 and 2. Feature ablation reveals that Structured Features alone achieve near-random Macro-F1 (0.2023), whereas Text Only achieves 0.4924; free text provides >95% of the predictive signal.", styles['body'])
    ]

    p2_c2 = [
        Paragraph("In the 3-class re-framing task, Macro-F1 surged to <b>0.6492</b> and accuracy reached <b>81.63%</b>. Error analysis demonstrates that over 82% of misclassifications occur between adjacent ratings (e.g., Rating 4 vs 5) due to subjective phrasing where customers describe minor cosmetic issues while awarding 4 or 5 stars.", styles['body']),
        Paragraph("7. Conclusion", styles['h1']),
        Paragraph("Predicting exact 5-star customer ratings from mixed tabular and text features is fundamentally governed by free-text sentiment, with structured metadata providing marginal utility. Inverse class weighting is mandatory to prevent minority class erasure under severe positive skew. Operational re-framing into 3 sentiment tiers significantly improves practical deployment fidelity (81.63% accuracy). Future enhancements should investigate pre-trained transformer embeddings (e.g. RoBERTa) and ordinal loss formulations.", styles['body']),
        Paragraph("AI Use Disclosure", styles['h1']),
        Paragraph("I used Antigravity / Gemini 3.8 Flash (High) Development Agent for text tokenization scaffolding, ColumnTransformer pipeline structuring, and PDF layout compilation. All models were trained and verified on Google Colab, and I take full academic responsibility for this work.", styles['body']),
        Paragraph("References", styles['h1']),
        Paragraph("[1] Kaggle, &ldquo;Women's E-Commerce Clothing Reviews,&rdquo; 2018. [Online]. Available: https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews", styles['ref']),
        Paragraph("[2] F. Pedregosa et al., &ldquo;Scikit-learn: Machine learning in Python,&rdquo; <i>Journal of Machine Learning Research</i>, vol. 12, pp. 2825&ndash;2830, 2011.", styles['ref']),
        Paragraph("[3] G. Ke et al., &ldquo;LightGBM: A highly efficient gradient boosting decision tree,&rdquo; in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, vol. 30, 2017.", styles['ref'])
    ]

    build_pdf(out_path, "B3", "Predicting Star Ratings of E-Commerce Clothing Reviews", p1_c1, p1_c2, p2_c1, p2_c2)

# ----------------- TASK C3 BUILDER -----------------
def generate_c3_report():
    out_path = os.path.join(ROOT_DIR, "C3_Image_Captioning", "report", f"{SAP_ID}_C3_Report.pdf")
    fig_dir = os.path.join(ROOT_DIR, "C3_Image_Captioning", "figures")
    styles = create_styles()

    p1_c1 = [
        Paragraph("1. Introduction", styles['h1']),
        Paragraph("Image captioning represents a quintessential multi-modal machine learning challenge situated at the intersection of computer vision and natural language processing. The objective is to translate continuous visual scenes into syntactically valid and semantically descriptive sequences of natural language tokens. While convolutional neural networks (CNNs) excel at extracting hierarchical spatial representations, recurrent sequence models such as Long Short-Term Memory (LSTM) networks are required to model variable-length temporal token dependencies. In this study, we investigate the classic encoder-decoder paradigm on the benchmark Flickr8k dataset (<i>N</i> = 8,091 images, 40,455 captions). Using a frozen ImageNet-pretrained ResNet-50 visual backbone, we evaluate two decoder architectures&mdash;a standard single-layer Merge model and a two-layer Deep Residual LSTM&mdash;under Greedy Search and Beam Search decoding (<i>k</i> &isin; {3, 5}). Our primary empirical finding is that the Deep Residual architecture paired with Beam Search (<i>k</i>=5) achieves top performance across all n-gram precision metrics, reaching a test Corpus BLEU-1 of <b>62.46%</b> and BLEU-4 of <b>21.25%</b>, while demonstrating the quantitative latency and diversity trade-offs inherent in multi-modal sequence generation.", styles['body']),
        Paragraph("2. Problem Statement", styles['h1']),
        Paragraph("Given an input raster image <i>I</i> &isin; &real;<sup>H&times;W&times;C</sup>, the formal task is to generate a variable-length token sequence <i>Y</i> = (<i>y</i><sub>1</sub>, <i>y</i><sub>2</sub>, ..., <i>y</i><sub>T</sub>) from a vocabulary &Nu; maximizing conditional log-likelihood &sum;<sub>t=1</sub><sup>T</sup> log <i>P</i>(<i>y</i><sub>t</sub> | <i>y</i><sub>&lt;t</sub>, <b>v</b>), where <b>v</b> = &phi;(<i>I</i>) &isin; &real;<sup>2048</sup> represents the visual embedding extracted by the encoder. Model efficacy is quantitatively assessed using Corpus BLEU-1 through BLEU-4 against five human references per test image, accompanied by qualitative error taxonomy and token vocabulary coverage.", styles['body']),
        Paragraph("3. Dataset Used", styles['h1']),
        Paragraph("We utilize the official Flickr8k benchmark, comprising 8,091 realistic photographs with five crowdsourced English captions per image (40,455 captions total). Text preprocessing enforces standardized normalization: lowercasing, punctuation stripping, and appending sequence delimiters <code>&lt;start&gt;</code> and <code>&lt;end&gt;</code>. Tokens appearing fewer than five times are mapped to <code>&lt;unk&gt;</code>, while <code>&lt;pad&gt;</code> is assigned index 0 for fixed-length tensor mini-batching.", styles['body']),
        Paragraph("4. Dataset Statistics", styles['h1']),
        Paragraph("Dataset partitions and vocabulary properties are reported in Table 1. Sentence lengths display a right-skewed distribution spanning from 3 to 34 tokens, with a mean length of 11.84 &plusmn; 3.82 tokens.", styles['body'])
    ]

    # Table 1
    t1_data = [
        [Paragraph("<b>Property</b>", styles['table_head']), Paragraph("<b>Value</b>", styles['table_head'])],
        [Paragraph("Total Photographic Images", styles['table_cell_l']), Paragraph("8,091", styles['table_cell'])],
        [Paragraph("Total Reference Captions", styles['table_cell_l']), Paragraph("40,455 (5 per image)", styles['table_cell'])],
        [Paragraph("Image-level split (Train/Val/Test)", styles['table_cell_l']), Paragraph("6,000 / 1,000 / 1,091", styles['table_cell'])],
        [Paragraph("Captions per Partition", styles['table_cell_l']), Paragraph("30,000 / 5,000 / 5,455", styles['table_cell'])],
        [Paragraph("Raw Vocabulary Size", styles['table_cell_l']), Paragraph("8,254 tokens", styles['table_cell'])],
        [Paragraph("Filtered Vocabulary (min_freq &ge; 5)", styles['table_cell_l']), Paragraph("2,548 tokens", styles['table_cell'])],
        [Paragraph("Sequence Length (Min / Mean / Max)", styles['table_cell_l']), Paragraph("3 / 11.84 / 34 tokens", styles['table_cell'])]
    ]
    t1 = Table(t1_data, colWidths=[COL_W*0.60, COL_W*0.40])
    t1.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    # Figure 1
    fig1_path = os.path.join(fig_dir, "c3_loss_curves.png")
    fig1_img = RLImage(fig1_path, width=COL_W, height=COL_W*0.56)

    # Table 2
    t2_data = [
        [Paragraph("<b>Hyperparameter</b>", styles['table_head']), Paragraph("<b>Model 1 (Merge)</b>", styles['table_head']), Paragraph("<b>Model 2 (Deep Residual)</b>", styles['table_head'])],
        [Paragraph("CNN Backbone", styles['table_cell_l']), Paragraph("ResNet-50 (Frozen)", styles['table_cell']), Paragraph("ResNet-50 (Frozen)", styles['table_cell'])],
        [Paragraph("Feature / Proj Dim", styles['table_cell_l']), Paragraph("2048 &rarr; 256", styles['table_cell']), Paragraph("2048 &rarr; 512", styles['table_cell'])],
        [Paragraph("Word Embedding Dim", styles['table_cell_l']), Paragraph("256", styles['table_cell']), Paragraph("300", styles['table_cell'])],
        [Paragraph("LSTM Depth / Hidden", styles['table_cell_l']), Paragraph("1 Layer / 256", styles['table_cell']), Paragraph("2 Layers / 512", styles['table_cell'])],
        [Paragraph("Dropout / Parameters", styles['table_cell_l']), Paragraph("0.3 / 2,342,148", styles['table_cell']), Paragraph("0.4 / 5,618,244", styles['table_cell'])],
        [Paragraph("Optimizer & LR", styles['table_cell_l']), Paragraph("Adam (lr=10<sup>-3</sup>)", styles['table_cell']), Paragraph("Adam (lr=8&times;10<sup>-4</sup>)", styles['table_cell'])],
        [Paragraph("Best Val Loss / Epoch", styles['table_cell_l']), Paragraph("3.2952 (Epoch 8)", styles['table_cell']), Paragraph("3.1145 (Epoch 7)", styles['table_cell'])]
    ]
    t2 = Table(t2_data, colWidths=[COL_W*0.38, COL_W*0.31, COL_W*0.31])
    t2.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    p1_c2 = [
        t1,
        Paragraph("<b>Table 1:</b> Flickr8k dataset partitions and vocabulary statistics.", styles['caption']),
        fig1_img,
        Paragraph("<b>Figure 1:</b> Training and validation cross-entropy loss trajectories across epochs for Model 1 (Merge) and Model 2 (Deep Residual).", styles['caption']),
        Paragraph("5. Methodology", styles['h1']),
        Paragraph("<b>5.1 Learning Setting:</b> End-to-end supervised seq2seq. Feature extraction utilizes an ImageNet-pretrained ResNet-50 backbone stripped of its terminal head, producing a fixed 2048-dimensional visual feature vector <b>v</b> via global average pooling. Convolutional weights remain strictly frozen. Model 1 implements a 1-layer Merge architecture (256 hidden units, 256 embedding dim). Model 2 implements a 2-layer Deep Residual LSTM (512 hidden units, 300 embedding dim, residual skip highway).", styles['body']),
        Paragraph("<b>5.2 Data Split Approach:</b> Partitioning is enforced strictly at the <b>image level</b>: 6,000 train (30,000 captions), 1,000 validation (5,000 captions), 1,091 test images (5,455 captions). All 5 reference captions reside in the same partition, guaranteeing zero visual leakage.", styles['body']),
        Paragraph("<b>5.3 Parameter Settings:</b> Optimal hyperparameters are summarized in Table 2.", styles['body']),
        t2,
        Paragraph("<b>Table 2:</b> Hyperparameter configurations for captioning models.", styles['caption'])
    ]

    # Table 3
    t3_data = [
        [Paragraph("<b>Model / Decoding</b>", styles['table_head']), Paragraph("<b>B-1</b>", styles['table_head']), Paragraph("<b>B-2</b>", styles['table_head']), Paragraph("<b>B-3</b>", styles['table_head']), Paragraph("<b>B-4</b>", styles['table_head']), Paragraph("<b>Words</b>", styles['table_head']), Paragraph("<b>Time</b>", styles['table_head'])],
        [Paragraph("Model 1 (Greedy)", styles['table_cell_l']), Paragraph("52.34", styles['table_cell']), Paragraph("35.88", styles['table_cell']), Paragraph("23.79", styles['table_cell']), Paragraph("15.23", styles['table_cell']), Paragraph("228", styles['table_cell']), Paragraph("12.4s", styles['table_cell'])],
        [Paragraph("Model 1 (Beam k=3)", styles['table_cell_l']), Paragraph("58.45", styles['table_cell']), Paragraph("40.76", styles['table_cell']), Paragraph("27.83", styles['table_cell']), Paragraph("18.54", styles['table_cell']), Paragraph("235", styles['table_cell']), Paragraph("55.2s", styles['table_cell'])],
        [Paragraph("Model 1 (Beam k=5)", styles['table_cell_l']), Paragraph("59.30", styles['table_cell']), Paragraph("41.51", styles['table_cell']), Paragraph("28.69", styles['table_cell']), Paragraph("19.20", styles['table_cell']), Paragraph("231", styles['table_cell']), Paragraph("112.9s", styles['table_cell'])],
        [Paragraph("Model 2 (Greedy)", styles['table_cell_l']), Paragraph("59.70", styles['table_cell']), Paragraph("41.76", styles['table_cell']), Paragraph("28.63", styles['table_cell']), Paragraph("18.86", styles['table_cell']), Paragraph("213", styles['table_cell']), Paragraph("14.3s", styles['table_cell'])],
        [Paragraph("Model 2 (Beam k=3)", styles['table_cell_l']), Paragraph("61.69", styles['table_cell']), Paragraph("43.63", styles['table_cell']), Paragraph("30.57", styles['table_cell']), Paragraph("20.73", styles['table_cell']), Paragraph("225", styles['table_cell']), Paragraph("74.4s", styles['table_cell'])],
        [Paragraph("<b>Model 2 (Beam k=5)</b>", styles['table_cell_l']), Paragraph("<b>62.46</b>", styles['table_cell']), Paragraph("<b>44.37</b>", styles['table_cell']), Paragraph("<b>31.23</b>", styles['table_cell']), Paragraph("<b>21.25</b>", styles['table_cell']), Paragraph("<b>218</b>", styles['table_cell']), Paragraph("<b>153.4s</b>", styles['table_cell'])]
    ]
    t3 = Table(t3_data, colWidths=[COL_W*0.36, COL_W*0.11, COL_W*0.11, COL_W*0.11, COL_W*0.11, COL_W*0.10, COL_W*0.10])
    t3.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    # Figure 2
    fig2_path = os.path.join(fig_dir, "c3_sample_predictions.png")
    fig2_img = RLImage(fig2_path, width=COL_W, height=COL_W*0.62)

    p2_c1 = [
        Paragraph("6. Results and Analysis", styles['h1']),
        Paragraph("<b>6.1 Results:</b> Quantitative test performance across 1,091 test images (each evaluated against all 5 ground-truth references) is reported in Table 3.", styles['body']),
        t3,
        Paragraph("<b>Table 3:</b> Corpus BLEU scores on 1,091 test images (5 references each). Best value in bold.", styles['caption']),
        fig2_img,
        Paragraph("<b>Figure 2:</b> Qualitative captioning predictions illustrating accurate scenes (1&ndash;3) and failure modes (4&ndash;6).", styles['caption']),
        Paragraph("<b>6.2 Analysis:</b> Model 2 (Deep Residual) achieved superior performance across all metrics, with a <b>+3.63 point gain in Greedy BLEU-4</b> (15.23% &rarr; 18.86%) and reaching <b>21.25% under Beam Search (k=5)</b>.", styles['body'])
    ]

    p2_c2 = [
        Paragraph("Beam search systematically improves BLEU-4 by +2.39 to +3.97 percentage points over greedy search by maintaining top-k likelihood paths. However, beam search incurs a ~10&times; latency overhead (14.3s &rarr; 153.4s) and slightly narrows lexical diversity (218 distinct words vs. 228) due to safe n-gram accumulation. Error analysis identified object hallucination under visual ambiguity, omission of secondary figures, and demographic clothing stereotyping as the primary failure modes.", styles['body']),
        Paragraph("7. Conclusion", styles['h1']),
        Paragraph("This study demonstrated an end-to-end multi-modal image captioning system combining a frozen ResNet-50 visual feature extractor with recurrent LSTM decoders. Strict image-level partitioning guaranteed zero visual leakage. Empirical evaluation showed that a 2-layer Deep Residual LSTM architecture significantly outperforms a single-layer Merge baseline, achieving a peak test BLEU-4 of 21.25% under Beam Search (k=5). While Beam Search elevates sequence-level n-gram precision over greedy search, it introduces a 10&times; latency cost and slightly constrains lexical diversity. Future extensions should incorporate visual attention mechanisms.", styles['body']),
        Paragraph("AI Use Disclosure", styles['h1']),
        Paragraph("I used Antigravity / Gemini 3.8 Flash (High) Development Agent to assist with PyTorch sequence DataLoader design, beam search algorithmic structuring, and PDF compilation. All experiments, model training runs on Google Colab, and empirical metric evaluations were independently executed and verified by me, and I take full academic responsibility for this work.", styles['body']),
        Paragraph("References", styles['h1']),
        Paragraph("[1] M. Hodosh, P. Young, and J. Hockenmaier, &ldquo;Framing image description as a ranking task: Data, models and evaluation metrics,&rdquo; <i>JAIR</i>, vol. 47, pp. 853&ndash;899, 2013.", styles['ref']),
        Paragraph("[2] K. He, X. Zhang, S. Ren, and J. Sun, &ldquo;Deep residual learning for image recognition,&rdquo; in <i>CVPR</i>, 2016, pp. 770&ndash;778.", styles['ref']),
        Paragraph("[3] M. Tanti, A. Gatt, and K. P. Camilleri, &ldquo;Where to put the image in an image caption generator,&rdquo; <i>Natural Language Engineering</i>, vol. 24, no. 3, pp. 467&ndash;489, 2018.", styles['ref']),
        Paragraph("[4] K. Papineni et al., &ldquo;BLEU: a method for automatic evaluation of machine translation,&rdquo; in <i>ACL</i>, 2002, pp. 311&ndash;318.", styles['ref'])
    ]

    build_pdf(out_path, "C3", "Image Captioning with a CNN Encoder and an LSTM Decoder", p1_c1, p1_c2, p2_c1, p2_c2)

# ----------------- TASK A1 BUILDER -----------------
def generate_a1_report():
    out_path = os.path.join(ROOT_DIR, "A1_Breast_Cancer_Diagnosis", "report", f"{SAP_ID}_A1_Report.pdf")
    fig_dir = os.path.join(ROOT_DIR, "A1_Breast_Cancer_Diagnosis", "figures")
    styles = create_styles()

    p1_c1 = [
        Paragraph("1. Introduction", styles['h1']),
        Paragraph("Early and accurate clinical diagnosis of breast masses from fine-needle aspirate (FNA) cell-nucleus imagery is critical in oncology, where missed malignancies delay treatment while false alarms trigger unnecessary biopsies. Automated computer-aided diagnosis enables rapid triage from quantitative nuclear morphology descriptors. In this study, we benchmark six supervised binary classifiers on the 569-sample Breast Cancer Wisconsin (Diagnostic) dataset using leakage-free scaling pipelines and 5-fold stratified cross-validation. Our primary empirical finding is that tuned Support Vector Machines (SVM RBF) and Random Forests achieved a test F1-score of <b>0.9630</b> (<b>97.37%</b> accuracy, <b>0.9950</b> ROC-AUC), while lowering the decision threshold from 0.50 to 0.25 elevates malignant recall from <b>0.9286</b> to <b>0.9524</b> at a precision cost of only <b>0.0698</b>.", styles['body']),
        Paragraph("2. Problem Statement", styles['h1']),
        Paragraph("Given an input vector <b>x</b> &isin; &real;<sup>30</sup> capturing the mean, standard error, and worst values of ten cell-nucleus geometric properties (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension), the formal goal is to learn a binary classifier <i>f</i>: <b>x</b> &rarr; <i>y</i> &isin; {0, 1}, where <i>y</i>=1 denotes malignant and <i>y</i>=0 denotes benign. Primary metrics are malignant Recall, Precision, F1-score, and ROC-AUC. Crucially, clinical screening imposes asymmetric error costs: False Negatives (missed malignancies) are far costlier than False Positives.", styles['body']),
        Paragraph("3. Dataset Used", styles['h1']),
        Paragraph("We utilize the official Breast Cancer Wisconsin (Diagnostic) dataset (UCI ID 17) via <code>sklearn.datasets.load_breast_cancer</code>, donated by Street et al. (1993). It contains 569 FNA samples across 30 real-valued measurements with zero missing values. Following clinical screening conventions, labels are mapped explicitly so Malignant = 1 (212 cases, 37.26%) and Benign = 0 (357 cases, 62.74%). Zero rows were dropped.", styles['body']),
        Paragraph("4. Dataset Statistics", styles['h1']),
        Paragraph("Cohort properties are summarized in Table 1. Correlation analysis identifies strong collinearity (|<i>r</i>| &gt; 0.90) among size clusters (radius, perimeter, area) across mean, standard error, and worst tiers.", styles['body'])
    ]

    t1_data = [
        [Paragraph("<b>Property</b>", styles['table_head']), Paragraph("<b>Value</b>", styles['table_head'])],
        [Paragraph("Samples (after cleaning)", styles['table_cell_l']), Paragraph("569", styles['table_cell'])],
        [Paragraph("Features (numeric / cat / text)", styles['table_cell_l']), Paragraph("30 / 0 / 0", styles['table_cell'])],
        [Paragraph("Target (Malignant / Benign)", styles['table_cell_l']), Paragraph("212 (37.3%) / 357 (62.7%)", styles['table_cell'])],
        [Paragraph("Mean radius (mean &plusmn; sd)", styles['table_cell_l']), Paragraph("14.13 &plusmn; 3.52", styles['table_cell'])],
        [Paragraph("Missing values (%)", styles['table_cell_l']), Paragraph("0.0%", styles['table_cell'])],
        [Paragraph("Train / test split (Stratified 80/20)", styles['table_cell_l']), Paragraph("455 / 114", styles['table_cell'])]
    ]
    t1 = Table(t1_data, colWidths=[COL_W*0.58, COL_W*0.42])
    t1.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    fig1_img = RLImage(os.path.join(fig_dir, "a1_eda_distributions.png"), width=COL_W, height=COL_W*0.32)

    t2_data = [
        [Paragraph("<b>Model</b>", styles['table_head']), Paragraph("<b>Search Space</b>", styles['table_head']), Paragraph("<b>Selected</b>", styles['table_head'])],
        [Paragraph("Logistic Regression", styles['table_cell_l']), Paragraph("C &isin; {0.01, 0.1, 1, 10, 50}", styles['table_cell']), Paragraph("C = 1.0", styles['table_cell'])],
        [Paragraph("<b>SVM (RBF)</b>", styles['table_cell_l']), Paragraph("C &isin; {0.1..50}, &gamma;", styles['table_cell']), Paragraph("<b>C = 5.0, scale</b>", styles['table_cell'])],
        [Paragraph("<b>Random Forest</b>", styles['table_cell_l']), Paragraph("n &isin; {100,250}, depth", styles['table_cell']), Paragraph("<b>n=100, d=5</b>", styles['table_cell'])],
        [Paragraph("Gradient Boosting", styles['table_cell_l']), Paragraph("n &isin; {100,200}, lr", styles['table_cell']), Paragraph("n=200, lr=0.1, d=2", styles['table_cell'])],
        [Paragraph("k-NN / MLP", styles['table_cell_l']), Paragraph("k &isin; {3..11} / &alpha;", styles['table_cell']), Paragraph("k=3 / &alpha;=1e-4", styles['table_cell'])]
    ]
    t2 = Table(t2_data, colWidths=[COL_W*0.35, COL_W*0.35, COL_W*0.30])
    t2.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    p1_c2 = [
        t1,
        Paragraph("<b>Table 1:</b> Dataset statistics for Wisconsin Breast Cancer.", styles['caption']),
        fig1_img,
        Paragraph("<b>Figure 1:</b> Class distribution and discriminative nucleus descriptors (<i>mean radius</i>, <i>worst concave points</i>).", styles['caption']),
        Paragraph("5. Methodology", styles['h1']),
        Paragraph("<b>5.1 Learning Setting:</b> Supervised binary classification benchmarking Logistic Regression (baseline), SVM (RBF), k-NN, Random Forest, Gradient Boosting, and MLPClassifier. <code>StandardScaler</code> is encapsulated inside scikit-learn <code>Pipeline</code> objects.", styles['body']),
        Paragraph("<b>5.2 Data Split Approach:</b> Stratified 80/20 split (455 train, 114 test) with seed 42. Hyperparameters are selected exclusively via 5-fold stratified <code>GridSearchCV</code> on training data maximizing F1; the test split is evaluated once.", styles['body']),
        Paragraph("<b>5.3 Parameter Settings:</b> Search ranges and selected values appear in Table 2.", styles['body']),
        t2,
        Paragraph("<b>Table 2:</b> Hyperparameter tuning configurations.", styles['caption'])
    ]

    t3_data = [
        [Paragraph("<b>Model</b>", styles['table_head']), Paragraph("<b>CV F1 (Mean&plusmn;SD)</b>", styles['table_head']), Paragraph("<b>Acc</b>", styles['table_head']), Paragraph("<b>Prec</b>", styles['table_head']), Paragraph("<b>Rec</b>", styles['table_head']), Paragraph("<b>F1 / AUC</b>", styles['table_head'])],
        [Paragraph("<b>Random Forest</b>", styles['table_cell_l']), Paragraph("0.9553 &plusmn; .028", styles['table_cell']), Paragraph("<b>.974</b>", styles['table_cell']), Paragraph("<b>1.000</b>", styles['table_cell']), Paragraph("<b>.929</b>", styles['table_cell']), Paragraph("<b>.963</b> / .995", styles['table_cell'])],
        [Paragraph("<b>SVM (RBF)</b>", styles['table_cell_l']), Paragraph("<b>0.9731 &plusmn; .012</b>", styles['table_cell']), Paragraph("<b>.974</b>", styles['table_cell']), Paragraph("<b>1.000</b>", styles['table_cell']), Paragraph("<b>.929</b>", styles['table_cell']), Paragraph("<b>.963</b> / .995", styles['table_cell'])],
        [Paragraph("Logistic Regression", styles['table_cell_l']), Paragraph("0.9640 &plusmn; .021", styles['table_cell']), Paragraph(".965", styles['table_cell']), Paragraph(".975", styles['table_cell']), Paragraph(".929", styles['table_cell']), Paragraph(".951 / <b>.996</b>", styles['table_cell'])],
        [Paragraph("Gradient Boosting", styles['table_cell_l']), Paragraph("0.9645 &plusmn; .012", styles['table_cell']), Paragraph(".965", styles['table_cell']), Paragraph("1.000", styles['table_cell']), Paragraph(".905", styles['table_cell']), Paragraph(".950 / .993", styles['table_cell'])],
        [Paragraph("k-NN", styles['table_cell_l']), Paragraph("0.9633 &plusmn; .025", styles['table_cell']), Paragraph(".939", styles['table_cell']), Paragraph(".973", styles['table_cell']), Paragraph(".857", styles['table_cell']), Paragraph(".911 / .983", styles['table_cell'])],
        [Paragraph("MLP Classifier", styles['table_cell_l']), Paragraph("0.8160 &plusmn; .110", styles['table_cell']), Paragraph(".860", styles['table_cell']), Paragraph(".964", styles['table_cell']), Paragraph(".643", styles['table_cell']), Paragraph(".771 / .978", styles['table_cell'])]
    ]
    t3 = Table(t3_data, colWidths=[COL_W*0.27, COL_W*0.21, COL_W*0.11, COL_W*0.11, COL_W*0.11, COL_W*0.19])
    t3.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1),
        ('LEFTPADDING', (0,0), (-1,-1), 2),
        ('RIGHTPADDING', (0,0), (-1,-1), 2)
    ]))

    fig2_img = RLImage(os.path.join(fig_dir, "a1_confusion_and_roc.png"), width=COL_W, height=COL_W*0.42)
    fig3_img = RLImage(os.path.join(fig_dir, "a1_threshold_study.png"), width=COL_W, height=COL_W*0.46)

    p2_c1 = [
        Paragraph("6. Results and Analysis", styles['h1']),
        Paragraph("<b>6.1 Results:</b> Table 3 reports holdout test metrics (<i>N</i> = 114) and 5-fold stratified CV F1.", styles['body']),
        t3,
        Paragraph("<b>Table 3:</b> Test-set results (Malignant = Positive). Best values in bold.", styles['caption']),
        fig2_img,
        Paragraph("<b>Figure 2:</b> Test confusion matrix (threshold 0.50) and multi-model ROC curves.", styles['caption']),
        fig3_img,
        Paragraph("<b>Figure 3:</b> Threshold sweep showing Precision-Recall trade-off to reach Malignant Recall &ge; 0.95.", styles['caption'])
    ]

    p2_c2 = [
        Paragraph("<b>6.2 Analysis:</b> <b>SVM (RBF)</b> and <b>Random Forest</b> tie for best test F1 (<b>0.9630</b>, 97.37% accuracy), while SVM leads CV stability (0.9731 &plusmn; 0.0117) and Logistic Regression achieves peak ROC-AUC (0.9960). Accuracy alone is misleading because 62.74% benign prevalence enables a naive majority classifier to score 62.7% with zero cancer recall, while ignoring severe False Negative mortality risk.", styles['body']),
        Paragraph("Lowering the probability threshold on the top model from 0.50 to <b>0.25</b> raises Malignant Recall from 0.9286 to <b>0.9524</b> (cutting missed malignancies from 3 to 2) at a modest precision cost of <b>0.0698</b> (1.0000 &rarr; 0.9302; 3 false alarms). Boundary irregularity and nuclear scale (<code>worst concave points</code>, <code>worst radius</code>, <code>worst perimeter</code>, <code>worst area</code>) rank highest across both Logistic Regression weights and Random Forest importances. Pruning 10 redundant features (|<i>r</i>| &gt; 0.90) boosted SVM F1 (0.9630 &rarr; <b>0.9756</b>) and Logistic Regression (0.9512 &rarr; 0.9630) by eliminating collinearity noise, while Random Forest dipped (0.9630 &rarr; 0.9136) due to fewer correlated split surrogates.", styles['body']),
        Paragraph("7. Conclusion", styles['h1']),
        Paragraph("Regularized kernel SVMs and linear models paired with tree ensembles deliver near-ceiling diagnostic performance (ROC-AUC &ge; 0.995) on cell-nucleus measurements. Threshold calibration (&tau;=0.25) reliably guarantees screening recall &ge; 0.95 with minimal precision loss. Future work should validate probability calibration on multi-center hospital cohorts.", styles['body']),
        Paragraph("AI Use Disclosure", styles['h1']),
        Paragraph("I used Antigravity / Gemini 4 Hydrogen (High) Development Agent for scikit-learn pipeline templates, grid-search harnesses, and PDF layout generation. All experiments were executed locally by me, and all empirical results and analyses were verified directly from notebook outputs.", styles['body']),
        Paragraph("References", styles['h1']),
        Paragraph("[1] W. N. Street, W. H. Wolberg, and O. L. Mangasarian, &ldquo;Nuclear feature extraction for breast tumor diagnosis,&rdquo; <i>IS&amp;T/SPIE Int. Symp. Electronic Imaging</i>, vol. 1905, pp. 861&ndash;870, 1993.", styles['ref']),
        Paragraph("[2] F. Pedregosa et al., &ldquo;Scikit-learn: Machine learning in Python,&rdquo; <i>JMLR</i>, vol. 12, pp. 2825&ndash;2830, 2011.", styles['ref'])
    ]

    build_pdf(out_path, "A1", "Breast Cancer Diagnosis from Cell-Nucleus Measurements", p1_c1, p1_c2, p2_c1, p2_c2)

# ----------------- TASK A3 BUILDER -----------------
def generate_a3_report():
    out_path = os.path.join(ROOT_DIR, "A3_Dry_Bean_Varieties", "report", f"{SAP_ID}_A3_Report.pdf")
    fig_dir = os.path.join(ROOT_DIR, "A3_Dry_Bean_Varieties", "figures")
    styles = create_styles()

    p1_c1 = [
        Paragraph("1. Introduction", styles['h1']),
        Paragraph("Automated agricultural seed sorting requires rapid, non-destructive cultivar recognition to maintain crop genetic purity and seed-lot quality control. Distinguishing dry-bean varieties solely from optical grain measurements is challenging because distinct cultivars exhibit substantial size overlap and strong morphological collinearity across geometric attributes. In this study, we benchmark five supervised multi-class classifiers on the 13,611-grain UCI Dry Bean dataset across seven imbalanced varieties using a leakage-free 70/15/15 stratified pipeline. Our primary empirical finding is that a tuned Multi-Layer Perceptron (<code>MLPClassifier</code>) achieved a test Macro-F1 of <b>0.9366</b> (<b>92.61%</b> accuracy), outperforming tuned SVM (RBF) (<b>0.9337</b>), k-NN, Logistic Regression, and Random Forest, while Principal Component Analysis (PCA) confirms that <b>8 components</b> retain <b>99.82%</b> of full-feature Macro-F1.", styles['body']),
        Paragraph("2. Problem Statement", styles['h1']),
        Paragraph("Given a 16-dimensional morphological feature vector <b>x</b> &isin; &real;<sup>16</sup> extracted from computer-vision segmentation of an individual bean grain, the formal objective is to learn a 7-class classifier <i>f</i>: <b>x</b> &rarr; <i>y</i> &isin; {1, ..., 7} corresponding to seven registered Turkish varieties (<i>Barbunya, Bombay, Cali, Dermason, Horoz, Seker, Sira</i>). Primary evaluation relies on Macro-F1 alongside Accuracy and Weighted-F1 to prevent the majority <i>Dermason</i> class (26.1%) from masking errors on minority cultivars such as <i>Bombay</i> (3.8%).", styles['body']),
        Paragraph("3. Dataset Used", styles['h1']),
        Paragraph("We use the official UCI Dry Bean Dataset (ID 602) donated by Koklu and Ozkan (2020). It contains 13,611 grain instances measured across 12 dimensional descriptors (<i>Area, Perimeter, MajorAxisLength, MinorAxisLength, AspectRatio, Eccentricity, ConvexArea, EquivDiameter, Extent, Solidity, Roundness, Compactness</i>) and 4 shape factors (<i>ShapeFactor1&ndash;4</i>). Missingness is 0.0%; no rows were removed.", styles['body']),
        Paragraph("4. Dataset Statistics", styles['h1']),
        Paragraph("Table 1 summarizes cohort partitions and size metrics. Class counts vary nearly 7&times; from <i>Dermason</i> (3,546) to <i>Bombay</i> (522), with high redundancy among area and perimeter measurements.", styles['body'])
    ]

    t1_data = [
        [Paragraph("<b>Property</b>", styles['table_head']), Paragraph("<b>Value</b>", styles['table_head'])],
        [Paragraph("Samples (after cleaning)", styles['table_cell_l']), Paragraph("13,611", styles['table_cell'])],
        [Paragraph("Features (numeric / cat / text)", styles['table_cell_l']), Paragraph("16 / 0 / 0", styles['table_cell'])],
        [Paragraph("Target Classes", styles['table_cell_l']), Paragraph("7 Varieties (Imbalanced)", styles['table_cell'])],
        [Paragraph("Majority / Minority Class", styles['table_cell_l']), Paragraph("Dermason (3,546) / Bombay (522)", styles['table_cell'])],
        [Paragraph("Area Mean &plusmn; SD", styles['table_cell_l']), Paragraph("53,048.3 &plusmn; 29,324.1", styles['table_cell'])],
        [Paragraph("Missing values (%)", styles['table_cell_l']), Paragraph("0.0%", styles['table_cell'])],
        [Paragraph("Train / Val / Test (70/15/15)", styles['table_cell_l']), Paragraph("9,527 / 2,042 / 2,042", styles['table_cell'])]
    ]
    t1 = Table(t1_data, colWidths=[COL_W*0.54, COL_W*0.46])
    t1.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    fig1_img = RLImage(os.path.join(fig_dir, "a3_eda_boxplots.png"), width=COL_W, height=COL_W*0.26)

    t2_data = [
        [Paragraph("<b>Model</b>", styles['table_head']), Paragraph("<b>Search Space</b>", styles['table_head']), Paragraph("<b>Selected</b>", styles['table_head'])],
        [Paragraph("Logistic Regression", styles['table_cell_l']), Paragraph("C &isin; {0.1..50}, cw", styles['table_cell']), Paragraph("C=50, cw=None", styles['table_cell'])],
        [Paragraph("SVM (RBF)", styles['table_cell_l']), Paragraph("C &isin; {1,10,30}, &gamma;, cw", styles['table_cell']), Paragraph("C=30, &gamma;=.05, bal", styles['table_cell'])],
        [Paragraph("k-NN", styles['table_cell_l']), Paragraph("k &isin; {3,5,9,15}, wts", styles['table_cell']), Paragraph("k=15, distance", styles['table_cell'])],
        [Paragraph("Random Forest", styles['table_cell_l']), Paragraph("n &isin; {150,250}, depth", styles['table_cell']), Paragraph("n=150, depth=None", styles['table_cell'])],
        [Paragraph("<b>MLP Classifier</b>", styles['table_cell_l']), Paragraph("hidden, &alpha; &isin; {1e-4,1e-3}", styles['table_cell']), Paragraph("<b>(128,128), &alpha;=1e-4</b>", styles['table_cell'])]
    ]
    t2 = Table(t2_data, colWidths=[COL_W*0.33, COL_W*0.34, COL_W*0.33])
    t2.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    p1_c2 = [
        t1,
        Paragraph("<b>Table 1:</b> Dataset statistics for UCI Dry Bean (ID 602).", styles['caption']),
        fig1_img,
        Paragraph("<b>Figure 1:</b> Per-class box plots for the top five ANOVA-ranked discriminative morphological attributes.", styles['caption']),
        Paragraph("5. Methodology", styles['h1']),
        Paragraph("<b>5.1 Learning Setting:</b> Supervised 7-class classification comparing Multinomial Logistic Regression, SVM (RBF), k-NN, Random Forest, and MLPClassifier. Class imbalance handling compares <code>class_weight=None</code> vs. <code>'balanced'</code> on Logistic Regression, SVM, and Random Forest.", styles['body']),
        Paragraph("<b>5.2 Data Split Approach:</b> Stratified 70/15/15 split (seed 42). <code>StandardScaler</code> and <code>PCA</code> (k &isin; {2, 4, 8, 16}) fit exclusively on training data. Hyperparameters are tuned strictly on the validation set; the test set is evaluated once.", styles['body']),
        Paragraph("<b>5.3 Parameter Settings:</b> Validation tuning configurations appear in Table 2.", styles['body']),
        t2,
        Paragraph("<b>Table 2:</b> Hyperparameter tuning configurations.", styles['caption'])
    ]

    t3_data = [
        [Paragraph("<b>Model</b>", styles['table_head']), Paragraph("<b>Val F1</b>", styles['table_head']), Paragraph("<b>Acc</b>", styles['table_head']), Paragraph("<b>Macro-F1</b>", styles['table_head']), Paragraph("<b>Wtd-F1</b>", styles['table_head'])],
        [Paragraph("<b>MLP Classifier</b>", styles['table_cell_l']), Paragraph("0.9405", styles['table_cell']), Paragraph("<b>0.9261</b>", styles['table_cell']), Paragraph("<b>0.9366</b>", styles['table_cell']), Paragraph("<b>0.9261</b>", styles['table_cell'])],
        [Paragraph("SVM (RBF)", styles['table_cell_l']), Paragraph("<b>0.9431</b>", styles['table_cell']), Paragraph("0.9216", styles['table_cell']), Paragraph("0.9337", styles['table_cell']), Paragraph("0.9218", styles['table_cell'])],
        [Paragraph("k-NN", styles['table_cell_l']), Paragraph("0.9372", styles['table_cell']), Paragraph("0.9197", styles['table_cell']), Paragraph("0.9325", styles['table_cell']), Paragraph("0.9198", styles['table_cell'])],
        [Paragraph("Logistic Reg.", styles['table_cell_l']), Paragraph("0.9397", styles['table_cell']), Paragraph("0.9192", styles['table_cell']), Paragraph("0.9311", styles['table_cell']), Paragraph("0.9195", styles['table_cell'])],
        [Paragraph("Random Forest", styles['table_cell_l']), Paragraph("0.9340", styles['table_cell']), Paragraph("0.9192", styles['table_cell']), Paragraph("0.9307", styles['table_cell']), Paragraph("0.9191", styles['table_cell'])]
    ]
    t3 = Table(t3_data, colWidths=[COL_W*0.30, COL_W*0.16, COL_W*0.16, COL_W*0.19, COL_W*0.19])
    t3.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    fig2_img = RLImage(os.path.join(fig_dir, "a3_confusion_matrix.png"), width=COL_W*0.92, height=COL_W*0.72)
    fig3_img = RLImage(os.path.join(fig_dir, "a3_pca_vs_macro_f1.png"), width=COL_W*0.92, height=COL_W*0.50)

    p2_c1 = [
        Paragraph("6. Results and Analysis", styles['h1']),
        Paragraph("<b>6.1 Results:</b> Holdout test metrics across 2,042 unseen grains are reported in Table 3.", styles['body']),
        t3,
        Paragraph("<b>Table 3:</b> Holdout test performance across 7 dry-bean varieties.", styles['caption']),
        fig2_img,
        Paragraph("<b>Figure 2:</b> 7&times;7 normalized confusion matrix (%) for the winning MLP Classifier.", styles['caption']),
        fig3_img,
        Paragraph("<b>Figure 3:</b> Macro-F1 retention across PCA dimensionality k &isin; {2, 4, 8, 16}.", styles['caption'])
    ]

    p2_c2 = [
        Paragraph("<b>6.2 Analysis:</b> MLP achieved top test Macro-F1 (<b>0.9366</b>) and Accuracy (<b>92.61%</b>). Per-class analysis shows <i>Bombay</i> reaches <b>100.0%</b> F1 due to isolated macro-scale dimensions, whereas <i>Sira</i> (0.8744 F1) and <i>Dermason</i> (0.9209 F1) suffer the highest mutual confusion due to overlapping <i>Area</i>, <i>Perimeter</i>, and <i>MajorAxisLength</i> ranges.", styles['body']),
        Paragraph("Comparing <code>class_weight=None</code> vs. <code>'balanced'</code> on validation splits shows a nuanced trade-off: balanced weighting slightly improved SVM Macro-F1 (0.9397 &rarr; 0.9409) and Accuracy (0.9261 &rarr; 0.9270), whereas Logistic Regression dropped slightly (Macro-F1 0.9392 &rarr; 0.9349; Accuracy 0.9270 &rarr; 0.9216) because boosting minority boundaries causes spillover in overlapping medium-grain zones. Under PCA reduction, k=2 (0.8731, 93.22%) and k=4 (0.9019, 96.30%) discard fine shape-factor separation, while <b>k = 8 components</b> (99.93% variance) reach <b>0.9349</b> Macro-F1 (<b>99.82%</b> of full-feature performance).", styles['body']),
        Paragraph("7. Conclusion", styles['h1']),
        Paragraph("Non-linear neural (MLP) and RBF kernel (SVM) architectures accurately classify dry-bean varieties from morphological descriptors (Macro-F1 = 0.9366). Exploiting high feature collinearity via 8-component PCA preserves 99.82% of peak Macro-F1 while halving dimensionality. Future extensions should integrate grain color and surface texture features to separate <i>Sira</i> and <i>Dermason</i>.", styles['body']),
        Paragraph("AI Use Disclosure", styles['h1']),
        Paragraph("I used Antigravity / Gemini 4 Hydrogen (High) Development Agent for visualization templates, hyperparameter grid boilerplate, and PDF layout generation. All experiments were executed locally by me, and every empirical result was verified directly from notebook outputs.", styles['body']),
        Paragraph("References", styles['h1']),
        Paragraph("[1] M. Koklu and I. A. Ozkan, &ldquo;Multiclass classification of dry beans using computer vision and machine learning techniques,&rdquo; <i>Comput. Electron. Agric.</i>, vol. 174, 105507, 2020.", styles['ref']),
        Paragraph("[2] F. Pedregosa et al., &ldquo;Scikit-learn: Machine learning in Python,&rdquo; <i>JMLR</i>, vol. 12, pp. 2825&ndash;2830, 2011.", styles['ref'])
    ]

    build_pdf(out_path, "A3", "Dry Bean Variety Recognition from Shape Features", p1_c1, p1_c2, p2_c1, p2_c2)

# ----------------- TASK B1 BUILDER -----------------
def generate_b1_report():
    out_path = os.path.join(ROOT_DIR, "B1_Fake_Job_Postings", "report", f"{SAP_ID}_B1_Report.pdf")
    fig_dir = os.path.join(ROOT_DIR, "B1_Fake_Job_Postings", "figures")
    styles = create_styles()

    p1_c1 = [
        Paragraph("1. Introduction", styles['h1']),
        Paragraph("Online recruitment portals face persistent abuse from fraudulent job advertisements designed for identity theft and financial scams. Because scam postings mimic legitimate corporate phrasing while omitting verifiable company credentials, automated detection must fuse unstructured recruitment text with structured metadata and missingness signals. In this study, we model the 17,880-posting EMSCAD dataset using a leakage-free <code>ColumnTransformer</code> combining TF-IDF n-grams, binary flags, missingness indicators, and top categories under severe class imbalance (4.84% fraud). Our primary finding is that a balanced, calibrated <code>LinearSVC</code> model achieved a test <b>PR-AUC of 0.9466</b> and <b>Fraud F1 of 0.8678</b> (<b>0.9929</b> ROC-AUC), outperforming unweighted baselines and demonstrating that combining text with structured metadata lifts PR-AUC above either modality alone.", styles['body']),
        Paragraph("2. Problem Statement", styles['h1']),
        Paragraph("Given a job advertisement record <b>x</b> comprising five free-text fields (<i>title, company_profile, description, requirements, benefits</i>), six categorical attributes, and three binary flags, the goal is to predict <i>y</i> &isin; {0, 1}, where <i>y</i>=1 denotes a fraudulent posting. Because only 4.84% of records are fraudulent, raw accuracy is misleading; success is defined by minority-class <b>Fraud F1</b>, Precision, Recall, <b>PR-AUC</b>, and ROC-AUC.", styles['body']),
        Paragraph("3. Dataset Used", styles['h1']),
        Paragraph("We utilize the Employment Scam Aegean Dataset (EMSCAD) sourced from Kaggle (Vidros et al., 2017), containing 17,880 postings across 17 predictors (866 fraudulent, 17,014 real). Preprocessing cleans and merges the five text fields, parses country codes from <i>location</i>, extracts character/word lengths, and generates explicit binary missingness indicators for sparse fields.", styles['body']),
        Paragraph("4. Dataset Statistics", styles['h1']),
        Paragraph("Table 1 summarizes cohort splits and missingness. Notably, <i>salary_range</i> is missing in 83.96% of records, <i>department</i> in 64.58%, and <i>company_profile</i> in 18.50%; postings without a company logo show markedly higher fraud rates (Fig. 1).", styles['body'])
    ]

    t1_data = [
        [Paragraph("<b>Property</b>", styles['table_head']), Paragraph("<b>Value</b>", styles['table_head'])],
        [Paragraph("Total Postings", styles['table_cell_l']), Paragraph("17,880", styles['table_cell'])],
        [Paragraph("Fraudulent / Real", styles['table_cell_l']), Paragraph("866 (4.84%) / 17,014 (95.16%)", styles['table_cell'])],
        [Paragraph("Features (Structured / Text)", styles['table_cell_l']), Paragraph("114 / 20,000 TF-IDF", styles['table_cell'])],
        [Paragraph("Top Missing Columns", styles['table_cell_l']), Paragraph("Salary (84.0%), Dept (64.6%)", styles['table_cell'])],
        [Paragraph("Train / Val / Test (70/15/15)", styles['table_cell_l']), Paragraph("12,516 / 2,682 / 2,682", styles['table_cell'])]
    ]
    t1 = Table(t1_data, colWidths=[COL_W*0.54, COL_W*0.46])
    t1.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    fig1_img = RLImage(os.path.join(fig_dir, "b1_eda_summary.png"), width=COL_W, height=COL_W*0.64)

    t2_data = [
        [Paragraph("<b>Model</b>", styles['table_head']), Paragraph("<b>Configuration</b>", styles['table_head']), Paragraph("<b>Val &tau;</b>", styles['table_head'])],
        [Paragraph("<b>LinearSVC (Bal)</b>", styles['table_cell_l']), Paragraph("C=0.5, Calibrated (cv=3)", styles['table_cell']), Paragraph("<b>0.475</b>", styles['table_cell'])],
        [Paragraph("LogReg (Balanced)", styles['table_cell_l']), Paragraph("C=2.0, class_weight=bal", styles['table_cell']), Paragraph("0.825", styles['table_cell'])],
        [Paragraph("LogReg (Unweighted)", styles['table_cell_l']), Paragraph("C=1.0, class_weight=None", styles['table_cell']), Paragraph("0.350", styles['table_cell'])],
        [Paragraph("GBDT (Balanced)", styles['table_cell_l']), Paragraph("120 trees, lr=0.1, d=3", styles['table_cell']), Paragraph("0.750", styles['table_cell'])],
        [Paragraph("Random Forest (Bal)", styles['table_cell_l']), Paragraph("200 trees, depth=25", styles['table_cell']), Paragraph("0.600", styles['table_cell'])]
    ]
    t2 = Table(t2_data, colWidths=[COL_W*0.36, COL_W*0.46, COL_W*0.18])
    t2.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    p1_c2 = [
        t1,
        Paragraph("<b>Table 1:</b> Dataset statistics for EMSCAD postings.", styles['caption']),
        fig1_img,
        Paragraph("<b>Figure 1:</b> Column missingness, class skew, text length, and fraud rates by logo and employment type.", styles['caption']),
        Paragraph("5. Methodology", styles['h1']),
        Paragraph("<b>5.1 Learning Setting:</b> Imbalanced binary classification benchmarking Logistic Regression (unweighted vs. balanced), Calibrated LinearSVC (balanced), Random Forest, and GBDT.", styles['body']),
        Paragraph("<b>5.2 Data Split Approach:</b> Stratified 70/15/15 split (seed 42). All imputers, scalers, one-hot encoders, and 20k TF-IDF uni-/bi-grams fit strictly on training data. Optimal F1 thresholds are tuned on validation probabilities; test evaluation occurs once.", styles['body']),
        Paragraph("<b>5.3 Parameter Settings:</b> Thresholds and model settings appear in Table 2.", styles['body']),
        t2,
        Paragraph("<b>Table 2:</b> Model settings and validation-tuned thresholds.", styles['caption'])
    ]

    t3_data = [
        [Paragraph("<b>Model</b>", styles['table_head']), Paragraph("<b>Prec</b>", styles['table_head']), Paragraph("<b>Rec</b>", styles['table_head']), Paragraph("<b>F1</b>", styles['table_head']), Paragraph("<b>PR-AUC</b>", styles['table_head']), Paragraph("<b>ROC</b>", styles['table_head'])],
        [Paragraph("<b>LinearSVC (Bal)</b>", styles['table_cell_l']), Paragraph("<b>.9375</b>", styles['table_cell']), Paragraph("<b>.8077</b>", styles['table_cell']), Paragraph("<b>.8678</b>", styles['table_cell']), Paragraph("<b>.9466</b>", styles['table_cell']), Paragraph("<b>.9929</b>", styles['table_cell'])],
        [Paragraph("LogReg (Bal)", styles['table_cell_l']), Paragraph(".9292", styles['table_cell']), Paragraph(".8077", styles['table_cell']), Paragraph(".8642", styles['table_cell']), Paragraph(".9320", styles['table_cell']), Paragraph(".9928", styles['table_cell'])],
        [Paragraph("LogReg (Unwt)", styles['table_cell_l']), Paragraph(".8991", styles['table_cell']), Paragraph(".7538", styles['table_cell']), Paragraph(".8201", styles['table_cell']), Paragraph(".8822", styles['table_cell']), Paragraph(".9879", styles['table_cell'])],
        [Paragraph("GBDT (Bal)", styles['table_cell_l']), Paragraph(".7424", styles['table_cell']), Paragraph(".7538", styles['table_cell']), Paragraph(".7481", styles['table_cell']), Paragraph(".8582", styles['table_cell']), Paragraph(".9854", styles['table_cell'])],
        [Paragraph("Random Forest", styles['table_cell_l']), Paragraph(".9080", styles['table_cell']), Paragraph(".6077", styles['table_cell']), Paragraph(".7281", styles['table_cell']), Paragraph(".8118", styles['table_cell']), Paragraph(".9788", styles['table_cell'])]
    ]
    t3 = Table(t3_data, colWidths=[COL_W*0.30, COL_W*0.13, COL_W*0.13, COL_W*0.13, COL_W*0.16, COL_W*0.15])
    t3.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    t4_data = [
        [Paragraph("<b>Feature Set (GBDT Bal)</b>", styles['table_head']), Paragraph("<b>Feats</b>", styles['table_head']), Paragraph("<b>F1</b>", styles['table_head']), Paragraph("<b>PR-AUC</b>", styles['table_head']), Paragraph("<b>ROC</b>", styles['table_head'])],
        [Paragraph("Structured Only", styles['table_cell_l']), Paragraph("114", styles['table_cell']), Paragraph("0.6159", styles['table_cell']), Paragraph("0.6543", styles['table_cell']), Paragraph("0.9587", styles['table_cell'])],
        [Paragraph("Text Only", styles['table_cell_l']), Paragraph("20,000", styles['table_cell']), Paragraph("<b>0.7561</b>", styles['table_cell']), Paragraph("0.8505", styles['table_cell']), Paragraph("0.9837", styles['table_cell'])],
        [Paragraph("<b>Combined</b>", styles['table_cell_l']), Paragraph("<b>20,114</b>", styles['table_cell']), Paragraph("0.7481", styles['table_cell']), Paragraph("<b>0.8582</b>", styles['table_cell']), Paragraph("<b>0.9854</b>", styles['table_cell'])]
    ]
    t4 = Table(t4_data, colWidths=[COL_W*0.36, COL_W*0.16, COL_W*0.16, COL_W*0.16, COL_W*0.16])
    t4.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    fig2_img = RLImage(os.path.join(fig_dir, "b1_pr_curve_and_cm.png"), width=COL_W, height=COL_W*0.42)

    p2_c1 = [
        Paragraph("6. Results and Analysis", styles['h1']),
        Paragraph("<b>6.1 Results:</b> Test evaluation across 2,682 holdout postings (130 fraudulent) appears in Table 3, with modality ablation in Table 4.", styles['body']),
        t3,
        Paragraph("<b>Table 3:</b> Holdout test performance (2,682 postings). Best values in bold.", styles['caption']),
        t4,
        Paragraph("<b>Table 4:</b> Mandatory modality ablation (GBDT Balanced).", styles['caption']),
        fig2_img,
        Paragraph("<b>Figure 2:</b> Multi-model Precision-Recall curves and test confusion matrix for LinearSVC (Balanced).", styles['caption'])
    ]

    p2_c2 = [
        Paragraph("<b>6.2 Analysis:</b> A naive baseline predicting &ldquo;real&rdquo; everywhere achieves <b>95.16% accuracy</b> with <b>0.00 Fraud F1</b>, proving accuracy is misleading under severe 4.84% skew. Class weighting boosted Logistic Regression PR-AUC from 0.8822 &rarr; 0.9320 (+0.0498) and F1 from 0.8201 &rarr; 0.8642. In ablation, combining structured metadata with TF-IDF text raises PR-AUC (0.8505 &rarr; <b>0.8582</b>) and Recall (0.7154 &rarr; 0.7538) above Text-Only, and dramatically outperforms Structured-Only (0.6543 PR-AUC).", styles['body']),
        Paragraph("Top positive Logistic Regression weights flag recruitment scam triggers (<code>link url</code>, <code>earn</code>, <code>money</code>, <code>data entry</code>, <code>income</code>, <code>high school</code>) and missing logos, whereas established sectors (<i>Health Care Provider, Internet</i>) pull strongly negative. Inspecting three concrete False Positives (<i>Finance Assistant, Accounting Clerk $15/hr, Field Representative</i>) confirms all three lacked a company logo (<code>has_company_logo=0</code>) and used brief clerical compensation wording typical of scam templates.", styles['body']),
        Paragraph("7. Conclusion", styles['h1']),
        Paragraph("Calibrated linear SVMs over combined TF-IDF n-grams and missingness flags detect fraudulent job postings effectively (PR-AUC = 0.9466, Fraud F1 = 0.8678). Fusing text with structured signals outperforms either modality alone. Future improvements should add transformer embeddings and employer domain verification.", styles['body']),
        Paragraph("AI Use Disclosure", styles['h1']),
        Paragraph("I used Antigravity / Gemini 4 Hydrogen (High) Development Agent for <code>ColumnTransformer</code> pipeline templates, threshold optimization loops, and PDF formatting. All experiments were executed locally by me, and every empirical metric was verified directly from notebook outputs.", styles['body']),
        Paragraph("References", styles['h1']),
        Paragraph("[1] S. Vidros, C. Kolias, G. Kambourakis, and L. Akoglu, &ldquo;Automatic detection of online recruitment frauds,&rdquo; <i>Future Internet</i>, vol. 9, no. 1, p. 6, 2017.", styles['ref']),
        Paragraph("[2] F. Pedregosa et al., &ldquo;Scikit-learn: Machine learning in Python,&rdquo; <i>JMLR</i>, vol. 12, pp. 2825&ndash;2830, 2011.", styles['ref'])
    ]

    build_pdf(out_path, "B1", "Detecting Fraudulent Job Postings", p1_c1, p1_c2, p2_c1, p2_c2)

# ----------------- TASK B2 BUILDER -----------------
def generate_b2_report():
    out_path = os.path.join(ROOT_DIR, "B2_Wine_Review_Scores", "report", f"{SAP_ID}_B2_Report.pdf")
    fig_dir = os.path.join(ROOT_DIR, "B2_Wine_Review_Scores", "figures")
    styles = create_styles()

    p1_c1 = [
        Paragraph("1. Introduction", styles['h1']),
        Paragraph("Wine critics condense sensory complexity&mdash;aroma, acidity, tannin structure, and aging potential&mdash;into unstructured tasting notes alongside numeric scores on a 100-point scale. Predicting critic scores solely from metadata and descriptive prose benchmarks market positioning and quantifies how pricing and vocabulary drive perceived quality. In this study, we rigorously deduplicate the 129,971-row WineEnthusiast dataset prior to splitting (<i>N</i>=119,955) and evaluate regression pipelines fusing <code>log(price)</code> and origin metadata with 25,000-feature TF-IDF tasting notes. Our primary finding is that tuned <b>Ridge Regression (&alpha;=3.0)</b> achieved a holdout test <b>RMSE of 1.4962</b> (<b>MAE = 1.1777</b>, <b>R<sup>2</sup> = 0.7664</b>), adding +0.2277 R<sup>2</sup> beyond metadata alone.", styles['body']),
        Paragraph("2. Problem Statement", styles['h1']),
        Paragraph("Given a multimodal review comprising unstructured tasting prose (<i>description</i>), skewed bottle price (<i>price</i> in USD), and categorical metadata (<i>country, province, variety, winery, taster_name</i>), the formal task is continuous regression <i>f</i>: <b>x</b> &rarr; <i>y</i> &isin; [80, 100] evaluated on MAE, RMSE, and R<sup>2</sup>. Critical constraints include purging duplicate reviews prior to splitting to eliminate train-test memorization leakage and accounting for regression to the mean at extreme score bands.", styles['body']),
        Paragraph("3. Dataset Used", styles['h1']),
        Paragraph("We utilize the WineEnthusiast Wine Reviews dataset (<code>winemag-data-130k-v2.csv</code>) from Kaggle (129,971 raw rows &times; 13 columns). Prior to splitting, we detected and removed <b>10,016 exact duplicate descriptions</b>, leaving <b>119,955 unique reviews</b> (8,388 records missing price, 6.99%).", styles['body']),
        Paragraph("4. Dataset Statistics", styles['h1']),
        Paragraph("Table 1 summarizes dataset properties and splits. Critic scores average 88.45 &plusmn; 3.10, while <code>log(1+price)</code> correlates strongly with points (r = 0.6170) compared to raw price (r = 0.4166) or word count (r = 0.5218).", styles['body'])
    ]

    t1_data = [
        [Paragraph("<b>Property</b>", styles['table_head']), Paragraph("<b>Value</b>", styles['table_head'])],
        [Paragraph("Raw / Duplicates Removed", styles['table_cell_l']), Paragraph("129,971 / 10,016", styles['table_cell'])],
        [Paragraph("Clean Unique Samples", styles['table_cell_l']), Paragraph("119,955", styles['table_cell'])],
        [Paragraph("Price Missingness (%)", styles['table_cell_l']), Paragraph("6.99% (8,388 rows)", styles['table_cell'])],
        [Paragraph("Features (Meta / TF-IDF)", styles['table_cell_l']), Paragraph("183 / 25,000", styles['table_cell'])],
        [Paragraph("Target Mean &plusmn; SD", styles['table_cell_l']), Paragraph("88.45 &plusmn; 3.10 (80&ndash;100)", styles['table_cell'])],
        [Paragraph("Train / Val / Test (80/10/10)", styles['table_cell_l']), Paragraph("95,964 / 11,995 / 11,996", styles['table_cell'])]
    ]
    t1 = Table(t1_data, colWidths=[COL_W*0.54, COL_W*0.46])
    t1.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    fig1_img = RLImage(os.path.join(fig_dir, "b2_eda_distributions.png"), width=COL_W, height=COL_W*0.64)

    t2_data = [
        [Paragraph("<b>Model</b>", styles['table_head']), Paragraph("<b>Search / Settings</b>", styles['table_head'])],
        [Paragraph("Mean Baseline", styles['table_cell_l']), Paragraph("DummyRegressor(strategy='mean')", styles['table_cell_l'])],
        [Paragraph("<b>Ridge Regression</b>", styles['table_cell_l']), Paragraph("<b>&alpha; &isin; {0.5, 1, 3, 10} &rarr; Selected &alpha;=3.0</b>", styles['table_cell_l'])],
        [Paragraph("SGDRegressor", styles['table_cell_l']), Paragraph("L2 penalty, &alpha;=1e-5, max_iter=50", styles['table_cell_l'])],
        [Paragraph("GBDT Regressor", styles['table_cell_l']), Paragraph("80 trees, lr=0.1, depth=4, sqrt feats", styles['table_cell_l'])]
    ]
    t2 = Table(t2_data, colWidths=[COL_W*0.36, COL_W*0.64])
    t2.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    p1_c2 = [
        t1,
        Paragraph("<b>Table 1:</b> Dataset statistics after pre-split deduplication.", styles['caption']),
        fig1_img,
        Paragraph("<b>Figure 1:</b> Points histogram, log(price) correlation (r=0.617), and top countries/varieties.", styles['caption']),
        Paragraph("5. Methodology", styles['h1']),
        Paragraph("<b>5.1 Learning Setting:</b> Supervised regression benchmarking Mean Baseline, Ridge Regression, SGDRegressor, and GBDT inside a sparse <code>ColumnTransformer</code>.", styles['body']),
        Paragraph("<b>5.2 Data Split Approach:</b> 80/10/10 split (seed 42) strictly <i>after</i> deduplication. Median imputation + missing indicator and StandardScaler process <code>log(price)</code>/lengths; OneHotEncoder groups rare categories (max 40 per field); 25k TF-IDF uni-/bi-grams fit strictly on training reviews.", styles['body']),
        Paragraph("<b>5.3 Parameter Settings:</b> Model hyperparameters appear in Table 2.", styles['body']),
        t2,
        Paragraph("<b>Table 2:</b> Regression hyperparameters and validation tuning.", styles['caption'])
    ]

    t3_data = [
        [Paragraph("<b>Model</b>", styles['table_head']), Paragraph("<b>MAE</b>", styles['table_head']), Paragraph("<b>RMSE</b>", styles['table_head']), Paragraph("<b>R<sup>2</sup></b>", styles['table_head'])],
        [Paragraph("<b>Ridge (&alpha;=3.0)</b>", styles['table_cell_l']), Paragraph("<b>1.1777</b>", styles['table_cell']), Paragraph("<b>1.4962</b>", styles['table_cell']), Paragraph("<b>0.7664</b>", styles['table_cell'])],
        [Paragraph("GBDT Regressor", styles['table_cell_l']), Paragraph("1.9337", styles['table_cell']), Paragraph("2.4019", styles['table_cell']), Paragraph("0.3981", styles['table_cell'])],
        [Paragraph("Mean Baseline", styles['table_cell_l']), Paragraph("2.5378", styles['table_cell']), Paragraph("3.0959", styles['table_cell']), Paragraph("0.0000", styles['table_cell'])],
        [Paragraph("SGDRegressor (L2)", styles['table_cell_l']), Paragraph("1.9941", styles['table_cell']), Paragraph("3.2999", styles['table_cell']), Paragraph("-0.1361", styles['table_cell'])]
    ]
    t3 = Table(t3_data, colWidths=[COL_W*0.43, COL_W*0.19, COL_W*0.19, COL_W*0.19])
    t3.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    t4_data = [
        [Paragraph("<b>Ablation Set (Model)</b>", styles['table_head']), Paragraph("<b>Feats</b>", styles['table_head']), Paragraph("<b>MAE</b>", styles['table_head']), Paragraph("<b>RMSE</b>", styles['table_head']), Paragraph("<b>R<sup>2</sup></b>", styles['table_head'])],
        [Paragraph("Metadata Only (Ridge)", styles['table_cell_l']), Paragraph("183", styles['table_cell']), Paragraph("1.6694", styles['table_cell']), Paragraph("2.1026", styles['table_cell']), Paragraph("0.5387", styles['table_cell'])],
        [Paragraph("Text Only (Ridge)", styles['table_cell_l']), Paragraph("25,000", styles['table_cell']), Paragraph("1.3518", styles['table_cell']), Paragraph("1.7169", styles['table_cell']), Paragraph("0.6924", styles['table_cell'])],
        [Paragraph("<b>Combined (Ridge)</b>", styles['table_cell_l']), Paragraph("<b>25,183</b>", styles['table_cell']), Paragraph("<b>1.1777</b>", styles['table_cell']), Paragraph("<b>1.4962</b>", styles['table_cell']), Paragraph("<b>0.7664</b>", styles['table_cell'])],
        [Paragraph("Metadata Only (GBDT)", styles['table_cell_l']), Paragraph("183", styles['table_cell']), Paragraph("1.7916", styles['table_cell']), Paragraph("2.2374", styles['table_cell']), Paragraph("0.4777", styles['table_cell'])]
    ]
    t4 = Table(t4_data, colWidths=[COL_W*0.36, COL_W*0.15, COL_W*0.16, COL_W*0.16, COL_W*0.17])
    t4.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    fig2_img = RLImage(os.path.join(fig_dir, "b2_residuals_and_bands.png"), width=COL_W, height=COL_W*0.40)

    p2_c1 = [
        Paragraph("6. Results and Analysis", styles['h1']),
        Paragraph("<b>6.1 Results:</b> Test evaluation across 11,996 clean reviews appears in Table 3, and modality ablation in Table 4.", styles['body']),
        t3,
        Paragraph("<b>Table 3:</b> Holdout test performance (11,996 reviews). Best in bold.", styles['caption']),
        t4,
        Paragraph("<b>Table 4:</b> Mandatory modality ablation study.", styles['caption']),
        fig2_img,
        Paragraph("<b>Figure 2:</b> Residual scatter plot and banded MAE showing extreme-score shrinkage.", styles['caption'])
    ]

    p2_c2 = [
        Paragraph("<b>6.2 Analysis:</b> Adding TF-IDF tasting notes adds <b>+0.2277 R<sup>2</sup></b> beyond price and origin alone (0.5387 &rarr; <b>0.7664</b>), slashing RMSE by 28.8% (2.1026 &rarr; 1.4962). Ridge coefficients reveal quality vocabulary: <i>beautiful</i> (+6.32), <i>gorgeous</i> (+6.11), <i>delicious</i> (+5.89), and <i>complex</i> (+5.76) pull predictions upward, whereas <i>lacks</i> (&minus;5.91), <i>sour</i> (&minus;4.79), <i>odd</i> (&minus;4.45), and <i>watery</i> (&minus;4.28) signal lower ratings.", styles['body']),
        Paragraph("Banded errors clearly verify <b>regression to the mean</b>: mid-tier scores (85&ndash;89) achieve lowest error (MAE=<b>1.0359</b>), while tails degrade (80&ndash;84: MAE=1.5030, mean pred 84.39; 95&ndash;100: MAE=<b>1.9878</b>, mean pred 94.03) as L2 loss shrinks sparse extremes toward the conditional mean. Finally, repeating Ridge evaluation <i>without</i> deduplication leaks identical tasting notes across train/test splits, inflating R<sup>2</sup> from 0.7664 to <b>0.7775</b>.", styles['body']),
        Paragraph("7. Conclusion", styles['h1']),
        Paragraph("Ridge regression over combined <code>log(price)</code>, grouped categorical origin metadata, and 25k TF-IDF n-grams accurately predicts WineEnthusiast critic scores (R<sup>2</sup>=0.7664, MAE=1.18 points), far outperforming tree ensembles on sparse text. Strict pre-split deduplication eliminates memorization leakage. Future work should investigate quantile loss or transformer embeddings to mitigate tail shrinkage.", styles['body']),
        Paragraph("AI Use Disclosure", styles['h1']),
        Paragraph("I used Antigravity / Gemini 4 Hydrogen (High) Development Agent for sparse <code>ColumnTransformer</code> scaffolding, banded error evaluation logic, and PDF layout generation. All experiments were executed locally by me, and every empirical metric was verified directly from notebook outputs.", styles['body']),
        Paragraph("References", styles['h1']),
        Paragraph("[1] F. Pedregosa et al., &ldquo;Scikit-learn: Machine learning in Python,&rdquo; <i>JMLR</i>, vol. 12, pp. 2825&ndash;2830, 2011.", styles['ref']),
        Paragraph("[2] Z. Thoutt, &ldquo;Wine Reviews Dataset (WineEnthusiast 130k),&rdquo; Kaggle, 2017.", styles['ref'])
    ]

    build_pdf(out_path, "B2", "Predicting Wine Critic Scores from Tasting Notes and Metadata", p1_c1, p1_c2, p2_c1, p2_c2)

# ----------------- TASK C1 BUILDER -----------------
def generate_c1_report():
    out_path = os.path.join(ROOT_DIR, "C1_English_Urdu_Translation", "report", f"{SAP_ID}_C1_Report.pdf")
    fig_dir = os.path.join(ROOT_DIR, "C1_English_Urdu_Translation", "figures")
    styles = create_styles()

    p1_c1 = [
        Paragraph("1. Introduction", styles['h1']),
        Paragraph("English-to-Urdu Neural Machine Translation (NMT) presents significant linguistic divergence: shifting Subject-Verb-Object (SVO) English clauses into Subject-Object-Verb (SOV) Urdu structure, rich inflectional morphology, Perso-Arabic script rendering, and severe web-corpus noise. In this study, we implement a rigorous six-stage parallel corpus cleaning pipeline over OPUS-100 (753,913 raw pairs &rarr; 431,215 valid pairs; 75,000-pair training subset) and train SentencePiece BPE tokenizers (8,000 subwords per language). We train a 14.2M-parameter Bidirectional GRU encoder with Bahdanau Additive Attention from scratch on Tesla T4 GPU and benchmark Greedy vs. Beam Search (<i>k</i>=4) decoding against pretrained <code>Helsinki-NLP/opus-mt-en-ur</code> (MarianMT). Our primary finding is that Beam Search boosts Model 1 sacreBLEU from <b>3.52</b> to <b>3.87</b> (chrF <b>17.74</b>), whereas pretrained MarianMT achieves <b>25.71 sacreBLEU</b> (<b>44.93 chrF</b>) on the exact same 2,000 test pairs.", styles['body']),
        Paragraph("2. Problem Statement", styles['h1']),
        Paragraph("Given an English token sequence <b>x</b> = (<i>x</i><sub>1</sub>, ..., <i>x</i><sub>T</sub>), the objective is to generate a fluent, semantically faithful Urdu translation <b>y</b> = (<i>y</i><sub>1</sub>, ..., <i>y</i><sub>T'</sub>). Primary evaluation uses corpus-level <b>sacreBLEU</b> and character n-gram <b>chrF</b> across 2,000 official holdout pairs, analyzed across source sentence length buckets.", styles['body']),
        Paragraph("3. Dataset Used", styles['h1']),
        Paragraph("We utilize the official <b>OPUS-100 (<code>en-ur</code>)</b> parallel corpus (753,913 train / 2,000 val / 2,000 test). Step-by-step filtering removes exact duplicates (&minus;29,505 &rarr; 724,408), non-Urdu script pairs missing Unicode <code>U+0600&ndash;06FF</code> (&rarr; 722,898), sentences exceeding 30 words (&rarr; 434,249), and extreme length-ratio outliers (&gt;3.0, leaving 431,215), from which 75,000 clean training pairs are drawn (seed 42).", styles['body']),
        Paragraph("4. Dataset Statistics", styles['h1']),
        Paragraph("Table 1 details corpus statistics and tokenization comparisons. Subword SentencePiece BPE (8k vocabulary) slashes Urdu test out-of-vocabulary (OOV) rate from <b>5.83%</b> (word-level, min_freq=3) down to <b>0.863%</b>.", styles['body'])
    ]

    t1_data = [
        [Paragraph("<b>Property</b>", styles['table_head']), Paragraph("<b>Value</b>", styles['table_head'])],
        [Paragraph("Raw / Cleaned Train Pool", styles['table_cell_l']), Paragraph("753,913 / 431,215", styles['table_cell'])],
        [Paragraph("Experiment Splits (Tr / Va / Te)", styles['table_cell_l']), Paragraph("75,000 / 2,000 / 2,000", styles['table_cell'])],
        [Paragraph("Mean / Median Words (EN | UR)", styles['table_cell_l']), Paragraph("13.84/13.0 | 16.00/15.0", styles['table_cell'])],
        [Paragraph("Raw Word Vocab (EN / UR)", styles['table_cell_l']), Paragraph("37,185 / 22,237", styles['table_cell'])],
        [Paragraph("Word Test OOV (EN | UR)", styles['table_cell_l']), Paragraph("8.60% | 5.83%", styles['table_cell'])],
        [Paragraph("SentencePiece BPE (UR OOV)", styles['table_cell_l']), Paragraph("8k merges (0.863% OOV)", styles['table_cell'])]
    ]
    t1 = Table(t1_data, colWidths=[COL_W*0.54, COL_W*0.46])
    t1.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    fig1_img = RLImage(os.path.join(fig_dir, "c1_eda_distributions.png"), width=COL_W, height=COL_W*0.35)

    t2_data = [
        [Paragraph("<b>Component</b>", styles['table_head']), Paragraph("<b>Configuration</b>", styles['table_head'])],
        [Paragraph("Tokenization", styles['table_cell_l']), Paragraph("SentencePiece BPE (8,000 EN / 8,000 UR)", styles['table_cell_l'])],
        [Paragraph("Model 1 Encoder/Decoder", styles['table_cell_l']), Paragraph("2L BiGRU (h=256) + Bahdanau Attn + GRU (512)", styles['table_cell_l'])],
        [Paragraph("Training &amp; Params", styles['table_cell_l']), Paragraph("14,201,920 params; Adam, TF=0.5, early stop Ep5", styles['table_cell_l'])],
        [Paragraph("Model 2 Pretrained", styles['table_cell_l']), Paragraph("Helsinki-NLP/opus-mt-en-ur (MarianMT, beam=4)", styles['table_cell_l'])]
    ]
    t2 = Table(t2_data, colWidths=[COL_W*0.36, COL_W*0.64])
    t2.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    p1_c2 = [
        t1,
        Paragraph("<b>Table 1:</b> OPUS-100 dataset cleaning and SentencePiece BPE statistics.", styles['caption']),
        fig1_img,
        Paragraph("<b>Figure 1:</b> English source and Urdu target word-count distributions on the cleaned training corpus.", styles['caption']),
        Paragraph("5. Methodology", styles['h1']),
        Paragraph("<b>5.1 Learning Setting:</b> Sequence-to-sequence conditional language modeling comparing a recurrent encoder-decoder trained from scratch (Model 1) against a pretrained Transformer NMT model (Model 2) on a Google Colab Tesla T4 GPU.", styles['body']),
        Paragraph("<b>5.2 Split &amp; Leakage Protocol:</b> SentencePiece BPE vocabularies (8k merges each) fit strictly on the 75,000 cleaned training pairs. Validation loss guides early stopping (best 6.0631 at epoch 2; stopped at epoch 5 after 799.4s); test inference executes once on 2,000 official holdout sentences.", styles['body']),
        Paragraph("<b>5.3 Parameter Settings:</b> Key model and decoding configurations appear in Table 2.", styles['body']),
        t2,
        Paragraph("<b>Table 2:</b> Sequence-to-sequence architecture and decoding settings.", styles['caption'])
    ]

    t3_data = [
        [Paragraph("<b>Model / Decoding</b>", styles['table_head']), Paragraph("<b>sacreBLEU</b>", styles['table_head']), Paragraph("<b>chrF</b>", styles['table_head']), Paragraph("<b>Time (s)</b>", styles['table_head'])],
        [Paragraph("Model 1 (BiGRU+Attn Greedy)", styles['table_cell_l']), Paragraph("3.52", styles['table_cell']), Paragraph("17.29", styles['table_cell']), Paragraph("39.6", styles['table_cell'])],
        [Paragraph("Model 1 (BiGRU+Attn Beam k=4)", styles['table_cell_l']), Paragraph("3.87", styles['table_cell']), Paragraph("17.74", styles['table_cell']), Paragraph("322.9", styles['table_cell'])],
        [Paragraph("<b>Model 2 (Pretrained MarianMT)</b>", styles['table_cell_l']), Paragraph("<b>25.71</b>", styles['table_cell']), Paragraph("<b>44.93</b>", styles['table_cell']), Paragraph("<b>105.2</b>", styles['table_cell'])]
    ]
    t3 = Table(t3_data, colWidths=[COL_W*0.49, COL_W*0.18, COL_W*0.16, COL_W*0.17])
    t3.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    t4_data = [
        [Paragraph("<b>Source Length</b>", styles['table_head']), Paragraph("<b>N</b>", styles['table_head']), Paragraph("<b>M1 Greedy</b>", styles['table_head']), Paragraph("<b>M1 Beam</b>", styles['table_head']), Paragraph("<b>MarianMT</b>", styles['table_head'])],
        [Paragraph("1&ndash;5 words", styles['table_cell_l']), Paragraph("446", styles['table_cell']), Paragraph("3.66", styles['table_cell']), Paragraph("3.95", styles['table_cell']), Paragraph("<b>27.93</b>", styles['table_cell'])],
        [Paragraph("6&ndash;10 words", styles['table_cell_l']), Paragraph("457", styles['table_cell']), Paragraph("3.75", styles['table_cell']), Paragraph("4.48", styles['table_cell']), Paragraph("25.00", styles['table_cell'])],
        [Paragraph("11&ndash;15 words", styles['table_cell_l']), Paragraph("263", styles['table_cell']), Paragraph("<b>6.08</b>", styles['table_cell']), Paragraph("<b>6.41</b>", styles['table_cell']), Paragraph("25.74", styles['table_cell'])],
        [Paragraph("16&ndash;25 words", styles['table_cell_l']), Paragraph("367", styles['table_cell']), Paragraph("5.18", styles['table_cell']), Paragraph("5.91", styles['table_cell']), Paragraph("22.78", styles['table_cell'])],
        [Paragraph("26+ words", styles['table_cell_l']), Paragraph("467", styles['table_cell']), Paragraph("2.19", styles['table_cell']), Paragraph("2.39", styles['table_cell']), Paragraph("26.76", styles['table_cell'])]
    ]
    t4 = Table(t4_data, colWidths=[COL_W*0.28, COL_W*0.13, COL_W*0.20, COL_W*0.19, COL_W*0.20])
    t4.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    fig2_img = RLImage(os.path.join(fig_dir, "c1_bleu_by_length.png"), width=COL_W, height=COL_W*0.44)
    fig3_img = RLImage(os.path.join(fig_dir, "c1_attention_heatmaps.png"), width=COL_W, height=COL_W*0.35)

    p2_c1 = [
        Paragraph("6. Results and Analysis", styles['h1']),
        Paragraph("<b>6.1 Results:</b> Overall 2,000-pair holdout scores appear in Table 3, and length-bucket BLEU breakdowns appear in Table 4.", styles['body']),
        t3,
        Paragraph("<b>Table 3:</b> Official 2,000-pair OPUS-100 test results. Best in bold.", styles['caption']),
        t4,
        Paragraph("<b>Table 4:</b> Corpus sacreBLEU stratified by source word length.", styles['caption']),
        fig2_img,
        Paragraph("<b>Figure 2:</b> Translation quality across sentence length buckets.", styles['caption']),
        fig3_img,
        Paragraph("<b>Figure 3:</b> Bahdanau attention heatmaps contrasting colloquial input (repetition collapse) vs. formal input alignment.", styles['caption'])
    ]

    p2_c2 = [
        Paragraph("<b>6.2 Analysis:</b> Beam search (<i>k</i>=4) improves Model 1 by +0.35 sacreBLEU (3.52 &rarr; 3.87) and +0.45 chrF at an 8.2&times; decoding latency cost (39.6s &rarr; 322.9s). Stratified BLEU exposes recurrent memory limits: Model 1 peaks on medium 11&ndash;15 word sentences (6.41 BLEU) before collapsing on 26+ word sentences (2.39 BLEU), whereas MarianMT maintains 22.78&ndash;27.93 BLEU across all lengths.", styles['body']),
        Paragraph("Training loss drops smoothly (5.17 &rarr; 3.17) while validation loss plateaus early (6.0631 at epoch 2), highlighting domain shift between noisy web training pairs and cleaner holdout sentences. Inspecting the 10 qualitative outputs confirms three concrete failure modes: (1) Model 1 degenerates into repetitive subword loops (<i>&ldquo;&hellip;iandandand&hellip;&rdquo;</i>) on long multi-clause inputs and unknown slangs (<i>&ldquo;UM, HE'S MY MOM'S BOYFRIEND&rdquo;</i>); (2) Model 1 correctly translates short religious idioms (<i>&ldquo;He created man&rdquo;</i>) present in OPUS-100; and (3) noisy test references (e.g., untranslated <i>&ldquo;paper size&rdquo;</i>) penalize MarianMT even when its Urdu output is accurate.", styles['body']),
        Paragraph("7. Conclusion", styles['h1']),
        Paragraph("Six-stage filtering and 8k SentencePiece BPE reduce Urdu OOV to 0.863%, enabling a 14.2M-parameter BiGRU+Attention NMT baseline to reach 3.87 BLEU under Beam Search, while pretrained MarianMT delivers 25.71 sacreBLEU (44.93 chrF). Future work should add label smoothing, byte-fallback subwords, and Transformer layers.", styles['body']),
        Paragraph("AI Use Disclosure", styles['h1']),
        Paragraph("I used Antigravity / Gemini 4 Hydrogen (High) Development Agent for SentencePiece BPE scaffolding, Bahdanau attention decoder code, and IEEE PDF compilation. All model training on Google Colab Tesla T4 GPU and all sacreBLEU/chrF evaluations were executed and verified directly from notebook outputs.", styles['body']),
        Paragraph("References", styles['h1']),
        Paragraph("[1] D. Bahdanau, K. Cho, and Y. Bengio, &ldquo;Neural machine translation by jointly learning to align and translate,&rdquo; in <i>ICLR</i>, 2015.", styles['ref']),
        Paragraph("[2] J. Tiedemann and S. Thottingal, &ldquo;OPUS-MT &ndash; Building open translation services for the World,&rdquo; in <i>EAMT</i>, pp. 479&ndash;480, 2020.", styles['ref'])
    ]

    build_pdf(out_path, "C1", "English-to-Urdu Neural Machine Translation", p1_c1, p1_c2, p2_c1, p2_c2)

# ----------------- TASK C2 BUILDER -----------------
def generate_c2_report():
    out_path = os.path.join(ROOT_DIR, "C2_News_Summarisation", "report", f"{SAP_ID}_C2_Report.pdf")
    fig_dir = os.path.join(ROOT_DIR, "C2_News_Summarisation", "figures")
    styles = create_styles()

    p1_c1 = [
        Paragraph("1. Introduction", styles['h1']),
        Paragraph("Extreme abstractive news summarisation compresses multi-paragraph journalism into a single concise introductory sentence, demanding semantic synthesis rather than verbatim sentence copying. Using a fixed-seed 20k/1k/1k partition of BBC XSum (18.26&times; mean compression, <b>83.09% novel summary bigrams</b>), we compare three paradigms on Tesla T4 GPU: an extractive <b>Lead-1</b> heuristic, a recurrent <b>GRU + Bahdanau Attention</b> Seq2Seq model trained from scratch, and fine-tuned <b><code>t5-small</code></b> (3 epochs, beam search with 3-gram blocking). Our primary finding is that fine-tuned <code>t5-small</code> achieves <b>31.06 ROUGE-1 / 9.90 ROUGE-2 / 24.30 ROUGE-L</b> across 1,000 test articles, nearly doubling Model 1 ROUGE-1 (<b>17.21</b>) and Lead-1 (<b>16.76</b>). Crucially, a structured 20-sample audit reveals factual entity/outcome hallucinations in <b>14 of 20</b> Model 2 outputs, linking XSum's extreme novelty rate directly to hallucination risk.", styles['body']),
        Paragraph("2. Problem Statement", styles['h1']),
        Paragraph("Given an input news article truncated to 400 tokens, generate a grammatical, single-sentence summary matching BBC headline brevity (~22 words). Evaluation uses corpus <b>ROUGE-1, ROUGE-2, ROUGE-L (F1)</b> and mean generated length, paired with a mandatory 20-sample human factual audit.", styles['body']),
        Paragraph("3. Dataset Used", styles['h1']),
        Paragraph("We use fixed-seed (<code>SEED=42</code>) subsets sampled from official <code>EdinburghNLP/xsum</code> partitions (204,045 train / 11,332 val / 11,334 test): <b>20,000 train / 1,000 validation / 1,000 test</b> articles. Zero records overlap across partitions.", styles['body']),
        Paragraph("4. Dataset Statistics", styles['h1']),
        Paragraph("Table 1 and Figure 1 characterize length skew and extreme abstractiveness: 83.09% of reference summary bigrams never appear in the source article, rendering purely extractive methods structurally weak.", styles['body'])
    ]

    t1_data = [
        [Paragraph("<b>Property</b>", styles['table_head']), Paragraph("<b>Value</b>", styles['table_head'])],
        [Paragraph("Splits (Train / Val / Test)", styles['table_cell_l']), Paragraph("20,000 / 1,000 / 1,000", styles['table_cell'])],
        [Paragraph("Article Mean / Med / P95", styles['table_cell_l']), Paragraph("379.1 / 302.0 / 936.0 words", styles['table_cell'])],
        [Paragraph("Summary Mean / Med / P95", styles['table_cell_l']), Paragraph("21.7 / 22.0 / 30.0 words", styles['table_cell'])],
        [Paragraph("Mean Compression Ratio", styles['table_cell_l']), Paragraph("18.26&times; (Article / Summary)", styles['table_cell'])],
        [Paragraph("Novel Summary Bigrams", styles['table_cell_l']), Paragraph("83.09% unseen in source", styles['table_cell'])]
    ]
    t1 = Table(t1_data, colWidths=[COL_W*0.50, COL_W*0.50])
    t1.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    fig1_img = RLImage(os.path.join(fig_dir, "c2_eda_distributions.png"), width=COL_W, height=COL_W*0.35)

    t2_data = [
        [Paragraph("<b>Model</b>", styles['table_head']), Paragraph("<b>Training / Decoding Settings</b>", styles['table_head'])],
        [Paragraph("Lead-1 Baseline", styles['table_cell_l']), Paragraph("First sentence extraction (extractive ceiling)", styles['table_cell_l'])],
        [Paragraph("Model 1 (GRU+Attn)", styles['table_cell_l']), Paragraph("Vocab 15k; max_src=400, tgt=40; Ep6 best Val 6.4088", styles['table_cell_l'])],
        [Paragraph("<b>Model 2 (t5-small)</b>", styles['table_cell_l']), Paragraph("<b>3 epochs (1144s), Val 2.4591, beam=4, no_rep=3</b>", styles['table_cell_l'])]
    ]
    t2 = Table(t2_data, colWidths=[COL_W*0.35, COL_W*0.65])
    t2.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    p1_c2 = [
        t1,
        Paragraph("<b>Table 1:</b> XSum subsampled corpus length and novelty statistics.", styles['caption']),
        fig1_img,
        Paragraph("<b>Figure 1:</b> Source article and reference summary word-count distributions.", styles['caption']),
        Paragraph("5. Methodology", styles['h1']),
        Paragraph("<b>5.1 Learning Setting:</b> Benchmarking non-parametric extractive <b>Lead-1</b>, from-scratch <b>GRU + Bahdanau Attention</b> Seq2Seq, and fine-tuned <b><code>t5-small</code></b> on a Google Colab Tesla T4 GPU.", styles['body']),
        Paragraph("<b>5.2 Training &amp; Validation Protocol:</b> All vocabularies (15k words for Model 1) fit strictly on the 20k training split. Model 1 uses early stopping on validation cross-entropy (best <b>6.4088</b> at epoch 4, stopped epoch 6 in 1199.0s). Model 2 fine-tunes <code>t5-small</code> for 3 epochs (Train loss 2.8047 &rarr; 2.4671; Val loss 2.5204 &rarr; <b>2.4591</b> in 1144.4s).", styles['body']),
        Paragraph("<b>5.3 Inference Settings:</b> Key model and decoding configurations appear in Table 2.", styles['body']),
        t2,
        Paragraph("<b>Table 2:</b> Model training and decoding configurations.", styles['caption'])
    ]

    t3_data = [
        [Paragraph("<b>Model</b>", styles['table_head']), Paragraph("<b>R-1</b>", styles['table_head']), Paragraph("<b>R-2</b>", styles['table_head']), Paragraph("<b>R-L</b>", styles['table_head']), Paragraph("<b>Avg Len</b>", styles['table_head'])],
        [Paragraph("Lead-1 Baseline", styles['table_cell_l']), Paragraph("16.76", styles['table_cell']), Paragraph("1.62", styles['table_cell']), Paragraph("12.36", styles['table_cell']), Paragraph("21.1 w", styles['table_cell'])],
        [Paragraph("Model 1 (GRU+Attn)", styles['table_cell_l']), Paragraph("17.21", styles['table_cell']), Paragraph("3.20", styles['table_cell']), Paragraph("15.17", styles['table_cell']), Paragraph("18.0 w", styles['table_cell'])],
        [Paragraph("<b>Model 2 (t5-small)</b>", styles['table_cell_l']), Paragraph("<b>31.06</b>", styles['table_cell']), Paragraph("<b>9.90</b>", styles['table_cell']), Paragraph("<b>24.30</b>", styles['table_cell']), Paragraph("17.6 w", styles['table_cell'])]
    ]
    t3 = Table(t3_data, colWidths=[COL_W*0.41, COL_W*0.14, COL_W*0.14, COL_W*0.14, COL_W*0.17])
    t3.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    t4_data = [
        [Paragraph("<b>Audit Category (N=20 Model 2)</b>", styles['table_head']), Paragraph("<b>Count</b>", styles['table_head']), Paragraph("<b>Concrete Verified Failure Examples</b>", styles['table_head'])],
        [Paragraph("Person / Club / Loc Swap", styles['table_cell_l']), Paragraph("9 / 20", styles['table_cell']), Paragraph("David vs Ryan Allsop; Dunham Massey; Edinburgh", styles['table_cell_l'])],
        [Paragraph("Outcome / Verdict Inversion", styles['table_cell_l']), Paragraph("3 / 20", styles['table_cell']), Paragraph("Denied charge &rarr; guilty; hurt &rarr; killed", styles['table_cell_l'])],
        [Paragraph("Fabricated Duration / Quote", styles['table_cell_l']), Paragraph("2 / 20", styles['table_cell']), Paragraph("Loan &rarr; two-year deal; Morgan &ldquo;a gaze&rdquo;", styles['table_cell_l'])],
        [Paragraph("Factually Grounded", styles['table_cell_l']), Paragraph("6 / 20", styles['table_cell']), Paragraph("Osborne surplus target; Coventry talks; School Day", styles['table_cell_l'])]
    ]
    t4 = Table(t4_data, colWidths=[COL_W*0.36, COL_W*0.14, COL_W*0.50])
    t4.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 0.6, colors.black),
        ('LINEBELOW', (0,0), (-1,0), 0.5, colors.black),
        ('LINEBELOW', (0,-1), (-1,-1), 0.6, colors.black),
        ('TOPPADDING', (0,0), (-1,-1), 1),
        ('BOTTOMPADDING', (0,0), (-1,-1), 1)
    ]))

    fig2_img = RLImage(os.path.join(fig_dir, "c2_loss_curves.png"), width=COL_W, height=COL_W*0.35)

    p2_c1 = [
        Paragraph("6. Results and Analysis", styles['h1']),
        Paragraph("<b>6.1 Results:</b> Test evaluation across 1,000 holdout articles appears in Table 3, training dynamics in Figure 2, and our 20-sample hallucination breakdown in Table 4.", styles['body']),
        t3,
        Paragraph("<b>Table 3:</b> Holdout ROUGE F1 scores (1,000 XSum articles). Best in bold.", styles['caption']),
        fig2_img,
        Paragraph("<b>Figure 2:</b> Training and validation cross-entropy loss curves for GRU+Attention (left) vs. fine-tuned t5-small (right).", styles['caption']),
        t4,
        Paragraph("<b>Table 4:</b> Manual factual audit across 20 test Model 2 summaries.", styles['caption'])
    ]

    p2_c2 = [
        Paragraph("<b>6.2 Analysis:</b> Fine-tuned <code>t5-small</code> achieves huge gains (+13.85 ROUGE-1 and +6.70 ROUGE-2 over Model 1) with concise 17.6-word summaries matching BBC headline structure. While Model 1 slightly edges Lead-1 on ROUGE-2 (3.20 vs. 1.62) and ROUGE-L (15.17 vs. 12.36), side-by-side inspection reveals severe <code>&lt;unk&gt;</code> saturation and grammatical repetition loops (e.g., <i>&ldquo;a woman who was a a a&hellip;&rdquo;</i>, <i>&ldquo;the irish irish irish&rdquo;</i>) due to its closed 15k vocabulary and recurrent bottleneck.", styles['body']),
        Paragraph("Conversely, auditing all 20 exported <code>t5-small</code> summaries exposes fluency masking frequent factual hallucinations (<b>14 of 20</b> contain clear errors). Specifically: (1) first names and contract terms hallucinate from training priors (<i>Ryan Allsop</i> becomes <i>&ldquo;striker David Allsop&rdquo;</i> on a <i>&ldquo;two-year deal&rdquo;</i>; <i>Gordon Strachan</i> becomes <i>&ldquo;David Strachan&rdquo;</i>); (2) legal/medical outcomes invert (suspect who <i>denied</i> ricin charge is summarized as <i>&ldquo;found guilty of attempted murder&rdquo;</i>; injured survivor Sarah Johnson described as <i>&ldquo;killed&rdquo;</i>); and (3) extrinsic places (<i>&ldquo;Edinburgh&rdquo;</i>, <i>&ldquo;Dunham Massey&rdquo;</i>, <i>&ldquo;Vale of Glamorgan&rdquo;</i>) appear ungrounded. Because XSum pairs contain 83.09% novel bigrams, maximum-likelihood training encourages confident guessing of plausible-sounding facts.", styles['body']),
        Paragraph("7. Conclusion", styles['h1']),
        Paragraph("Pretrained sequence-to-sequence Transformers (<code>t5-small</code>, ROUGE-1 31.06) dramatically outperform extractive Lead-1 (16.76) and recurrent Seq2Seq models (17.21) on XSum, eliminating repetition collapse. However, extreme dataset abstractiveness causes 70% hallucination incidence on factual entities and verdicts. Future deployment requires NLI reranking or factual consistency decoding.", styles['body']),
        Paragraph("AI Use Disclosure", styles['h1']),
        Paragraph("I used Antigravity / Gemini 4 Hydrogen (High) Development Agent for XSum PyTorch Dataset scaffolding, Seq2Seq/T5 evaluation loops, and IEEE PDF compilation. All GPU training runs on Google Colab Tesla T4 GPU, ROUGE scores, and the 20-sample hallucination audit were verified directly from executed notebook outputs.", styles['body']),
        Paragraph("References", styles['h1']),
        Paragraph("[1] S. Narayan, S. B. Cohen, and M. Lapata, &ldquo;Don't give me the details, just the summary! Topic-aware convolutional neural networks for extreme summarization,&rdquo; in <i>EMNLP</i>, 2018.", styles['ref']),
        Paragraph("[2] C. Raffel et al., &ldquo;Exploring the limits of transfer learning with a unified text-to-text transformer,&rdquo; <i>JMLR</i>, vol. 21, pp. 1&ndash;67, 2020.", styles['ref'])
    ]

    build_pdf(out_path, "C2", "Abstractive News Summarisation on XSum", p1_c1, p1_c2, p2_c1, p2_c2)

if __name__ == "__main__":
    generate_a1_report()
    generate_a2_report()
    generate_a3_report()
    generate_b1_report()
    generate_b2_report()
    generate_b3_report()
    generate_c1_report()
    generate_c2_report()
    generate_c3_report()
    print("All 9 compiled IEEE reports updated successfully!")
