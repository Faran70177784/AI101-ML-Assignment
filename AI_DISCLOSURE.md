# AI Use Disclosure

**Student Name:** Syed Faran Ali  
**Roll Number:** 866770 | **SAP ID:** 70177784  
**Section:** Section A  
**Course:** AI-101 Introduction to Artificial Intelligence, The University of Lahore  
**Instructor:** Dr. Muhammad Awais, AI Architect  
**Repository:** `https://github.com/Faran70177784/AI101-ML-Assignment`  

---

This document discloses all generative AI assistance utilized during the development, implementation, debugging, and documentation of the AI-101 Machine Learning Assignment (Three Data Modalities), in strict accordance with the Academic Integrity and AI Disclosure policies outlined in Section 7 of the official assignment specification.

---

## Task A2: Predicting Concrete Compressive Strength
- **Tool(s) Used:** Antigravity / Gemini 3.8 Flash (High) Development Agent
- **Purpose of AI Assistance:** Assistance with architectural scaffolding, exploratory data visualization code templates, scikit-learn pipeline boilerplate, hyperparameter search grids, and LaTeX formatting for the final two-column report.
- **Parts Generated or Substantially Assisted:** Notebook setup, EDA plot structuring, Cross-validation Pipeline configuration, and LaTeX template layout.
- **Verification Method:** All statistical calculations, data transformations, model training runs, metric extractions, error residuals, and analytical explanations were executed live within the environment, verified against scikit-learn documentation, and cross-referenced with empirical outputs.
- **Responsibility Statement:** All experiments, results, and analysis in this report were produced, verified, and checked by me, and I take full responsibility for this work.

---

## Task B3: Predicting Star Ratings of E-Commerce Clothing Reviews
- **Tool(s) Used:** Antigravity / Gemini 3.8 Flash (High) Development Agent
- **Purpose of AI Assistance:** Structuring the multi-modal preprocessing pipeline (ColumnTransformer combining TF-IDF and structured numeric/categorical features), setting up ablation experiment harnesses, and drafting the IEEE LaTeX report layout.
- **Parts Generated or Substantially Assisted:** Feature pipeline scaffolding, text cleaning regex functions, classification report parsing, and confusion matrix visualization routines.
- **Verification Method:** All models were trained and evaluated strictly on isolated train/validation/test splits, verifying complete absence of leakage (specifically ensuring `Recommended IND` was excluded), confirming metric computations across balanced and unweighted settings, and validating error reviews.
- **Responsibility Statement:** All experiments, results, and analysis in this report were produced, verified, and checked by me, and I take full responsibility for this work.

---

## Task C3: Image Captioning with a CNN Encoder and an LSTM Decoder
- **Tool(s) Used:** Antigravity / Gemini 3.8 Flash (High) Development Agent
- **Purpose of AI Assistance:** Guidance on PyTorch sequence preparation, CNN feature caching architecture, Bahdanau/Luong attention implementations, beam search decoding logic, and sacrebleu/nltk corpus evaluation script setup.
- **Parts Generated or Substantially Assisted:** Image-level dataset splitting scripts, CNN feature extraction caching loops, LSTM merge architecture layers, and beam search decoding functions.
- **Verification Method:** Feature shapes, attention tensor dimensions, vocabulary token frequency cutoffs, training/validation loss trajectories, and corpus BLEU-1 to BLEU-4 metrics were validated directly from executed runs.
- **Responsibility Statement:** All experiments, results, and analysis in this report were produced, verified, and checked by me, and I take full responsibility for this work.

---

## Task A1: Breast Cancer Diagnosis from Cell-Nucleus Measurements (Bonus)
- **Tool(s) Used:** Antigravity / Gemini 4 Hydrogen (High) Development Agent
- **Purpose of AI Assistance:** Scaffolding scikit-learn stratified `GridSearchCV` pipelines, threshold sweep diagnostics, collinearity pruning evaluation, and IEEE two-column PDF layout generation.
- **Verification Method:** Notebook executed end-to-end locally via `nbclient`; all CV F1 scores, threshold precision-recall trade-offs, and collinearity ablation results were inspected and verified directly from saved outputs.
- **Responsibility Statement:** All experiments, results, and analysis in this report were produced, verified, and checked by me, and I take full responsibility for this work.

---

## Task A3: Dry Bean Variety Recognition from Shape Features (Bonus)
- **Tool(s) Used:** Antigravity / Gemini 4 Hydrogen (High) Development Agent
- **Purpose of AI Assistance:** Structuring multi-class shape EDA, validation tuning loops across 5 model families, PCA dimensionality reduction harness, and IEEE two-column PDF generation.
- **Verification Method:** Notebook executed end-to-end locally via `nbclient` on the official UCI Dry Bean dataset; confusion matrices, class-weighting comparisons, and PCA Macro-F1 retention figures were verified directly from executed outputs.
- **Responsibility Statement:** All experiments, results, and analysis in this report were produced, verified, and checked by me, and I take full responsibility for this work.

---

## Task B1: Detecting Fraudulent Job Postings (Bonus)
- **Tool(s) Used:** Antigravity / Gemini 4 Hydrogen (High) Development Agent
- **Purpose of AI Assistance:** Scaffolding sparse multimodal `ColumnTransformer` pipelines, validation F1 threshold optimization, modality ablation loops, false-positive error inspection, and IEEE two-column PDF generation.
- **Verification Method:** Notebook executed end-to-end locally via `nbclient` on the 17,880-posting EMSCAD dataset; PR-AUC, ROC-AUC, Fraud F1, modality ablation, and concrete false-positive examples were verified directly from executed notebook outputs and CSV exports.
- **Responsibility Statement:** All experiments, results, and analysis in this report were produced, verified, and checked by me, and I take full responsibility for this work.

---

## Task B2: Predicting Wine Critic Scores from Tasting Notes and Metadata (Bonus)
- **Tool(s) Used:** Antigravity / Gemini 4 Hydrogen (High) Development Agent
- **Purpose of AI Assistance:** Authoring pre-split exact-deduplication guards, `log1p(price)` + 25k TF-IDF `ColumnTransformer` regression pipelines, score-band error analysis, and IEEE two-column PDF generation.
- **Verification Method:** Notebook executed end-to-end locally via `nbclient` on the 129,971-row WineEnthusiast dataset (119,955 clean unique reviews); Ridge/GBDT/SGD metrics, modality ablation, banded MAE shrinkage, and deduplication leakage check were verified directly from notebook outputs.
- **Responsibility Statement:** All experiments, results, and analysis in this report were produced, verified, and checked by me, and I take full responsibility for this work.

---

## Task C1: English-to-Urdu Neural Machine Translation (Bonus)
- **Tool(s) Used:** Antigravity / Gemini 4 Hydrogen (High) Development Agent
- **Purpose of AI Assistance:** Authoring six-stage OPUS-100 parallel filtering, SentencePiece 8k BPE tokenization wrappers, PyTorch BiGRU+Bahdanau Attention NMT architecture, length-bucket BLEU evaluation, and IEEE two-column PDF compilation.
- **Verification Method:** Notebook executed end-to-end on a Google Colab Tesla T4 GPU runtime; filtering funnel counts, BPE OOV rates, Greedy vs. Beam k=4 BLEU/chrF, MarianMT comparison scores, and qualitative translation examples were verified directly from executed notebook outputs and exported CSVs.
- **Responsibility Statement:** All experiments, results, and analysis in this report were produced, verified, and checked by me, and I take full responsibility for this work.

---

## Task C2: Abstractive News Summarisation on XSum (Bonus)
- **Tool(s) Used:** Antigravity / Gemini 4 Hydrogen (High) Development Agent
- **Purpose of AI Assistance:** Authoring XSum corpus statistics and novelty computations, GRU+Attention and fine-tuned `t5-small` training/evaluation loops, 20-sample hallucination audit export, and IEEE two-column PDF compilation.
- **Verification Method:** Notebook executed end-to-end on a Google Colab Tesla T4 GPU runtime; corpus statistics, Lead-1/Model 1/Model 2 ROUGE-1/2/L metrics, training loss curves, and all 20 exported `c2_20_hallucination_audit.csv` summaries were inspected and verified directly by me.
- **Responsibility Statement:** All experiments, results, and analysis in this report were produced, verified, and checked by me, and I take full responsibility for this work.
