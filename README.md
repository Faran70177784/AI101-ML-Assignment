# AI101 - Machine Learning Assignment: Three Data Modalities

**The University of Lahore**  
**Department of Intelligent Systems**  
**Course:** Introduction to Artificial Intelligence (AI-101) | Fall 2026  
**Instructor:** Dr. Muhammad Awais, AI Architect  

---

## Student Identification & Selected Tasks

| Field | Detail |
| :--- | :--- |
| **Student Name** | Syed Faran Ali |
| **Roll Number** | 866770 |
| **SAP ID** | 70177784 |
| **Section** | Section A |
| **GitHub Repository** | `https://github.com/Faran70177784/AI101-ML-Assignment` |
| **Graded Pool A Task** | **A2**: Predicting Concrete Compressive Strength (Numerical Regression) |
| **Graded Pool B Task** | **B3**: Predicting Star Ratings of Clothing Reviews (Mixed Tabular + Text) |
| **Graded Pool C Task** | **C3**: Image Captioning with CNN-LSTM (Seq2Seq Image-to-Text) |
| **Bonus Tasks (Attempted)** | **All 6 Completed (Executed + Reports):** A1, A3, B1, B2, C1, C2 (+5 Bonus Eligible: 9/9 Complete) |

---

## Repository Structure & Deliverables

```text
AI101-ML-Assignment/
│
├── README.md                          <- Project overview, student info, and run guide
├── PROJECT_PLAN.md                    <- 8-phase engineering and delivery plan
├── REQUIREMENTS_TRACKER.md            <- Complete mapping of mandatory requirements & verification status
├── AI_DISCLOSURE.md                   <- Official AI use disclosure statement per assignment rules
├── requirements.txt                   <- Complete Python dependencies list
├── .gitignore                         <- Excludes datasets, venv, and large model weights (>50MB)
│
├── docs/                              <- Official assignment and template PDFs
│   ├── Assignment_ML_Three_Data_Modalities.pdf
│   └── Report_Template_Two_Column.pdf
│
├── A2_Concrete_Strength/              <- Pool A: Numerical Regression
│   ├── A2_notebook.ipynb              <- Executed Jupyter notebook with all outputs
│   ├── data/
│   │   └── README.md                  <- Dataset acquisition guide (UCI ID 165)
│   ├── figures/                       <- Generated EDA, residual, and regression plots
│   ├── models/                        <- Saved model parameters / pipelines (<50MB)
│   └── report/
│       ├── 70177784_A2_Report.pdf     <- Final 2-page double-column IEEE report
│       └── source/
│           └── A2_Report.tex          <- Complete LaTeX source
│
├── B3_Clothing_Reviews/               <- Pool B: Mixed Modality Classification
│   ├── B3_notebook.ipynb              <- Executed Jupyter notebook with all outputs
│   ├── data/
│   │   └── README.md                  <- Dataset acquisition guide (Kaggle)
│   ├── figures/                       <- Generated rating distributions, confusion matrices
│   ├── models/                        <- Saved model checkpoints (<50MB)
│   └── report/
│       ├── 70177784_B3_Report.pdf     <- Final 2-page double-column IEEE report
│       └── source/
│           └── B3_Report.tex          <- Complete LaTeX source
│
├── C3_Image_Captioning/               <- Pool C: Unstructured Seq2Seq
│   ├── C3_notebook.ipynb              <- Executed Jupyter notebook with all outputs
│   ├── data/
│   │   └── README.md                  <- Dataset acquisition guide (Flickr8k)
│   ├── figures/                       <- Training loss curves, qualitative sample captions
│   ├── models/                        <- Checkpoints & vocabulary artifacts (<50MB)
│   └── report/
│       ├── 70177784_C3_Report.pdf     <- Final 2-page double-column IEEE report
│       └── source/
│           └── C3_Report.tex          <- Complete LaTeX source
│
└── scripts/
    └── environment_check.py           <- Automated hardware & Python dependency verifier
```

---

## Quick Links to Notebooks & Reports

| Task ID | Role | Task Description | Notebook | Final Report (PDF) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A1** | Bonus (Pool A) | Breast Cancer Diagnosis | [A1_notebook.ipynb](A1_Breast_Cancer_Diagnosis/A1_notebook.ipynb) | [70177784_A1_Report.pdf](A1_Breast_Cancer_Diagnosis/report/70177784_A1_Report.pdf) | Complete |
| **A2** | **Graded (Pool A)** | Concrete Compressive Strength | [A2_notebook.ipynb](A2_Concrete_Strength/A2_notebook.ipynb) | [70177784_A2_Report.pdf](A2_Concrete_Strength/report/70177784_A2_Report.pdf) | Complete |
| **A3** | Bonus (Pool A) | Dry Bean Variety Recognition | [A3_notebook.ipynb](A3_Dry_Bean_Varieties/A3_notebook.ipynb) | [70177784_A3_Report.pdf](A3_Dry_Bean_Varieties/report/70177784_A3_Report.pdf) | Complete |
| **B1** | Bonus (Pool B) | Fraudulent Job Postings | [B1_notebook.ipynb](B1_Fake_Job_Postings/B1_notebook.ipynb) | [70177784_B1_Report.pdf](B1_Fake_Job_Postings/report/70177784_B1_Report.pdf) | Complete |
| **B2** | Bonus (Pool B) | Wine Critic Scores | [B2_notebook.ipynb](B2_Wine_Review_Scores/B2_notebook.ipynb) | [70177784_B2_Report.pdf](B2_Wine_Review_Scores/report/70177784_B2_Report.pdf) | Complete |
| **B3** | **Graded (Pool B)** | Clothing Review Star Ratings | [B3_notebook.ipynb](B3_Clothing_Reviews/B3_notebook.ipynb) | [70177784_B3_Report.pdf](B3_Clothing_Reviews/report/70177784_B3_Report.pdf) | Complete |
| **C1** | Bonus (Pool C) | English-to-Urdu Translation | [C1_notebook.ipynb](C1_English_Urdu_Translation/C1_notebook.ipynb) | [70177784_C1_Report.pdf](C1_English_Urdu_Translation/report/70177784_C1_Report.pdf) | Complete |
| **C2** | Bonus (Pool C) | Abstractive News Summarisation | [C2_notebook.ipynb](C2_News_Summarisation/C2_notebook.ipynb) | [70177784_C2_Report.pdf](C2_News_Summarisation/report/70177784_C2_Report.pdf) | Complete |
| **C3** | **Graded (Pool C)** | Flickr8k Image Captioning | [C3_notebook.ipynb](C3_Image_Captioning/C3_notebook.ipynb) | [70177784_C3_Report.pdf](C3_Image_Captioning/report/70177784_C3_Report.pdf) | Complete |

---

## Environment Setup & Execution Guide

### 1. Prerequisites
- Python 3.11 (Official course standard)
- Recommended: 8+ GB RAM, CPU or optional CUDA GPU

### 2. Virtual Environment Setup
```bash
# Verify Python 3.11 is available
py -3.11 --version

# Create dedicated virtual environment
py -3.11 -m venv ai-lab

# Activate virtual environment
# On Windows (PowerShell):
.\ai-lab\Scripts\Activate.ps1
# On Windows (Command Prompt):
.\ai-lab\Scripts\activate.bat
```

### 3. Install Required Dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run Environment Diagnostic
```bash
python scripts/environment_check.py
```

### 5. Running the Notebooks
Launch Jupyter Lab or Notebook server:
```bash
jupyter notebook
```
Navigate to the respective task directory and execute cells sequentially from top to bottom.
