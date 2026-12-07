# Dataset & Execution Guide: Task B2 (Wine Critic Score Prediction)

## 1. Dataset Overview
- **Dataset Source:** Kaggle: [`zynicide/wine-reviews`](https://www.kaggle.com/datasets/zynicide/wine-reviews) (`winemag-data-130k-v2.csv`)
- **Dataset Scope:** 129,971 raw wine reviews $\times$ 13 columns scraped from WineEnthusiast. Target variable: continuous integer critic score `points` ($80$–$100$).

## 2. Mandatory De-Duplication & Leakage Prevention
- **Clean Before Splitting:** The raw WineEnthusiast dataset contains ~9,983 exact duplicate reviews. Duplicates are removed **prior to splitting** so identical tasting notes do not leak from training into test evaluation.
- 80/10/10 train/validation/test split (`random_state=42`) performed strictly *after* de-duplication.
- `log(price)` median imputation + missing indicator, top-$N$ `OneHotEncoder`, and `TfidfVectorizer` are encapsulated in `ColumnTransformer` fitted exclusively on the training partition.

## 3. Colab Execution Guide
1. Upload `B2_Wine_Review_Scores/B2_notebook.ipynb` to Google Colab.
2. Run all cells sequentially; the notebook fetches `winemag-data-130k-v2.csv` via `kagglehub`, runs all models & ablations, and packages `b2_artifacts.zip`.
3. Extract `b2_artifacts.zip` into `B2_Wine_Review_Scores/figures/`.
