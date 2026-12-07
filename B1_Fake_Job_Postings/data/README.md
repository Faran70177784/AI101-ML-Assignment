# Dataset & Execution Guide: Task B1 (Fraudulent Job Postings Detection)

## 1. Dataset Overview
- **Dataset Source:** Kaggle: [`shivamb/real-or-fake-fake-jobposting-prediction`](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) (EMSCAD — Employment Scam Aegean Dataset)
- **Official Citation:** S. Vidros, C. Kolias, G. Kambourakis, and L. Akoglu, "Automatic detection of online recruitment frauds: Characteristics, methods, and a public dataset," *Future Internet*, vol. 9, no. 1, p. 6, 2017.
- **Dataset Scope:** 17,880 job postings $\times$ 17 input fields; severely imbalanced binary target (`fraudulent = 1`: 866 postings, $\approx 4.84\%$).

## 2. Leakage Prevention & Splitting
- Stratified 70/15/15 train/validation/test split (`12,516 / 2,682 / 2,682`) with `random_state=42`.
- `ColumnTransformer` wraps `SimpleImputer`/`StandardScaler` (numeric + missingness flags), `OneHotEncoder` (top categories), and `TfidfVectorizer` (word uni-/bi-grams on concatenated text), all fitted strictly on the training split.
- Decision thresholds maximizing fraud F1 are selected exclusively on the validation split.

## 3. Colab Execution Guide
1. Upload `B1_Fake_Job_Postings/B1_notebook.ipynb` to Google Colab.
2. Run all cells sequentially; the notebook automatically acquires the dataset via `kagglehub` and packages `b1_artifacts.zip` at the end.
3. Extract `b1_artifacts.zip` into `B1_Fake_Job_Postings/figures/`.
