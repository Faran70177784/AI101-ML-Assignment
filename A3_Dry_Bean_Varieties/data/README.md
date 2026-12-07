# Dataset & Execution Guide: Task A3 (Dry Bean Variety Recognition)

## 1. Dataset Overview
- **Dataset Source:** UCI Machine Learning Repository (ID 602): [Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)
- **Direct Download Archive:** `https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip` (also via `ucimlrepo.fetch_ucirepo(id=602)`)
- **Official Citation:** M. Koklu and I. A. Ozkan, "Multiclass classification of dry beans using computer vision and machine learning techniques," *Computers and Electronics in Agriculture*, vol. 174, 105507, 2020.
- **Dataset Scope:** 13,611 grains $\times$ 16 numeric shape & dimensional features.
- **Target Variable:** 7 imbalanced bean varieties (`Dermason`: 3,546, `Sira`: 2,636, `Seker`: 2,027, `Horoz`: 1,928, `Cali`: 1,630, `Barbunya`: 1,322, `Bombay`: 522).

## 2. Reproducibility & Leakage Prevention
- Stratified 70/15/15 train/validation/test split (`9,527 / 2,042 / 2,042`) with `random_state=42`.
- `StandardScaler` and `PCA` projections ($k \in \{2, 4, 8, 16\}$) are fitted exclusively on the training split.
- Hyperparameters are tuned strictly on the validation set; test evaluation occurs once.

## 3. Execution
Run `A3_Dry_Bean_Varieties/A3_notebook.ipynb` sequentially top-to-bottom. Raw Excel/CSV files downloaded during execution are automatically excluded by `.gitignore`.
