# Dataset & Execution Guide: Task C1 (English-to-Urdu Neural Machine Translation)

## 1. Dataset Overview
- **Dataset Source:** Hugging Face: [`Helsinki-NLP/opus-100`](https://huggingface.co/datasets/Helsinki-NLP/opus-100) (config `en-ur`)
- **Pretrained Comparison Model:** [`Helsinki-NLP/opus-mt-en-ur`](https://huggingface.co/Helsinki-NLP/opus-mt-en-ur) (MarianMT)
- **Official Citation:** B. Zhang, P. Williams, I. Titov, and R. Sennrich, "Improving massively multilingual neural machine translation and zero-shot translation," in *ACL*, 2020.
- **Dataset Scope:** ~754k raw training pairs; official 2,000 validation and 2,000 test pairs. Model 1 trains on a rigorously cleaned 60k–80k training subset.

## 2. Filtering & Tokenization Protocol
- Filters applied: empty pairs removed, exact duplicate pairs dropped, length ratio $> 3$ removed, sentences $> 30$ tokens removed, targets without Unicode Urdu script (`\u0600-\u06FF`) removed.
- Subword tokenization via SentencePiece / BPE (~8k vocabulary merges) trained strictly on the cleaned training split.

## 3. Colab GPU Execution Guide
1. Upload `C1_English_Urdu_Translation/C1_notebook.ipynb` to Google Colab.
2. Enable GPU acceleration: **Runtime** $\to$ **Change runtime type** $\to$ **T4 GPU**.
3. Run all cells sequentially; outputs and `c1_artifacts.zip` will be generated and downloaded automatically.
