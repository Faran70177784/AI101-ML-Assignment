# Dataset & Execution Guide: Task C2 (Abstractive Summarisation of BBC News Articles)

## 1. Dataset Overview
- **Dataset Source:** Hugging Face: [`EdinburghNLP/xsum`](https://huggingface.co/datasets/EdinburghNLP/xsum) (Extreme Summarisation)
- **Pretrained Comparison Model:** `t5-small` fine-tuned for 2–3 epochs (`no_repeat_ngram_size=3`)
- **Official Citation:** S. Narayan, S. B. Cohen, and M. Lapata, "Don't give me the details, just the summary! Topic-aware convolutional neural networks for extreme summarization," in *EMNLP*, 2018.
- **Dataset Scope:** 226,711 BBC news articles paired with single-sentence abstractive journalist summaries. Official sub-sampled partitions: **20,000 train / 1,000 validation / 1,000 test** articles (`seed=42`).

## 2. Colab GPU Execution Guide
1. Upload `C2_News_Summarisation/C2_notebook.ipynb` to Google Colab.
2. Enable GPU acceleration: **Runtime** $\to$ **Change runtime type** $\to$ **T4 GPU**.
3. Run all cells sequentially (~12–18 minutes on T4 GPU). The final cell downloads `c2_artifacts.zip` containing all ROUGE tables, loss curves, and summary comparisons.
