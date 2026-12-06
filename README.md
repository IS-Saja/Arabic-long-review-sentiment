# Comparing Truncation and Chunk-Based Processing for Arabic Long-Review Sentiment Classification

Author: Saja Abdullah Alshahrani

An experiment comparing two ways of handling long Arabic book reviews with AraBERT: keeping only the first 128 tokens, or splitting the review into chunks and averaging their predictions.

## 1. Research question
Does chunk-based processing improve sentiment classification of long Arabic reviews compared with standard truncation?

## 2. Repository structure
```
notebooks/   1_ truncation, 2_ chunk-based, 3_ results analysis
src/         compute_uncertainty.py
data/        test_split_ids.csv (review IDs and labels only)
results/     comparison tables, predictions, error categories, figures/
report/      project report (PDF and Word)
slides/      presentation (PDF)
```

## 3. Data
- Dataset: LABR (Large-Scale Arabic Book Reviews), https://github.com/mohamedadaly/LABR (63,257 reviews). Follow the dataset terms and cite Aly & Atiya (2013).
- Labels: ratings 1-2 = Negative (0), ratings 4-5 = Positive (1), rating 3 excluded.
- Duplicate texts removed; identical texts with conflicting labels excluded (48,429 reviews remain).
- Reviews longer than 128 tokens selected (7,804); stratified sample of 5,000 with a fixed seed.

| Split | Total | Negative | Positive |
|---|---|---|---|
| Train | 4,000 | 613 | 3,387 |
| Validation | 500 | 76 | 424 |
| Test | 500 | 77 | 423 |

The LABR review texts are not redistributed here. The notebooks start from `train.csv`, `validation.csv` and `test.csv`, which must be prepared from LABR as described above (the preparation code is not included). Columns: `rating, review_id, user_id, book_id, review, label, word_count, char_count, token_count`.

## 4. Environment
- Google Colab with an NVIDIA Tesla T4 GPU, Python 3.
- Packages: `torch`, `transformers`, `accelerate`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`. PyTorch 2.14.1+cu130 was recorded in the chunk-based run; other versions were not pinned.
- Model: `aubmindlab/bert-base-arabertv02` (downloaded automatically from Hugging Face).

```bash
pip install -r requirements.txt
```

## 5. How to run
In Colab, select Runtime > Change runtime type > T4 GPU. For each notebook, upload the required files to `/content`, then choose Runtime > Run all.

**Step 1: Truncation.** Open `1_AraBERT_Truncation_P09.ipynb` and upload `train.csv`, `validation.csv`, `test.csv`. It downloads `Truncation_Experiment.zip`. Unzip it.

**Step 2: Chunk-based.** Open `2_AraBERT_Chunk_Based_P09.ipynb` and upload the same three CSV files. It downloads the best model, `chunk_based_test_predictions.csv`, `chunk_based_test_metrics.csv` and `chunk_based_training_history.csv`.

**Step 3: Analysis.** Open `3.Results_Analysis_P09.ipynb` and upload:
- `truncation_test_predictions.csv`, `truncation_test_metrics.csv`, `truncation_training_history.csv` (from Step 1)
- `chunk_based_test_predictions.csv`, `chunk_based_test_metrics.csv`, `chunk_based_training_history.csv` (from Step 2)

It downloads `P09_Final_Results.zip`.

**Step 4: Uncertainty.** From the repository root, run:
```bash
python src/compute_uncertainty.py results/error_analysis_all_reviews.csv
```

## 6. Settings
| Setting | Truncation | Chunk-based |
|---|---|---|
| Max length | 128 | 128 (126 content tokens + [CLS], [SEP]) |
| Epochs | 3 | 3 |
| Batch size (train / eval) | 8 / 16 | 8 / 16 |
| Learning rate / weight decay | 2e-5 / 0.01 | 2e-5 / 0.01 |
| Seed | 42 | 42 |
| Training code | Hugging Face Trainer | Custom PyTorch loop |
| Warm-up | None | 10% of steps |
| Precision | Mixed (FP16) | Standard |
| Aggregation | Not applicable | Mean of chunk probabilities |
| Model selection | Best validation Macro-F1 | Best validation Macro-F1 |

## 7. Expected results (test set, 500 reviews)
| Metric | Truncation | Chunk-based |
|---|---|---|
| Accuracy | 91.80% | 94.00% |
| Macro Precision | 84.81% | 95.76% |
| Macro Recall | 82.94% | 81.05% |
| Macro-F1 | 83.83% | 86.38% |

Macro-F1 difference: +2.55 points, 95% bootstrap CI [-2.28, +7.33]; McNemar exact p = 0.080.
![Performance comparison](figures/performance.png)

![Confusion matrices](figures/confusion.png)

Small differences may occur when re-running because of GPU randomness and library versions.

## 8. Limitations
One seed per approach, different warm-up and precision settings between the two runs, class imbalance, and a single dataset and model. See the report for details.

The training loss figure uses truncation values read approximately from the saved plot.

## 9. AI use declaration
Claude (Anthropic) was used to organize and improve the report, check reported values against result files, compute confidence intervals, McNemar's test and error counts, propose error categories, and prepare `compute_uncertainty.py`, this README and the presentation. The author is responsible for the submitted work.

## References
- Aly, M., & Atiya, A. (2013). LABR: A large scale Arabic book reviews dataset. https://aclanthology.org/P13-2088/
- Antoun, W., Baly, F., & Hajj, H. (2020). AraBERT: Transformer-based model for Arabic language understanding. https://aclanthology.org/2020.osact-1.2/
