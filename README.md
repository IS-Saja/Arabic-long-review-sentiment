# Truncation vs Chunk-Based Processing for Arabic Long-Review Sentiment Classification

Binary sentiment classification of long Arabic book reviews (LABR) with AraBERT v2 (`aubmindlab/bert-base-arabertv02`). Two ways of handling reviews longer than 128 tokens are compared:

- **Truncation:** only the first 128 tokens are used.
- **Chunk-based:** the review is split into chunks of up to 126 tokens, and the chunk probabilities are averaged.

## Files
| Path | Purpose |
|---|---|
| `notebooks/LABR_Data_Collection_and_Preprocessing.ipynb` | Downloads LABR, cleans it and creates the train/validation/test files |
| `notebooks/1_AraBERT_Truncation_P09.ipynb` | Truncation baseline |
| `notebooks/2_AraBERT_Chunk_Based_P09.ipynb` | Chunk-based approach |
| `notebooks/3_Results_Analysis_P09.ipynb` | Comparison tables and figures |
| `src/compute_uncertainty.py` | Bootstrap confidence intervals and McNemar's test |
| `data/test_split_ids.csv` | IDs of the 500 test reviews |
| `figures/` | Performance, confusion matrix and training loss figures |

The LABR review texts are not included. Get them with the first notebook (dataset: https://github.com/mohamedadaly/LABR, Aly & Atiya, 2013).

## Data
Ratings 1-2 = negative, 4-5 = positive, 3 removed. After removing duplicates and conflicting labels, 48,429 reviews remained; 7,804 were longer than 128 tokens. A stratified sample of 5,000 (seed 42) was split 80/10/10 into 4,000 train, 500 validation and 500 test reviews. Both approaches use the same splits.

## How to run
Use Google Colab with a T4 GPU. Run the notebooks in order (`LABR_...` first, then 1, 2 and 3), uploading the files each notebook asks for.

```bash
pip install -q transformers accelerate scikit-learn pandas numpy matplotlib
```

## Results (test set, 500 reviews)
| Metric | Truncation | Chunk-based |
|---|---|---|
| Accuracy | 91.80% | 94.00% |
| Macro-F1 | 83.83% | 86.38% |

The Macro-F1 gain (+2.55 points) is not statistically conclusive (95% CI -2.28 to +7.33; McNemar p = 0.080).

## Limitations
One seed per approach, small differences in training settings between the two runs (warm-up, FP16), class imbalance, and a single dataset and model.
