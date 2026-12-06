"""Bootstrap 95% confidence intervals, McNemar's exact test and error counts.
Usage: python compute_uncertainty.py error_analysis_all_reviews.csv
"""
import sys
from math import comb
import numpy as np
import pandas as pd

d = pd.read_csv(sys.argv[1])
y = d.true_label.values
a = d.predicted_label_truncation.values
b = d.predicted_label_chunk.values

def metrics(y, p):
    f1 = [2 * ((p == c) & (y == c)).sum() / ((p == c).sum() + (y == c).sum()) for c in (0, 1)]
    return (y == p).mean(), np.mean(f1)

rng = np.random.default_rng(42)
rows = []
for _ in range(10000):
    i = rng.integers(0, len(y), len(y))
    t, c = metrics(y[i], a[i]), metrics(y[i], b[i])
    rows.append([t[0], t[1], c[0], c[1], c[0] - t[0], c[1] - t[1]])

names = ["Truncation accuracy", "Truncation Macro-F1", "Chunk accuracy",
         "Chunk Macro-F1", "Accuracy difference", "Macro-F1 difference"]
low, high = np.percentile(rows, [2.5, 97.5], axis=0) * 100
for n, l, h in zip(names, low, high):
    print(f"{n}: 95% CI [{l:.2f}, {h:.2f}]")

only_chunk = int(((a != y) & (b == y)).sum())
only_trunc = int(((a == y) & (b != y)).sum())
n = only_chunk + only_trunc
p = min(1, 2 * sum(comb(n, k) for k in range(min(only_chunk, only_trunc) + 1)) / 2 ** n)
print(f"Only chunk correct: {only_chunk}, only truncation correct: {only_trunc}, McNemar p = {p:.3f}")
print(f"Truncation errors: {(a != y).sum()}, chunk errors: {(b != y).sum()}")
