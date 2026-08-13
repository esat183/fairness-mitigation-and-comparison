# Fairness Mitigation and Before/After Comparison

**TrustAI Internship — Task 2**
Intern: Esat Dilik · Product Area: TrustAI-X

## Overview
This notebook reuses the previously used synthetic promotion dataset and
baseline model (`years_experience`, `performance_score`, `education_level`,
`gender`, `promoted`) and applies **two fairness mitigation methods** to the
original, gender-biased model:

1. **Remove the protected attribute** — retrain the model without `gender`
   as an input feature.
2. **Classification threshold adjustment** — keep the original model's
   predicted probabilities, but apply a different decision threshold per
   gender group (post-processing) so each group's selection rate moves
   toward the overall base promotion rate.

## Metrics compared (before vs. after, per model)
- Demographic Parity (difference and ratio, 80% rule)
- False Positive Rate (FPR) by group
- False Negative Rate (FNR) by group
- Overall Accuracy
- Overall F1-score

## Files
- `fairness_mitigation_comparison.ipynb` — main notebook: dataset, baseline
  model, both mitigations, comparison table, and charts.

## How to run
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
jupyter notebook fairness_mitigation_comparison.ipynb
```
Run all cells top to bottom (the dataset is generated with a fixed random
seed, so results are reproducible).

## Summary of results
| Model | DP Ratio | Passes 80% Rule | Overall Accuracy | Overall F1 |
|---|---|---|---|---|
| Original (with gender) | 0.153 | ❌ | 0.780 | 0.716 |
| Mitigation 1: No gender | 0.869 | ✅ | 0.667 | 0.554 |
| Mitigation 2: Threshold adjustment | 0.981 | ✅ | 0.673 | 0.595 |

**Conclusion:** the original model is highly biased toward promoting men
because it directly uses `gender` and the training data embeds historical
bias. Both mitigations substantially close the demographic parity gap.
Removing the protected attribute is the simpler fix here since the other
features are independent of gender in this synthetic dataset; threshold
adjustment achieves the tightest demographic parity by construction but
reshapes which group carries more false positives vs. false negatives.
Both come with a similar accuracy/F1 cost relative to the biased baseline —
the classic fairness–accuracy trade-off. Full discussion is in the
notebook's final markdown cell.