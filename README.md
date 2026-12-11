# Final Project 09 · Five-Year Survival After Breast Cancer Surgery (Imbalanced Data)

**Student:** Kameron Benjamin · **Course:** CAP 4620 Artificial Intelligence, FAMU · **Ran on:** National Research Platform (NRP) JupyterHub

**Dataset:** Haberman's Survival · **Model:** Class-weighted SGD logistic model (`SGDClassifier`, log loss) · **Hyperparameter tuned:** `alpha` · **Main metric:** Balanced accuracy

## Problem

Given a patient's age, year of operation and number of positive axillary lymph nodes, predict whether a woman who had
breast cancer surgery will die within five years. A tool like this would help clinicians decide who needs closer
follow-up. Only 26% of patients are in the "died" class, and that is the class that matters most, so the project is
also about why accuracy is the wrong yardstick for imbalanced data.

## Dataset

Haberman's Survival, UCI Machine Learning Repository - S. J. Haberman, University of Chicago Billings Hospital study. CSV mirror: Jason Brownlee's `Datasets` repository on GitHub.

306 patients, 3 numeric features (`age`, `operation_year`, `positive_nodes`), no missing values.
225 survived 5+ years (74%), 81 died within 5 years (26%).

## Method

Class-weighted SGD logistic model in a scikit-learn pipeline (median imputation, standardization), stratified 5-fold cross-validation,
`alpha` tuned with a validation curve, final evaluation on a held-out 25% test set (229 train / 77 test).

## Results

| Metric                    | Value                             |
| ------------------------- | --------------------------------- |
| project                   | 09                                |
| model                     | Class-weighted SGD logistic model |
| alpha                     | 0.010                             |
| cv_balanced_accuracy_mean | 0.689                             |
| cv_balanced_accuracy_std  | 0.043                             |
| test_accuracy             | 0.701                             |
| test_balanced_accuracy    | 0.555                             |
| test_macro_f1             | 0.556                             |
| test_roc_auc              | 0.621                             |

**Baselines (5-fold CV balanced accuracy, default alpha):** majority-class dummy 0.500 · Gaussian naive Bayes 0.590 · logistic regression 0.580 · class-weighted SGD 0.589.

**Challenge: does class weighting help? (5-fold CV, alpha = 0.01)**

|                           | Balanced acc. | Minority recall | ROC AUC |
| ------------------------- | ------------- | --------------- | ------- |
| `class_weight='balanced'` | 0.689         | 0.538           | 0.722   |
| `class_weight=None`       | 0.580         | 0.195           | 0.694   |

## Key figures

![Cross-validation folds](figures/fig04_cv_folds.png)
![Model vs. baselines](figures/fig05_model_comparison.png)
![Learning curve](figures/fig06_learning_curve.png)
![Validation curve](figures/fig07_validation_curve.png)
![Confusion matrix](figures/fig08_confusion_matrix.png)
![ROC curve](figures/fig10_roc_curve.png)
![Threshold sweep](figures/fig11_threshold_sweep.png)

## Technical insights

1. **Accuracy is misleading on imbalanced data (fig01, fig05).** Always predicting "survived" gives 74% accuracy but only
   50.0% balanced accuracy. My final model's test accuracy (70.1%) is lower than the dummy's even though it actually
   identifies some at-risk patients, which is why balanced accuracy is the main metric.
2. **Regularization strength mattered more than the choice of model (fig05, fig07).** At the default `alpha = 1e-4` the SGD
   model only ties naive Bayes (0.589 vs 0.590). Tuning `alpha` to 0.01 raises CV balanced accuracy to 0.689 ± 0.043.
   Too much regularization (`alpha = 10`) collapses it to 0.505, which is no better than guessing.
3. **Class weighting and the decision threshold control minority recall, not ranking quality (fig10, fig11).**
   Weighting raises CV minority recall from 0.195 to 0.538 while AUC barely moves (0.694 → 0.722). On the test set,
   lowering the threshold from 0.5 to 0.40 doubles recall of the "died" class (0.25 → 0.50).

## Limitations and next steps

- **Weak, dated features.** There are only three features, from surgeries in 1958-1970, with no tumor size, grade or modern
  treatment. Even good models plateau near 0.6-0.7 balanced accuracy and AUC, and the results do not transfer to today's patients.
- **Small sample.** With 306 patients and only 20 deaths in the test set, every estimate is noisy. CV balanced accuracy
  (0.689 ± 0.043) and test balanced accuracy (0.555) differ by about 3 standard deviations.
- **Next step on NRP:** run repeated nested cross-validation (10 × 5-fold) that tunes both `alpha` and the decision
  threshold inside each outer fold. This would give an honest estimate with a tighter interval, and it could be compared
  against gradient boosting with a log-transformed `positive_nodes`.

## Presentation

- **Recording (in this repo, 720p):** [presentation/Project09_presentation_small.mp4](presentation/Project09_presentation_small.mp4)
- **Full-quality recording and slides:** download `Project09_presentation.mp4` and `Project09_presentation.pptx` from the
  [v1.0 release](https://github.com/kameron-ctrl/Project09-Cancer-Surgery-Survival/releases/tag/v1.0).
  They're attached to a release because each one is over GitHub's 100 MB file limit.

## How to reproduce

Open `Project_09_cancer_surgery_survival.ipynb` on NRP JupyterHub and run all cells (Kernel → Restart & Run All).
