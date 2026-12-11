# Final Project 09 · Five-Year Survival After Breast Cancer Surgery (Imbalanced Data)

**Student:** YOUR NAME · **Course:** CAP 4620 Artificial Intelligence, FAMU · **Ran on:** National Research Platform (NRP) JupyterHub

## Problem
(2-3 sentences: what is predicted, for whom, and why it matters)

## Dataset
Haberman's Survival, UCI Machine Learning Repository - S. J. Haberman, University of Chicago Billings Hospital study. CSV mirror: Jason Brownlee's `Datasets` repository on GitHub.

## Method
Class-weighted SGD logistic model in a scikit-learn pipeline (median imputation, standardization), stratified 5-fold cross-validation,
`alpha` tuned with a validation curve, final evaluation on a held-out 25% test set.

## Results
(paste the table printed by the last code cell of the notebook)

## Key figures
![Learning curve](figures/fig06_learning_curve.png)
![Validation curve](figures/fig07_validation_curve.png)
![Confusion matrix](figures/fig08_confusion_matrix.png)
![ROC curve](figures/fig10_roc_curve.png)

## Technical insights
1.
2.
3.

## Limitations and next steps

## How to reproduce
Open `Project_09_cancer_surgery_survival.ipynb` on NRP JupyterHub and run all cells (Kernel → Restart & Run All).
