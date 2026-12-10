# FraudShield AI: Technical Audit

## Scope reviewed

This review covers the repository README and `Mlfrauddetection.ipynb` on the default branch. It is a static review; the notebook has not been rerun because the dataset is stored in the author's Google Drive and is not included in the repository.

## What is already in place

- Uses the Kaggle Credit Card Fraud Detection dataset (284,807 transactions; 492 fraud cases).
- Checks class imbalance, missing values, and duplicate rows.
- Uses a stratified 80/20 train-test split with a fixed random seed.
- Fits `StandardScaler` on the training split only and transforms the test split with the fitted scaler.
- Compares a Random Forest baseline with a Random Forest trained after SMOTE is applied to the training data.
- Reports precision, recall, F1-score, ROC-AUC, confusion matrices, and feature importance.

## Issues to resolve before presenting final results

1. **Historical metrics are not final.** The README correctly notes that the published metric table came from an earlier preprocessing pipeline. Do not use those values as the results of the corrected notebook.
2. **Notebook execution order needs cleanup.** A confusion-matrix plotting cell references `pred_smote` before the cell that creates it. Reorder the cells so the notebook runs top-to-bottom from a clean runtime.
3. **ROC plot is mislabeled/incomplete.** The current ROC plotting cell uses the SMOTE probabilities only, but labels the curve "Random Forest". Plot both baseline and SMOTE curves with explicit labels and AUC values.
4. **Metric reporting should be consolidated.** Generate one comparison table from the same held-out test set for both models. Include average precision (PR-AUC) because the positive class is extremely rare.
5. **Threshold choice is unexplored.** The default 0.5 threshold may not be appropriate. Select a threshold using validation data, then evaluate once on the untouched test set.
6. **Validation is limited.** A single random split is useful for a first experiment, but results should be described as split-specific, not as proof of future transaction performance.

## Recommended experiment protocol

1. Load and validate the dataset.
2. Split into train, validation, and test sets using stratification.
3. Fit preprocessing only on training data; apply the fitted transformation to validation and test data.
4. Train the baseline Random Forest.
5. Apply SMOTE to training data only, then train the second Random Forest.
6. Compare both models on the same untouched validation set; choose any decision threshold using validation data only.
7. Freeze the pipeline and evaluate once on the untouched test set.
8. Report confusion matrix, precision, recall, F1, ROC-AUC, average precision, and the selected threshold.
9. Save the random seed, library versions, and final outputs so results can be reproduced.

## Reproducibility checklist

- [ ] Dataset source and expected filename are documented.
- [ ] Notebook executes from the first cell to the last in a fresh runtime.
- [ ] No test data is used to fit preprocessing or SMOTE.
- [ ] Baseline and SMOTE models use identical train/test partitions.
- [ ] Both ROC curves are plotted and correctly labeled.
- [ ] Precision-recall curve and average precision are reported.
- [ ] Final metrics are regenerated from the corrected pipeline.
- [ ] README tables and screenshots match the latest notebook outputs.

## Current conclusion

The project demonstrates a relevant imbalanced-classification workflow. Its strongest improvement opportunity is not adding more algorithms; it is making the experiment reproducible, leakage-safe, correctly evaluated, and easy to explain. Until the corrected notebook is rerun, historical metrics must remain clearly marked as unverified.
