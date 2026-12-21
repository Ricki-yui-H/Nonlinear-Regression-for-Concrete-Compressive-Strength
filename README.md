# Nonlinear Regression for Concrete Compressive Strength

***Latest Edited on Dec 22,2026***

-------------
## Project Overview

This project investigates nonlinear regression methods for predicting concrete compressive strength using the **UCI Concrete Compressive Strength dataset**, which contains 1,030 observations and eight input features describing concrete composition and curing age.

Five nonlinear regression models are compared: **Polynomial Ridge Regression, K-Nearest Neighbors (KNN), Generalized Additive Models (GAM), Random Forest, and Gradient Boosting**. Model performance is evaluated across 20 independent 80/20 train-test splits, with 5-fold cross-validation for hyperparameter tuning.

The analysis also incorporates **permutation feature importance, GAM partial dependence plots, and Principal Component Analysis (PCA)** to explore predictor relationships, model interpretability, and underlying data structure.

## Key Findings

- **Best Predictive Model:** Gradient Boosting achieves the lowest average RMSE (4.257 MPa) and highest R² (0.934), outperforming the other four models.
- **Accuracy vs. Interpretability:** GAM achieves R² = 0.895 with greater stability across data splits, offering an interpretable alternative to Gradient Boosting.
- **Feature Importance:** Curing age and cement content are the most influential predictors of compressive strength, followed by water content.
- **Dimensionality Reduction:** PCA indicates that the eight input features cannot be effectively represented by a small number of principal components without substantial information loss.

## Project Files

### `dataset_and_codes/`

Contains the original dataset, dataset documentation, and Python implementation.

- `Concrete_Data.xls` — UCI Concrete Compressive Strength dataset.
- `Concrete_Readme.txt` — Dataset description and variable information.
- `concrete_ml_pipeline.py` — Python script implementing data preprocessing, nonlinear regression models, cross-validation, model evaluation, feature importance, and PCA.

### `tables_and_figures/`

Contains visualizations generated from the analysis.

| File | Description |
|---|---|
| `fig1_correlation_heatmap.png` | Pearson correlation matrix of the dataset |
| `fig2_scatter_cement_age.png` | Relationships between cement content, curing age, and compressive strength |
| `fig3_rmse_boxplots.png` | Comparison of test RMSE distributions across five models |
| `fig4_rf_permutation_importance.png` | Random Forest permutation feature importance |
| `fig5_gam_pdp.png` | GAM partial dependence plots |
| `fig6_pca_scree.png` | PCA explained variance and scree plot |
| `fig7_pca_biplot.png` | PCA biplot illustrating relationships among input features |

## Dataset Reference

Yeh, I.-C. (1998). *Modeling of strength of high-performance concrete using artificial neural networks.* Cement and Concrete Research, 28(12), 1797–1808.

Dataset: [UCI Machine Learning Repository — Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)
