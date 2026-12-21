"""
================================================================================
ST5227 Applied Statistical Learning
Project: Concrete Compressive Strength  (UCI ML Repository, id=165)
Author: He Rui
================================================================================
Pipeline stages
  1. Data loading & column renaming
  2. Exploratory Data Analysis  (summary stats, zero %, heatmap, scatter plots)
  3. Model training & hyperparameter tuning  (5-fold CV inner loop)
     • Polynomial Regression d=2  (Ridge)
     • KNN Regression
     • GAM  (pygam LinearGAM, spline smoothing)
     • Random Forest
     • Gradient Boosting
  4. Robust evaluation  (N_SPLITS independent 80/20 splits, outer loop)
     Metrics: RMSE · R² · MAE  →  reported as Mean ± SD in a ranked table
  5. Statistical test  (paired t-test GB vs GAM)
  6. Feature importance  (RF permutation importance with error bars)
  7. GAM Partial Dependence Plots  (Cement, Water, Age) + 95% CI
  8. Unsupervised learning  (PCA: scree plot + biplot coloured by Strength)

  
Directory changes needed:
  Search "# change to preferred directory" and find two spots:
    1. Path to store the output
    2. Path of the downloaded dataset
    
================================================================================
"""

# ── Standard library / third-party imports ────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.stats import ttest_rel

from sklearn.preprocessing   import PolynomialFeatures, StandardScaler
from sklearn.linear_model    import Ridge
from sklearn.neighbors       import KNeighborsRegressor
from sklearn.ensemble        import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline        import Pipeline
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.inspection      import permutation_importance
from sklearn.metrics         import mean_squared_error, r2_score, mean_absolute_error
from sklearn.decomposition   import PCA

from pygam import LinearGAM, s

# ── Global aesthetics ─────────────────────────────────────────────────────────
PALETTE = "#1f77b4 #ff7f0e #2ca02c #d62728 #9467bd".split()
DPI     = 160
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
})

# ── Output path ───────────────────────────────────────────────────────────────
import pathlib
OUT = pathlib.Path("C:/Users/admin/Documents/bullshit/ST5227/Project-Apr 18 2359/tables_and_figures")   # change to preferred directory
OUT.mkdir(parents=True, exist_ok=True)

def savefig(name, fig):
    """Save figure to OUT directory and close."""
    p = OUT / name
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {p.name}")


# ════════════════════════════════════════════════════════════════════════════════
# 1.  DATA LOADING & PREPROCESSING
# ════════════════════════════════════════════════════════════════════════════════

def load_data(path: str) -> pd.DataFrame:
    """
    Load the UCI Concrete Compressive Strength dataset and rename columns
    to clean short identifiers as required by the project spec.

    """
    df = pd.read_excel(path)

    RENAME = {
        # Original UCI name                               → short name
        "Cement (component 1)(kg in a m^3 mixture)":     "Cement",
        "Blast Furnace Slag (component 2)(kg in a m^3 mixture)": "Slag",
        "Fly Ash (component 3)(kg in a m^3 mixture)":    "FlyAsh",
        "Water  (component 4)(kg in a m^3 mixture)":     "Water",
        "Superplasticizer (component 5)(kg in a m^3 mixture)": "Superplasticizer",
        "Coarse Aggregate  (component 6)(kg in a m^3 mixture)": "CoarseAgg",
        "Fine Aggregate (component 7)(kg in a m^3 mixture)": "FineAgg",
        "Age (day)":                                     "Age",
        "Concrete compressive strength(MPa, megapascals)": "Strength",
    }
    df = df.rename(columns=RENAME)

    # Ensure canonical column order (works whether renaming happened or not)
    COLS = ["Cement","Slag","FlyAsh","Water","Superplasticizer",
            "CoarseAgg","FineAgg","Age","Strength"]
    df   = df[[c for c in COLS if c in df.columns]]
    return df


# ════════════════════════════════════════════════════════════════════════════════
# 2.  EXPLORATORY DATA ANALYSIS
# ════════════════════════════════════════════════════════════════════════════════

def eda_summary(df: pd.DataFrame):
    """Print summary statistics and zero-value percentages."""
    print("\n" + "="*68)
    print("EDA — SUMMARY STATISTICS")
    print("="*68)
    sm = df.agg(["mean","median","std","min","max"]).T
    sm.columns = ["Mean","Median","SD","Min","Max"]
    sm["IQR"]  = df.quantile(0.75) - df.quantile(0.25)
    print(sm.round(3).to_string())

    print("\n── Zero-value percentages (optional ingredients) ──────────────")
    for col in ["FlyAsh", "Slag", "Superplasticizer"]:
        pct = (df[col] == 0).mean() * 100
        print(f"  {col:<20}: {pct:.1f}%")


def plot_heatmap(df: pd.DataFrame):
    """Figure 1 – Pearson correlation heatmap for all 9 variables."""
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        df.corr(method="pearson"),
        annot=True, fmt=".2f", cmap="RdYlGn",
        center=0, vmin=-1, vmax=1, linewidths=0.5,
        annot_kws={"size": 8}, ax=ax, square=True,
        cbar_kws={"shrink": 0.85}
    )
    ax.set_title("Pearson Correlation Matrix — Concrete Dataset", pad=12)
    plt.tight_layout()
    savefig("fig1_correlation_heatmap.png", fig)


def plot_scatter_cement_age(df: pd.DataFrame):
    """Figure 2 – Scatter plots of Cement and Age vs Compressive Strength."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (col, clr) in zip(axes, [("Cement", PALETTE[0]), ("Age", PALETTE[1])]):
        ax.scatter(df[col], df["Strength"],
                   alpha=0.32, s=13, color=clr, edgecolors="none")
        # Overlay quadratic polynomial trendline
        xv  = np.linspace(df[col].min(), df[col].max(), 300)
        z   = np.polyfit(df[col], df["Strength"], 2)
        ax.plot(xv, np.polyval(z, xv), "k-", lw=2, label="Quadratic fit")
        ax.set_xlabel(col + (" (kg/m³)" if col == "Cement" else " (days)"))
        ax.set_ylabel("Compressive Strength (MPa)")
        ax.set_title(f"{col} vs Compressive Strength")
        ax.legend(fontsize=9)
    fig.suptitle("Key Nonlinear Relationships (Yeh, 1998)", fontsize=13, y=1.01)
    plt.tight_layout()
    savefig("fig2_scatter_cement_age.png", fig)


# ════════════════════════════════════════════════════════════════════════════════
# 3.  MODEL DEFINITIONS WITH HYPERPARAMETER TUNING (inner 5-fold CV)
# ════════════════════════════════════════════════════════════════════════════════

CV_FOLDS = 5   # inner cross-validation folds


def tune_poly_ridge(X_tr, y_tr):
    """
    Polynomial Regression (d=2) with Ridge regularisation.
    Pipeline: PolynomialFeatures(d=2) → StandardScaler → Ridge
    Tuned hyperparameter: α ∈ {0.1, 1, 10, 100, 500}
    """
    pipe = Pipeline([
        ("poly",   PolynomialFeatures(degree=2, include_bias=False)),
        ("scaler", StandardScaler()),
        ("ridge",  Ridge()),
    ])
    gs = GridSearchCV(
        pipe,
        {"ridge__alpha": [0.1, 1, 10, 100, 500]},
        cv=CV_FOLDS, scoring="neg_mean_squared_error", n_jobs=-1
    )
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_


def tune_knn(X_tr, y_tr):
    """
    KNN Regression with StandardScaler preprocessing.
    Tuned hyperparameter: k ∈ {3, 5, 7, …, 25}   (odd values, step 2)
    """
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("knn",    KNeighborsRegressor()),
    ])
    gs = GridSearchCV(
        pipe,
        {"knn__n_neighbors": list(range(3, 26, 2))},
        cv=CV_FOLDS, scoring="neg_mean_squared_error", n_jobs=-1
    )
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_


def tune_gam(X_tr, y_tr):
    """
    LinearGAM (pygam) with one spline term s(j) per feature.
    Uses pygam's built-in GCV grid search over λ ∈ logspace(-3, 3, 6)
    to tune the global smoothing penalty (the inner CV loop).
    Returns (fitted_gam, fitted_scaler).
    """
    scaler = StandardScaler().fit(X_tr)
    gam = LinearGAM(
        s(0) + s(1) + s(2) + s(3) + s(4) + s(5) + s(6) + s(7)
    ).gridsearch(
        scaler.transform(X_tr), y_tr,
        lam=np.logspace(-3, 3, 6)   # 6-point log-spaced grid
    )
    return gam, scaler


def tune_random_forest(X_tr, y_tr):
    """
    Random Forest with 5-fold CV grid search.
    Tuned: n_estimators ∈ {100, 200},  max_features ∈ {'sqrt', 0.5}
    (√p ≈ Breiman default; 0.5·p gives larger candidate sets)
    """
    gs = GridSearchCV(
        RandomForestRegressor(random_state=0, n_jobs=-1),
        {"n_estimators": [100, 200], "max_features": ["sqrt", 0.5]},
        cv=CV_FOLDS, scoring="neg_mean_squared_error", n_jobs=-1
    )
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_


def tune_gradient_boosting(X_tr, y_tr):
    """
    Gradient Boosting (sklearn) with 5-fold CV grid search.
    Tuned: n_estimators ∈ {100, 200},
           learning_rate ∈ {0.05, 0.1, 0.2},
           max_depth     ∈ {3, 4}
    """
    gs = GridSearchCV(
        GradientBoostingRegressor(random_state=0),
        {
            "n_estimators":  [100, 200],
            "learning_rate": [0.05, 0.1, 0.2],
            "max_depth":     [3, 4],
        },
        cv=CV_FOLDS, scoring="neg_mean_squared_error", n_jobs=-1
    )
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_


# ════════════════════════════════════════════════════════════════════════════════
# 4.  OUTER EVALUATION LOOP  (N_SPLITS independent 80/20 splits)
# ════════════════════════════════════════════════════════════════════════════════

N_SPLITS = 20   # Number of independent random 80/20 train-test splits
                # (set to 5–10 for faster iteration; 20 for the final report)


def run_evaluation(X, y):
    """
    Outer loop: N_SPLITS independent random 80/20 splits.
    For each split, tune all five models via inner 5-fold CV on the
    training set, then evaluate on the held-out test set.

    Returns
    -------
    results  : dict  model → {"RMSE":[], "R2":[], "MAE":[]}
    imp_all  : list  per-split permutation importance arrays (RF)
    gam_store: list  (fitted_gam, scaler) tuples for PDP generation
    """
    results   = {m: {"RMSE": [], "R2": [], "MAE": []}
                 for m in ["PolyRidge","KNN","GAM","RandomForest","GradientBoosting"]}
    imp_all   = []
    gam_store = []

    def record(name, y_true, y_pred):
        results[name]["RMSE"].append(float(np.sqrt(mean_squared_error(y_true, y_pred))))
        results[name]["R2"].append(float(r2_score(y_true, y_pred)))
        results[name]["MAE"].append(float(mean_absolute_error(y_true, y_pred)))

    for seed in range(N_SPLITS):
        # ── Create split ────────────────────────────────────────────────────
        rng = np.random.RandomState(seed * 7 + 13)
        idx = rng.permutation(len(y))
        sp  = int(0.80 * len(y))
        X_tr, X_te = X[idx[:sp]], X[idx[sp:]]
        y_tr, y_te = y[idx[:sp]], y[idx[sp:]]

        # ── Polynomial Ridge ────────────────────────────────────────────────
        poly = tune_poly_ridge(X_tr, y_tr)
        record("PolyRidge", y_te, poly.predict(X_te))

        # ── KNN ─────────────────────────────────────────────────────────────
        knn = tune_knn(X_tr, y_tr)
        record("KNN", y_te, knn.predict(X_te))

        # ── GAM ─────────────────────────────────────────────────────────────
        gam, gam_sc = tune_gam(X_tr, y_tr)
        record("GAM", y_te, gam.predict(gam_sc.transform(X_te)))
        if seed < 5:                   # store first 5 for PDP figures
            gam_store.append((gam, gam_sc))

        # ── Random Forest ───────────────────────────────────────────────────
        rf = tune_random_forest(X_tr, y_tr)
        record("RandomForest", y_te, rf.predict(X_te))
        # Permutation importance evaluated on test set
        pi = permutation_importance(rf, X_te, y_te,
                                    n_repeats=5, random_state=seed, n_jobs=-1)
        imp_all.append(pi.importances_mean)

        # ── Gradient Boosting ────────────────────────────────────────────────
        gb = tune_gradient_boosting(X_tr, y_tr)
        record("GradientBoosting", y_te, gb.predict(X_te))

        print(f"  Split {seed+1}/{N_SPLITS} complete.", flush=True)

    return results, imp_all, gam_store


def print_summary_table(results: dict):
    """Print and return a DataFrame with Mean ± SD for all metrics, sorted by RMSE."""
    rows = []
    for model, met in results.items():
        rows.append({
            "Model":       model,
            "RMSE (Mean)": np.mean(met["RMSE"]), "RMSE (Std)": np.std(met["RMSE"]),
            "R²   (Mean)": np.mean(met["R2"]),   "R²   (Std)": np.std(met["R2"]),
            "MAE  (Mean)": np.mean(met["MAE"]),  "MAE  (Std)": np.std(met["MAE"]),
        })
    sdf = pd.DataFrame(rows).sort_values("RMSE (Mean)").reset_index(drop=True)

    print("\n" + "="*80)
    print(f"  PERFORMANCE SUMMARY  (Mean ± SD over {N_SPLITS} test splits)")
    print("="*80)
    print(f"  {'Model':<22} {'RMSE':>14}   {'R²':>14}   {'MAE':>14}")
    print("  " + "-"*70)
    for _, row in sdf.iterrows():
        print(f"  {row['Model']:<22}"
              f" {row['RMSE (Mean)']:>6.3f} ±{row['RMSE (Std)']:>5.3f}"
              f"   {row['R²   (Mean)']:>6.4f} ±{row['R²   (Std)']:>5.4f}"
              f"   {row['MAE  (Mean)']:>6.3f} ±{row['MAE  (Std)']:>5.3f}")
    print("="*80)
    return sdf


# ════════════════════════════════════════════════════════════════════════════════
# 5.  STATISTICAL TEST – paired t-test GB vs GAM
# ════════════════════════════════════════════════════════════════════════════════

def paired_ttest(results: dict, alpha: float = 0.05):
    """
    Paired t-test on 20 RMSE scores: Gradient Boosting vs GAM.
    Quantifies the 'price of interpretability':
      H0: mean(RMSE_GB) = mean(RMSE_GAM)
      H1: means differ  (two-tailed)
    """
    gb_rmse  = np.array(results["GradientBoosting"]["RMSE"])
    gam_rmse = np.array(results["GAM"]["RMSE"])
    t_stat, p_val = ttest_rel(gb_rmse, gam_rmse)
    diff_mean = (gam_rmse - gb_rmse).mean()

    print(f"\n── Paired t-test: Gradient Boosting vs GAM ─────────────────────")
    print(f"  GB  RMSE = {gb_rmse.mean():.3f} ± {gb_rmse.std():.3f} MPa")
    print(f"  GAM RMSE = {gam_rmse.mean():.3f} ± {gam_rmse.std():.3f} MPa")
    print(f"  Mean Δ (GAM − GB) = {diff_mean:+.3f} MPa")
    print(f"  t = {t_stat:.3f},  p = {p_val:.4f}")
    if p_val < alpha:
        print(f"  ➜ SIGNIFICANT (α={alpha}): GB significantly outperforms GAM.")
        print(f"     Interpretability comes at a measurable accuracy cost of ≈{diff_mean:.2f} MPa RMSE.")
    else:
        print(f"  ➜ NOT significant (α={alpha}): Prefer GAM for interpretability.")
    return t_stat, p_val


# ════════════════════════════════════════════════════════════════════════════════
# 6.  FIGURES — RMSE boxplots
# ════════════════════════════════════════════════════════════════════════════════

def plot_rmse_boxplots(results: dict, sdf: pd.DataFrame, t_stat, p_val):
    """Figure 3 – RMSE boxplots sorted by median RMSE."""
    model_order = sdf["Model"].tolist()
    rmse_data   = [results[m]["RMSE"] for m in model_order]

    fig, ax = plt.subplots(figsize=(10, 5))
    bp = ax.boxplot(rmse_data, patch_artist=True,
                    medianprops=dict(color="black", lw=2.2),
                    flierprops=dict(marker="o", markersize=4, alpha=0.5))
    for patch, col in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(col); patch.set_alpha(0.80)
    ax.set_xticklabels(model_order, rotation=12, ha="right")
    ax.set_ylabel("RMSE (MPa)")
    ax.yaxis.grid(True, linestyle="--", alpha=0.50)
    sig_label = f"t={t_stat:.2f}, p={p_val:.4f} ({'sig.' if p_val<0.05 else 'n.s.'})"
    ax.set_title(f"Test-set RMSE — {N_SPLITS} Random 80/20 Splits  "
                 f"|  GB vs GAM: {sig_label}")
    plt.tight_layout()
    savefig("fig3_rmse_boxplots.png", fig)


# ════════════════════════════════════════════════════════════════════════════════
# 7.  FIGURES — RF Permutation Importance
# ════════════════════════════════════════════════════════════════════════════════

def plot_permutation_importance(imp_all: list, feat_names: list):
    """Figure 4 – RF permutation importance: mean ± 1 SD across all splits."""
    imp_matrix = np.array(imp_all)           # shape (N_SPLITS, n_features)
    imp_mean   = imp_matrix.mean(axis=0)
    imp_std    = imp_matrix.std(axis=0)
    order      = np.argsort(imp_mean)        # ascending → leftmost = least important

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(
        np.array(feat_names)[order], imp_mean[order],
        xerr=imp_std[order], align="center",
        color=PALETTE[0], alpha=0.83, edgecolor="white",
        error_kw=dict(ecolor="black", lw=1.4, capsize=4)
    )
    ax.set_xlabel("Mean Decrease in MSE  (permutation importance)")
    ax.set_title(f"Random Forest Permutation Importance\n"
                 f"(mean ± 1 SD over {N_SPLITS} splits)")
    ax.xaxis.grid(True, linestyle="--", alpha=0.45)
    plt.tight_layout()
    savefig("fig4_rf_permutation_importance.png", fig)


# ════════════════════════════════════════════════════════════════════════════════
# 8.  FIGURES — GAM Partial Dependence Plots
# ════════════════════════════════════════════════════════════════════════════════

def plot_gam_pdp(gam_store: list):
    """
    Figure 5 – GAM Partial Dependence Plots for Cement (0), Water (3), Age (7)
    with 95% pointwise confidence intervals.
    The x-axis is rescaled back to original units using the stored StandardScaler.
    """
    gam_model, gam_sc = gam_store[0]   # use GAM fitted on first split
    pdp_feats = {"Cement": 0, "Water": 3, "Age": 7}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (fname, fidx) in zip(axes, pdp_feats.items()):
        XX  = gam_model.generate_X_grid(term=fidx, n=200)
        pdp, conf = gam_model.partial_dependence(
            term=fidx, X=XX, quantiles=(0.025, 0.975)
        )
        # Invert StandardScaler to recover original feature units
        x_raw = XX[:, fidx] * gam_sc.scale_[fidx] + gam_sc.mean_[fidx]

        ax.fill_between(x_raw, conf[:, 0], conf[:, 1],
                        alpha=0.22, color=PALETTE[2], label="95% CI")
        ax.plot(x_raw, pdp, color=PALETTE[2], lw=2.5, label="Partial effect f(x)")
        ax.axhline(0, color="grey", lw=0.9, linestyle="--")
        ax.set_xlabel(fname + (" (kg/m³)" if fname != "Age" else " (days)"),
                      fontsize=11)
        ax.set_ylabel("Partial Effect f(x)  [MPa]", fontsize=10)
        ax.set_title(f"GAM PDP — {fname}", fontweight="bold")
        ax.legend(fontsize=9)

    fig.suptitle("GAM Partial Dependence Plots with 95% Confidence Intervals",
                 fontsize=14, y=1.01)
    plt.tight_layout()
    savefig("fig5_gam_pdp.png", fig)


# ════════════════════════════════════════════════════════════════════════════════
# 9.  UNSUPERVISED LEARNING — PCA
# ════════════════════════════════════════════════════════════════════════════════

def run_pca(X, y, feat_names: list):
    """
    PCA on the 8 input variables after mandatory StandardScaler normalisation.
    Units vary from kg/m³ to Days; scaling is therefore essential.
    Returns: pca object, scores, loadings, explained variance ratio.
    """
    scaler  = StandardScaler()
    X_sc    = scaler.fit_transform(X)
    pca     = PCA()
    scores  = pca.fit_transform(X_sc)
    loadings = pca.components_.T          # shape (n_features, n_components)
    evr      = pca.explained_variance_ratio_

    print(f"\n── PCA Results ─────────────────────────────────────────────────")
    print(f"  PC1: {evr[0]:.1%}  PC2: {evr[1]:.1%}  PC3: {evr[2]:.1%}")
    print(f"  Cumulative (PC1–PC3): {evr[:3].sum():.1%}")
    return pca, scores, loadings, evr


def plot_scree(evr: np.ndarray):
    """Figure 6 – PCA Scree Plot: individual and cumulative explained variance."""
    pcs = np.arange(1, len(evr) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(pcs, evr * 100, color=PALETTE[0], alpha=0.75, label="Individual")
    ax.step(pcs, np.cumsum(evr) * 100, where="mid",
            color=PALETTE[1], lw=2.5, label="Cumulative")
    ax.axhline(80, color="grey", linestyle="--", lw=1, label="80% threshold")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance (%)")
    ax.set_title("PCA Scree Plot — Concrete Input Variables (StandardScaled)")
    ax.set_xticks(pcs)
    ax.legend(fontsize=9)
    plt.tight_layout()
    savefig("fig6_pca_scree.png", fig)


def plot_pca_biplot(scores: np.ndarray, loadings: np.ndarray,
                   evr: np.ndarray, y: np.ndarray, feat_names: list):
    """Figure 7 – PCA Biplot: PC1 vs PC2, observations coloured by Strength."""
    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(scores[:, 0], scores[:, 1],
                    c=y, cmap="Spectral_r", s=13, alpha=0.55, edgecolors="none")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Compressive Strength (MPa)", fontsize=9)

    # Feature loading arrows (scaled for visual clarity)
    scale = 3.5
    for i, fname in enumerate(feat_names):
        lx = loadings[i, 0] * scale
        ly = loadings[i, 1] * scale
        ax.annotate("", xy=(lx, ly), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.5))
        ax.text(lx * 1.16, ly * 1.16, fname,
                fontsize=8.5, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.65, ec="none"))

    ax.axhline(0, color="grey", lw=0.6, linestyle="--")
    ax.axvline(0, color="grey", lw=0.6, linestyle="--")
    ax.set_xlabel(f"PC1  ({evr[0]:.1%} variance explained)")
    ax.set_ylabel(f"PC2  ({evr[1]:.1%} variance explained)")
    ax.set_title("PCA Biplot (PC1 vs PC2) — Observations Coloured by Strength")
    plt.tight_layout()
    savefig("fig7_pca_biplot.png", fig)


# ════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # ── 1. Load data ─────────────────────────────────────────────────────────
    # For the actual UCI dataset, download the .xls from:
    #   https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
    DATA_PATH = "C:/Users/admin/Documents/bullshit/ST5227/Project-Apr 18 2359/dataset_and_codes/Concrete_Data.xls"  # change to preferred directory        
    df = load_data(DATA_PATH)
    print(f"Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")

    feat_names = [c for c in df.columns if c != "Strength"]
    X = df[feat_names].values
    y = df["Strength"].values

    # ── 2. EDA ───────────────────────────────────────────────────────────────
    eda_summary(df)
    plot_heatmap(df)
    plot_scatter_cement_age(df)

    # ── 3–4. Model training & evaluation ────────────────────────────────────
    print(f"\nRunning {N_SPLITS} splits × 5-fold CV …")
    results, imp_all, gam_store = run_evaluation(X, y)
    sdf = print_summary_table(results)

    # ── 5. Statistical test ──────────────────────────────────────────────────
    t_stat, p_val = paired_ttest(results)

    # ── 6–7. Figures: RMSE boxplots, importance, PDPs ───────────────────────
    plot_rmse_boxplots(results, sdf, t_stat, p_val)
    plot_permutation_importance(imp_all, feat_names)
    plot_gam_pdp(gam_store)

    # ── 8. PCA ───────────────────────────────────────────────────────────────
    pca, scores, loadings, evr = run_pca(X, y, feat_names)
    plot_scree(evr)
    plot_pca_biplot(scores, loadings, evr, y, feat_names)

    print(f"\n{'='*60}")
    print(f"All outputs written to  ./{OUT}/")
    print(f"{'='*60}")
