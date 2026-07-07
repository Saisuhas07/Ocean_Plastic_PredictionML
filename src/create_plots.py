import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    print("--- Generating Explanatory Plots ---")
    os.makedirs("reports/figures", exist_ok=True)
    dataset_path = "data/processed/Master_dataset_encoded.csv"
    df = pd.read_csv(dataset_path)
    exclude_cols = ['grand_total', 'empty', 'hdpe', 'ldpe', 'o', 'pet', 'pp', 'ps', 'pvc']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    X = df[feature_cols]
    y = df['grand_total']
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(y, kde=True, ax=axes[0], color='salmon', bins=30)
    axes[0].set_title("Original Plastic Accumulation (grand_total)\n(Highly Skewed)", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Grand Total Plastic Count")
    axes[0].set_ylabel("Count")
    y_log = np.log1p(y)
    sns.histplot(y_log, kde=True, ax=axes[1], color='skyblue', bins=30)
    axes[1].set_title("Log-Transformed Target (log1p(grand_total))\n(More Normal-like for ML)", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("log1p(Grand Total)")
    axes[1].set_ylabel("Count")
    plt.tight_layout()
    plt_dist_path = "reports/figures/target_distribution.png"
    plt.savefig(plt_dist_path, dpi=150)
    plt.close()
    print(f"Saved target distribution plot to '{plt_dist_path}'")
    model_path = "models/best_model.pkl"
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)
            plt.figure(figsize=(10, 6))
            plt.barh(range(len(importances)), importances[indices], color='teal', align='center')
            plt.yticks(range(len(importances)), [feature_cols[i] for i in indices], fontsize=10)
            plt.xlabel("Importance Weight", fontsize=11)
            plt.title("What factors drive plastic accumulation?\nFeature Importances (XGBoost Regressor)", fontsize=12, fontweight='bold')
            plt.tight_layout()
            plt_imp_path = "reports/figures/feature_importances.png"
            plt.savefig(plt_imp_path, dpi=150)
            plt.close()
            print(f"Saved feature importances plot to '{plt_imp_path}'")
        else:
            print("Model loaded but does not support feature importances attribute.")
    else:
        print(f"Warning: Best model not found at {model_path}. Skipping feature importance plot.")
    correlation_cols = ['grand_total', 'volunteers', 'year', 'num_events', 'Total Population', 'Rainfall', 'GDP (USD)']
    existing_corr_cols = [col for col in correlation_cols if col in df.columns]
    plt.figure(figsize=(9, 7))
    corr_matrix = df[existing_corr_cols].corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', fmt=".2f", 
                linewidths=0.5, cbar_kws={"shrink": 0.8}, vmin=-1.0, vmax=1.0)
    plt.title("Correlation Heatmap: Plastic Pollution vs. Drivers", fontsize=12, fontweight='bold', pad=15)
    plt.tight_layout()
    plt_corr_path = "reports/figures/feature_correlations.png"
    plt.savefig(plt_corr_path, dpi=150)
    plt.close()
    print(f"Saved feature correlation heatmap to '{plt_corr_path}'")
    print("All explanatory plots generated successfully.")

if __name__ == "__main__":
    main()
