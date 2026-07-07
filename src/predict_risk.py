import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

def calculate_cagr(df, group_col, value_col, year_col):
    cagrs = {}
    for name, group in df.groupby(group_col):
        group_sorted = group.sort_values(year_col)
        group_valid = group_sorted[group_sorted[value_col] > 0]
        if len(group_valid) < 2:
            cagrs[name] = 0.0
            continue
        first_row = group_valid.iloc[0]
        last_row = group_valid.iloc[-1]
        y_start, y_end = first_row[year_col], last_row[year_col]
        v_start, v_end = first_row[value_col], last_row[value_col]
        if y_end > y_start:
            cagr = (v_end / v_start) ** (1.0 / (y_end - y_start)) - 1.0
            cagr = np.clip(cagr, -0.05, 0.15)
            cagrs[name] = cagr
        else:
            cagrs[name] = 0.0
    return cagrs

def main():
    print("--- Phase 5: Risk Trend and Future Projections (2022-2030) ---")
    imputed_df_path = "data/processed/Master_dataset_imputed.csv"
    encoded_df_path = "data/processed/Master_dataset_encoded.csv"
    if not os.path.exists(imputed_df_path) or not os.path.exists(encoded_df_path):
        raise FileNotFoundError("Master datasets not found. Please run previous phases first.")
    df_imputed = pd.read_csv(imputed_df_path)
    df_encoded = pd.read_csv(encoded_df_path)
    scaler = joblib.load("models/scaler.pkl")
    model = joblib.load("models/best_model.pkl")
    country_encoder = joblib.load("models/country_encoder.pkl")
    country_map = {i: name for i, name in enumerate(country_encoder.classes_)}
    exclude_cols = ['grand_total', 'empty', 'hdpe', 'ldpe', 'o', 'pet', 'pp', 'ps', 'pvc']
    feature_cols = [col for col in df_encoded.columns if col not in exclude_cols]
    pop_cagrs = calculate_cagr(df_imputed, 'country', 'Total Population', 'year')
    gdp_cagrs = calculate_cagr(df_imputed, 'country', 'GDP (USD)', 'year')
    latest_records = df_encoded.loc[df_encoded.groupby(['country_encoded', 'parent_company_encoded'])['year'].idxmax()].copy()
    future_predictions = []
    projection_years = list(range(2022, 2031))
    for year in projection_years:
        print(f"Projecting for year {year}...")
        year_df = latest_records.copy()
        years_elapsed = year - year_df['year']
        year_df['year'] = year
        for idx, row in year_df.iterrows():
            c_encoded = int(row['country_encoded'])
            c_name = country_map[c_encoded]
            p_cagr = pop_cagrs.get(c_name, 0.01)
            g_cagr = gdp_cagrs.get(c_name, 0.02)
            year_df.loc[idx, 'Total Population'] = row['Total Population'] * ((1.0 + p_cagr) ** years_elapsed[idx])
            year_df.loc[idx, 'GDP (USD)'] = row['GDP (USD)'] * ((1.0 + g_cagr) ** years_elapsed[idx])
        X_proj = year_df[feature_cols]
        X_proj_scaled = scaler.transform(X_proj)
        pred_log = model.predict(X_proj_scaled)
        pred_orig = np.expm1(pred_log)
        year_df['predicted_accumulation'] = np.clip(pred_orig, 0, None)
        future_predictions.append(year_df[['country_encoded', 'year', 'Total Population', 'Rainfall', 'GDP (USD)', 'volunteers', 'num_events', 'predicted_accumulation']])
    projections_df = pd.concat(future_predictions)
    projections_df['country'] = projections_df['country_encoded'].map(country_map)
    country_annual_pred = projections_df.groupby(['country', 'year']).agg({
        'predicted_accumulation': 'sum',
        'Total Population': 'mean',
        'GDP (USD)': 'mean',
        'Rainfall': 'mean',
        'volunteers': 'sum',
        'num_events': 'sum'
    }).reset_index()
    country_annual_hist = df_imputed.groupby(['country', 'year']).agg({
        'grand_total': 'sum',
        'Total Population': 'mean',
        'GDP (USD)': 'mean',
        'Rainfall': 'mean',
        'volunteers': 'sum',
        'num_events': 'sum'
    }).reset_index()
    country_annual_hist = country_annual_hist.rename(columns={'grand_total': 'predicted_accumulation'})
    country_trends = pd.concat([country_annual_hist, country_annual_pred]).sort_values(['country', 'year'])
    os.makedirs("reports", exist_ok=True)
    country_trends.to_csv("reports/country_risk_assessment.csv", index=False)
    country_trends.to_csv("reports/country_risk_assessment_detailed.csv", index=False)
    print("Saved country risk projections report to 'reports/country_risk_assessment_detailed.csv'")
    df_2030 = country_trends[country_trends['year'] == 2030].sort_values('predicted_accumulation', ascending=False)
    print("\n--- Top 10 At-Risk Countries for Plastic Accumulation in 2030 ---")
    print(f"{'Country':<25} | {'Predicted Accumulation (units)':<30}")
    print("-" * 60)
    for i, (_, row) in enumerate(df_2030.head(10).iterrows(), 1):
        print(f"{i:2d}. {row['country']:<22} | {row['predicted_accumulation']:<30.1f}")
    latest_hist = country_annual_hist[country_annual_hist['year'] == country_annual_hist['year'].max()]
    pred_2030 = df_2030[['country', 'predicted_accumulation']].rename(columns={'predicted_accumulation': 'pred_2030'})
    growth_compare = pd.merge(latest_hist, pred_2030, on='country')
    growth_compare['absolute_increase'] = growth_compare['pred_2030'] - growth_compare['predicted_accumulation']
    growth_compare['growth_rate_pct'] = (growth_compare['absolute_increase'] / growth_compare['predicted_accumulation']) * 100.0
    print("\n--- Top 5 Countries with Steepest Surge in Plastic Waste (relative growth rate) ---")
    print(f"{'Country':<25} | {'Historical (Units)':<20} | {'Projected 2030':<15} | {'Growth %':<10}")
    print("-" * 80)
    for i, (_, row) in enumerate(growth_compare.sort_values('growth_rate_pct', ascending=False).head(5).iterrows(), 1):
        print(f"{i:2d}. {row['country']:<22} | {row['predicted_accumulation']:<20.1f} | {row['pred_2030']:<15.1f} | {row['growth_rate_pct']:+.1f}%")
    os.makedirs("reports/figures", exist_ok=True)
    plt.figure(figsize=(11, 6))
    top_10 = df_2030.head(10)
    sns.barplot(data=top_10, x='predicted_accumulation', y='country', palette='Reds_r')
    plt.xlabel("Predicted Annual Corporate Plastic Accumulation (units)", fontsize=11)
    plt.ylabel("Country", fontsize=11)
    plt.title("Which regions are environmentally risky?\nTop 10 Countries Projected for Highest Plastic Accumulation in 2030", fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt_risk_path = "reports/figures/country_risk_projections.png"
    plt.savefig(plt_risk_path, dpi=150)
    plt.close()
    print(f"Saved country risk projections plot to '{plt_risk_path}'")
    global_trends = country_trends.groupby('year')['predicted_accumulation'].sum().reset_index()
    plt.figure(figsize=(10, 5.5))
    hist_years = global_trends[global_trends['year'] <= 2021]
    proj_years = global_trends[global_trends['year'] >= 2021]
    plt.plot(hist_years['year'], hist_years['predicted_accumulation'], marker='o', linewidth=2.5, color='darkblue', label='Historical Baseline (2019-2021)')
    plt.plot(proj_years['year'], proj_years['predicted_accumulation'], marker='s', linestyle='--', linewidth=2.5, color='darkorange', label='Projected Risk Trend (2022-2030)')
    plt.xlabel("Year", fontsize=11)
    plt.ylabel("Global Predicted Plastic Accumulation (units)", fontsize=11)
    plt.title("What is expected risk trend?\nProjected Global Ocean Plastic Accumulation Trajectory", fontsize=12, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt_trend_path = "reports/figures/expected_risk_trend.png"
    plt.savefig(plt_trend_path, dpi=150)
    plt.close()
    print(f"Saved expected risk trend plot to '{plt_trend_path}'")

if __name__ == "__main__":
    main()
