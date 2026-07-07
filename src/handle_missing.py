import pandas as pd
import os

print("--- Phase 3: Handling Missing Data ---")
df = pd.read_csv("data/processed/Master_dataset.csv")
print(f"Initial Shape: {df.shape}")

initial_rows = len(df)
df = df.dropna(subset=['grand_total'])
print(f"Dropped {initial_rows - len(df)} rows because they lacked a target 'grand_total'.")

plastic_cols = ['empty', 'hdpe', 'ldpe', 'o', 'pet', 'pp', 'ps', 'pvc']
df[plastic_cols] = df[plastic_cols].fillna(0)
print("Filled missing specific plastic counts with 0.")

df['volunteers'] = df['volunteers'].fillna(df['volunteers'].median())
print("Imputed missing 'volunteers' with the global median.")

macro_cols = ['Total Population', 'Rainfall', 'GDP (USD)']

for col in macro_cols:
    df[col] = df.groupby('country')[col].transform(lambda x: x.fillna(x.median()))
    df[col] = df[col].fillna(df[col].median())

print("Imputed missing Population, Rainfall, and GDP with country-specific (then global) medians.")

df = df.drop(columns=['Country Code'])

print("\n--- Final Verification ---")
print(df.isnull().sum())
print(f"\nFinal Imputed Dataset Shape: {df.shape}")

df.to_csv("data/processed/Master_dataset_imputed.csv", index=False)
print("Success! Cleaned and imputed dataset saved to 'Master_dataset_imputed.csv'.")
