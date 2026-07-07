import pandas as pd
import os

print("Loading data...")
plastics_df = pd.read_csv("data/raw/break_free_plastic_cleanups.csv")
population = pd.read_csv("data/raw/totalpopulation_worldbank.csv", skiprows=4)
rainfall = pd.read_csv("data/raw/rainfall_worldbank.csv", skiprows=4)
gdp = pd.read_csv("data/raw/GDP.csv", skiprows=4)

print("\nFiltering the Plastic Cleanup data to focus on major corporate brands...")
plastics_df = plastics_df.dropna(subset=['parent_company'])

junk_categories = ['Unbranded', 'Grand Total', 'null', 'Assorted']
plastics_df = plastics_df[~plastics_df['parent_company'].isin(junk_categories)]

top_companies = plastics_df['parent_company'].value_counts().head(1000).index
filtered_plastics = plastics_df[plastics_df['parent_company'].isin(top_companies)]

print("\nMelting World Bank macroeconomic data to match...")
cols_to_drop = ['Indicator Name', 'Indicator Code', 'Unnamed: 70']
population = population.drop(columns=[c for c in cols_to_drop if c in population.columns])
rainfall = rainfall.drop(columns=[c for c in cols_to_drop if c in rainfall.columns])
gdp = gdp.drop(columns=[c for c in cols_to_drop if c in gdp.columns])

pop_melted = population.melt(id_vars=['Country Name', 'Country Code'], var_name='year', value_name='Total Population')
rain_melted = rainfall.melt(id_vars=['Country Name', 'Country Code'], var_name='year', value_name='Rainfall')
gdp_melted = gdp.melt(id_vars=['Country Name', 'Country Code'], var_name='year', value_name='GDP (USD)')

pop_melted['year'] = pop_melted['year'].astype(int)
rain_melted['year'] = rain_melted['year'].astype(int)
gdp_melted['year'] = gdp_melted['year'].astype(int)

pop_melted = pop_melted.rename(columns={'Country Name': 'country'})
rain_melted = rain_melted.rename(columns={'Country Name': 'country'})
gdp_melted = gdp_melted.rename(columns={'Country Name': 'country'})

filtered_plastics.loc[:, 'country'] = filtered_plastics['country'].str.title().str.strip()
pop_melted['country'] = pop_melted['country'].str.title().str.strip()
rain_melted['country'] = rain_melted['country'].str.title().str.strip()
gdp_melted['country'] = gdp_melted['country'].str.title().str.strip()

print("\nMerging all factors into a master Dataframe...")
master_df = pd.merge(filtered_plastics, pop_melted, on=['country', 'year'], how='left')
master_df = pd.merge(master_df, rain_melted, on=['country', 'Country Code', 'year'], how='left')
master_df = pd.merge(master_df, gdp_melted, on=['country', 'Country Code', 'year'], how='left')

num_features = master_df.shape[1]
print(f"\nFinal Master Dataset Shape: {master_df.shape[0]} rows, {num_features} columns (Features/Targets)")
print(master_df.info())

os.makedirs("data/processed", exist_ok=True)
master_df.to_csv("data/processed/Master_dataset.csv", index=False)
print("\nSuccess! Saved to data/processed/Master_dataset.csv")
