import pandas as pd

plastic = pd.read_csv("data/raw/plastic_accumulation.csv")
population = pd.read_csv("data/raw/totalpopulation_worldbank.csv", skiprows=4)
rainfall = pd.read_csv("data/raw/rainfall_worldbank.csv", skiprows=4)
coastal = pd.read_csv("data/raw/coastalpopulation.csv")
environment = pd.read_csv("data/raw/environment_ocean_index.csv")
plastic_share = pd.read_csv("data/raw/share-of-global-plastic-waste-emitted-to-the-ocean.csv")

datasets = {
    "Plastic Accumulation": plastic,
    "Population (World Bank)": population,
    "Rainfall (World Bank)": rainfall,
    "Coastal Population": coastal,
    "Environment Ocean Index": environment,
    "Plastic Share": plastic_share
}

print("=== Column Names for All Datasets ===\n")
for name, df in datasets.items():
    print(f"--- {name} ---")
    print(list(df.columns))
    print("\n")
