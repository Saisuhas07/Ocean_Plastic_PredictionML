import pandas as pd
from sklearn.preprocessing import LabelEncoder
import pickle
import os

print("--- Phase 4: Encoding Text to Numbers ---")
df = pd.read_csv("data/processed/Master_dataset_imputed.csv")

country_encoder = LabelEncoder()
company_encoder = LabelEncoder()

df['country_encoded'] = country_encoder.fit_transform(df['country'])
df['parent_company_encoded'] = company_encoder.fit_transform(df['parent_company'])

print(f"Encoded {len(country_encoder.classes_)} unique Countries.")
print(f"Encoded {len(company_encoder.classes_)} unique Parent Companies.")

df = df.drop(columns=['country', 'parent_company'])

os.makedirs("models", exist_ok=True)
with open('models/country_encoder.pkl', 'wb') as f:
    pickle.dump(country_encoder, f)
with open('models/company_encoder.pkl', 'wb') as f:
    pickle.dump(company_encoder, f)

print("\n--- Final ML-Ready Dataset ---")
print(df.info())

df.to_csv("data/processed/Master_dataset_encoded.csv", index=False)
print("\nSuccess! Dataset is 100% Numbers. Saved to 'Master_dataset_encoded.csv'.")
