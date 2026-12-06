
import pandas as pd

# Load datasets
malicious_df = pd.read_csv("dataset/lakera_train.csv")
benign_df = pd.read_csv("dataset/benign_hf.csv")

# Dataset information
print("===== MALICIOUS DATASET =====")
print("Total rows:", len(malicious_df))
print("Columns:", malicious_df.columns.tolist())
print("Missing values:")
print(malicious_df.isnull().sum())

print("\n===== BENIGN DATASET =====")
print("Total rows:", len(benign_df))
print("Columns:", benign_df.columns.tolist())
print("Missing values:")
print(benign_df.isnull().sum())

# Duplicate checking
print("\n===== DUPLICATE CHECK =====")
print("Malicious duplicates:", malicious_df["text"].duplicated().sum())
print("Benign duplicates:", benign_df["prompt"].duplicated().sum())

# Show random samples
print("\n===== BENIGN SAMPLES =====")
print(benign_df["prompt"].sample(10, random_state=42).to_string(index=False))

print("\n===== MALICIOUS SAMPLES =====")
print(malicious_df["text"].sample(10, random_state=42).to_string(index=False))
