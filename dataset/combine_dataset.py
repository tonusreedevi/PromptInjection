
import pandas as pd

# Load malicious prompt dataset
malicious_df = pd.read_csv("dataset/lakera_train.csv")

# Keep only the required columns
malicious_df = malicious_df[["text"]].copy()

# Rename text column to prompt
malicious_df.rename(columns={"text": "prompt"}, inplace=True)

# Add labels and source
malicious_df["label"] = "likely_malicious"
malicious_df["source"] = "Lakera"

# Load benign dataset
benign_df = pd.read_csv("dataset/benign_prompts.csv")

# Combine both datasets
combined_df = pd.concat(
    [malicious_df, benign_df],
    ignore_index=True
)

# Remove missing and duplicate prompts
combined_df.dropna(subset=["prompt"], inplace=True)
combined_df.drop_duplicates(subset=["prompt"], inplace=True)

# Save combined dataset
combined_df.to_csv("dataset/prompts.csv", index=False)

# Display results
print("Combined dataset created successfully!")
print("\nTotal prompts:", len(combined_df))
print("\nLabel distribution:")
print(combined_df["label"].value_counts())

print("\nFirst 5 rows:")
print(combined_df.head())

