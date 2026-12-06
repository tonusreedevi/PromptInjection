
import pandas as pd

# Load datasets
malicious_df = pd.read_csv("dataset/lakera_train.csv")
benign_df = pd.read_csv("dataset/benign_hf.csv")

# Normalize text for comparison
malicious_prompts = set(
    malicious_df["text"]
    .dropna()
    .str.lower()
    .str.strip()
)

benign_prompts = set(
    benign_df["prompt"]
    .dropna()
    .str.lower()
    .str.strip()
)

# Find common prompts
common_prompts = malicious_prompts.intersection(benign_prompts)

print("===== OVERLAP CHECK =====")
print("Malicious unique prompts:", len(malicious_prompts))
print("Benign unique prompts:", len(benign_prompts))
print("Common prompts:", len(common_prompts))

if common_prompts:
    print("\nOverlapping prompts:")
    for prompt in list(common_prompts)[:10]:
        print("-", prompt)
else:
    print("\nNo exact normalized overlap found.")
