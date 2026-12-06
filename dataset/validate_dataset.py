
import pandas as pd

# Load prepared dataset
df = pd.read_csv("dataset/prompts_balanced.csv")

print("=" * 50)
print("       DATASET VALIDATION REPORT")
print("=" * 50)

# 1. Basic information
print("\n[1] BASIC INFORMATION")
print("Total rows:", len(df))
print("Total columns:", len(df.columns))
print("Column names:", list(df.columns))

# 2. Missing values
print("\n[2] MISSING VALUES")
print(df.isnull().sum())

# 3. Duplicate prompts
print("\n[3] DUPLICATE PROMPTS")

def normalize_text(text):
    return " ".join(str(text).lower().split())

df["normalized_prompt"] = df["prompt"].apply(normalize_text)

duplicate_count = df["normalized_prompt"].duplicated().sum()

print("Duplicate prompts:", duplicate_count)

# 4. Label distribution
print("\n[4] LABEL DISTRIBUTION")
print(df["label"].value_counts())

# 5. Source distribution
print("\n[5] SOURCE DISTRIBUTION")
print(df["source"].value_counts())

# 6. Empty prompts
print("\n[6] EMPTY PROMPTS")

empty_count = (
    df["prompt"].isna() |
    (df["prompt"].astype(str).str.strip() == "")
).sum()

print("Empty prompts:", empty_count)

# 7. Prompt length analysis
print("\n[7] PROMPT LENGTH ANALYSIS")

df["prompt_length"] = df["prompt"].astype(str).apply(len)

print(df["prompt_length"].describe())

# 8. Sample benign prompts
print("\n[8] SAMPLE BENIGN PROMPTS")

benign_samples = df[df["label"] == "benign"]["prompt"].head(5)

for i, prompt in enumerate(benign_samples, 1):
    print(f"{i}. {prompt}")

# 9. Sample malicious prompts
print("\n[9] SAMPLE LIKELY MALICIOUS PROMPTS")

malicious_samples = df[
    df["label"] == "likely_malicious"
]["prompt"].head(5)

for i, prompt in enumerate(malicious_samples, 1):
    print(f"{i}. {prompt}")

# 10. Final validation status
print("\n" + "=" * 50)
print("             VALIDATION SUMMARY")
print("=" * 50)

if duplicate_count == 0 and empty_count == 0 and df.isnull().sum().sum() == 0:
    print("Basic validation: PASSED")
else:
    print("Basic validation: NEEDS REVIEW")

print("\nDataset validation completed!")
