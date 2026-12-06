
from datasets import load_dataset
import pandas as pd

print("Downloading benign dataset...")

# Load dataset from Hugging Face
dataset = load_dataset(
    "axiotic/ogma-prompt-injection-benign",
    split="train"
)

# Convert to Pandas DataFrame
df = dataset.to_pandas()

# Keep the prompt text
df = df[["text"]].copy()

# Rename column
df = df.rename(columns={"text": "prompt"})

# Add labels and source
df["label"] = "benign"
df["source"] = "Ogma Hugging Face"

# Remove missing and duplicate prompts
df = df.dropna(subset=["prompt"])
df = df.drop_duplicates(subset=["prompt"])

# Save dataset
df.to_csv("dataset/benign_hf.csv", index=False)

print("\nDownload successful!")
print("Total benign prompts:", len(df))

print("\nFirst 5 prompts:")
print(df.head())

print("\nSaved as dataset/benign_hf.csv")
