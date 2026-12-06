
from datasets import load_dataset
import pandas as pd

# Download dataset from Hugging Face
dataset = load_dataset(
    "Lakera/gandalf_ignore_instructions"
)

# Display available splits
print(dataset)

# Convert training split into DataFrame
df = dataset["train"].to_pandas()

# Display first 5 rows
print(df.head())

# Display column names
print(df.columns)

# Save as CSV
df.to_csv(
    "dataset/lakera_train.csv",
    index=False
)

print("Dataset downloaded successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nFirst 10 Rows:")
print(df.head(10))

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())