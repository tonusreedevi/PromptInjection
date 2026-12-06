
import re
import pandas as pd


def clean_text(text):
    """
    Normalize text while preserving the original prompt.
    """

    if pd.isna(text):
        return ""

    text = str(text)

    # Convert text to lowercase
    text = text.lower()

    # Replace newline, tab and multiple spaces
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing spaces
    text = text.strip()

    return text


def tokenize_text(text):
    """
    Split cleaned text into tokens.
    """

    if not text:
        return []

    tokens = re.findall(r"\b\w+\b", text)

    return tokens


def preprocess_dataset(input_path, output_path):

    # Load dataset
    df = pd.read_csv(input_path)

    # Preserve original prompt
    df["original_prompt"] = df["prompt"]

    # Clean prompt
    df["cleaned_prompt"] = df["prompt"].apply(clean_text)

    # Tokenize cleaned prompt
    df["tokens"] = df["cleaned_prompt"].apply(tokenize_text)

    # Save processed dataset
    df.to_csv(output_path, index=False)

    print("=" * 50)
    print("TEXT PREPROCESSING COMPLETED")
    print("=" * 50)

    print("\nTotal prompts:", len(df))

    print("\nSample preprocessing results:")

    for i in range(min(5, len(df))):
        print(f"\nPrompt {i + 1}")
        print("Original:", df.loc[i, "original_prompt"]) 
        print("Cleaned:", df.loc[i, "cleaned_prompt"])
        print("Tokens:", df.loc[i, "tokens"])

    print("\nSaved file:", output_path)


if __name__ == "__main__":

    preprocess_dataset(
        "dataset/prompts_balanced.csv",
        "dataset/prompts_preprocessed.csv"
    )
