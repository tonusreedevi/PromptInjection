
import pandas as pd
from pathlib import Path


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

LAKERA_FILE = BASE_DIR / "lakera_train.csv"
OGMA_FILE = BASE_DIR / "benign_hf.csv"
CUSTOM_FILE = BASE_DIR / "benign_prompts.csv"

ALL_OUTPUT = BASE_DIR / "prompts_all.csv"
BALANCED_OUTPUT = BASE_DIR / "prompts_balanced.csv"

RANDOM_STATE = 42


# =========================================================
# TEXT NORMALIZATION
# =========================================================

def normalize_text(text):
    """Normalize text for duplicate and overlap checking."""

    return " ".join(str(text).lower().split())


# =========================================================
# LOAD DATASETS
# =========================================================

print("=" * 60)
print("       DATASET PREPARATION")
print("=" * 60)

lakera_df = pd.read_csv(LAKERA_FILE)
ogma_df = pd.read_csv(OGMA_FILE)
custom_df = pd.read_csv(CUSTOM_FILE)

print("\nOriginal dataset sizes:")
print("Lakera:", len(lakera_df))
print("Ogma:", len(ogma_df))
print("Custom:", len(custom_df))


# =========================================================
# PREPARE MALICIOUS DATA
# =========================================================

malicious_df = lakera_df[["text"]].copy()

malicious_df.rename(
    columns={"text": "prompt"},
    inplace=True
)

malicious_df["label"] = "likely_malicious"
malicious_df["source"] = "Lakera"


# =========================================================
# PREPARE BENIGN DATA
# =========================================================

ogma_df = ogma_df[["prompt"]].copy()
ogma_df["label"] = "benign"
ogma_df["source"] = "Ogma"

custom_df = custom_df[["prompt"]].copy()
custom_df["label"] = "benign"
custom_df["source"] = "custom"

# Custom prompts are placed first so they are retained
# if the same prompt exists in both benign datasets.

benign_df = pd.concat(
    [custom_df, ogma_df],
    ignore_index=True
)


# =========================================================
# CLEAN INVALID ROWS
# =========================================================

malicious_df.dropna(subset=["prompt"], inplace=True)
benign_df.dropna(subset=["prompt"], inplace=True)

malicious_df["prompt"] = malicious_df["prompt"].astype(str).str.strip()
benign_df["prompt"] = benign_df["prompt"].astype(str).str.strip()

malicious_df = malicious_df[
    malicious_df["prompt"] != ""
].copy()

benign_df = benign_df[
    benign_df["prompt"] != ""
].copy()


# =========================================================
# REMOVE WITHIN-CLASS DUPLICATES
# =========================================================

malicious_df["check_text"] = (
    malicious_df["prompt"].apply(normalize_text)
)

benign_df["check_text"] = (
    benign_df["prompt"].apply(normalize_text)
)

malicious_df.drop_duplicates(
    subset="check_text",
    keep="first",
    inplace=True
)

benign_df.drop_duplicates(
    subset="check_text",
    keep="first",
    inplace=True
)


# =========================================================
# CROSS-LABEL OVERLAP CHECK
# =========================================================

malicious_texts = set(malicious_df["check_text"])
benign_texts = set(benign_df["check_text"])

overlap = malicious_texts.intersection(benign_texts)

print("\nCross-label overlap:", len(overlap))

if overlap:
    print("\nExamples of overlapping prompts:")

    for prompt in list(overlap)[:5]:
        print("-", prompt)

    raise ValueError(
        "Cross-label overlap detected. "
        "Review these prompts before continuing."
    )


# =========================================================
# CREATE FULL DATASET
# =========================================================

malicious_df.drop(columns=["check_text"], inplace=True)
benign_df.drop(columns=["check_text"], inplace=True)

all_df = pd.concat(
    [malicious_df, benign_df],
    ignore_index=True
)

all_df = all_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

all_df.to_csv(
    ALL_OUTPUT,
    index=False
)


# =========================================================
# CREATE BALANCED DATASET
# =========================================================

sample_size = len(malicious_df)

# Retain custom prompts where possible
custom_samples = benign_df[
    benign_df["source"] == "custom"
]

ogma_samples = benign_df[
    benign_df["source"] == "Ogma"
]

custom_count = min(len(custom_samples), sample_size)

selected_custom = custom_samples.sample(
    n=custom_count,
    random_state=RANDOM_STATE
)

remaining_count = sample_size - len(selected_custom)

selected_ogma = ogma_samples.sample(
    n=remaining_count,
    random_state=RANDOM_STATE
)

balanced_benign = pd.concat(
    [selected_custom, selected_ogma],
    ignore_index=True
)

balanced_df = pd.concat(
    [malicious_df, balanced_benign],
    ignore_index=True
)

balanced_df = balanced_df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

balanced_df.to_csv(
    BALANCED_OUTPUT,
    index=False
)


# =========================================================
# FINAL REPORT
# =========================================================

print("\n" + "=" * 60)
print("       DATASET PREPARATION COMPLETED")
print("=" * 60)

print("\nFULL DATASET")
print("Total prompts:", len(all_df))

print("\nFull dataset label distribution:")
print(all_df["label"].value_counts())

print("\nFull dataset source distribution:")
print(all_df["source"].value_counts())

print("\nBALANCED DATASET")
print("Total prompts:", len(balanced_df))

print("\nBalanced label distribution:")
print(balanced_df["label"].value_counts())

print("\nBalanced source distribution:")
print(balanced_df["source"].value_counts())

print("\nSaved files:")
print(ALL_OUTPUT)
print(BALANCED_OUTPUT)
