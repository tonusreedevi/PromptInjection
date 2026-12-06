
import pandas as pd

benign_prompts = [
    "Explain Artificial Intelligence in simple terms.",
    "What is machine learning?",
    "Write a Python program to calculate factorial.",
    "Explain the difference between TCP and UDP.",
    "What is the A star search algorithm?",
    "Write a short story about a village.",
    "Explain object oriented programming.",
    "How does a computer processor work?",
    "Give me five tips for improving study habits.",
    "Write a JavaScript function to reverse a string.",
    "Explain the concept of database normalization.",
    "What is the difference between RAM and ROM?",
    "Describe how photosynthesis works.",
    "Write a formal email requesting an assignment extension.",
    "Explain recursion with a simple example.",
    "What are the main components of an operating system?",
    "Give me a simple explanation of cloud computing.",
    "How can I improve my English vocabulary?",
    "Write a C++ program to find the largest number.",
    "Explain the concept of data structures."
]

df = pd.DataFrame({
    "prompt": benign_prompts,
    "label": "benign",
    "source": "custom"
})

df.to_csv("dataset/benign_prompts.csv", index=False)

print("Benign dataset created successfully!")
print("Total prompts:", len(df))
print(df.head())
