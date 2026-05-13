import pandas as pd

df = pd.read_csv("predictions.csv")

print(df["predicted_label"].value_counts())

print(df["predicted_probability"].mean())

print(df["predicted_probability"].median())

print((df["predicted_probability"] > 0.9).mean())

print((df["predicted_probability"] < 0.6).mean())

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

plt.hist(df["predicted_probability"], bins=20)

plt.xlabel("Predicted Probability")
plt.ylabel("Count")
plt.title("Confidence Distribution")

plt.savefig("confidence_histogram.png")
