
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_data(path):
    data = np.loadtxt(path, delimiter=",")
    return data[:, :-1], data[:, -1].astype(int)


def analyze_features(X, y):
    statistics = []
    distributions = []

    for i in range(X.shape[1]):
        x = X[:, i]
        values, counts = np.unique(x, return_counts=True)

        statistics.append({
            "Feature": f"X{i + 1}",
            "Unique Values": len(values),
            "Mean": np.mean(x),
            "Std": np.std(x),
            "Min": np.min(x),
            "Max": np.max(x),
            "Dominant (%)": max(counts) / len(x) * 100,
            "Correlation": np.corrcoef(x, y)[0, 1]
            if np.std(x) > 0 else np.nan
        })

        for value, count in zip(values, counts):
            distributions.append({
                "Feature": f"X{i + 1}",
                "Value": value,
                "Count": count,
                "Percentage": count / len(x) * 100
            })

    return pd.DataFrame(statistics), pd.DataFrame(distributions)


def plot_features(X, selected):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for ax, i in zip(axes, selected):
        x = X[:, i - 1]
        bins = np.arange(x.min() - 0.5, x.max() + 1.5, 1)

        ax.hist(x, bins=bins, edgecolor="black", alpha=0.8)
        ax.set_title(f"Distribution of X{i}")
        ax.set_xlabel("Feature Value")
        ax.set_ylabel("Frequency")

    axes[-1].set_visible(False)
    fig.suptitle("Distributions of Selected Features")
    plt.tight_layout()
    plt.savefig("results/figures/feature_distributions.png", dpi=300)
    plt.close()


def main():
    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)

    X, y = load_data("data/Dataset5.A_XY.csv")
    statistics, distributions = analyze_features(X, y)

    selected = [6, 5, 12, 14, 42]
    selected_stats = statistics.iloc[[i - 1 for i in selected]]

    statistics.to_csv("results/tables/feature_statistics.csv", index=False)
    distributions.to_csv("results/tables/feature_value_distributions.csv", index=False)
    selected_stats.to_csv("results/tables/selected_feature_statistics.csv", index=False)

    plot_features(X, selected)

    print("Dataset shape:", X.shape)
    print("Missing values:", np.isnan(X).sum())
    print("Class distribution:", np.unique(y, return_counts=True))
    print(selected_stats.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
