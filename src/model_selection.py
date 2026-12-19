
import os
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from eda import load_data


def create_folds(y, k=5):
    rng = np.random.default_rng(42)
    folds = [[] for _ in range(k)]

    for label in np.unique(y):
        indices = np.where(y == label)[0]
        rng.shuffle(indices)

        parts = np.array_split(indices, k)

        for i in range(k):
            folds[i].extend(parts[i])

    return [np.array(fold) for fold in folds]


def create_configurations():
    configs = []

    for scale in [False, True]:
        for C in [0.01, 0.1, 1, 10, 100]:
            configs.append(("LR", scale, {"C": C}))

        for trees in [50, 100, 200]:
            for depth in [5, 10, None]:
                configs.append(("RF", scale, {
                    "n_estimators": trees,
                    "max_depth": depth
                }))

    return configs


def build_model(name, params):
    if name == "LR":
        return LogisticRegression(
            alpha=1 / params["C"],
            max_iter=5000,
            random_state=42
        )

    return RandomForestClassifier(
        **params, random_state=42, n_jobs=-1
    )


def CV(X, y, configs, k=5):
    folds = create_folds(y, k)
    results = []
    best_auc = -1

    for name, scale, params in configs:
        scores = []

        for i in range(k):
            val = folds[i]
            train = np.concatenate(folds[:i] + folds[i + 1:])

            X_train, X_val = X[train], X[val]

            if scale:
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_val = scaler.transform(X_val)

            model = build_model(name, params)
            model.fit(X_train, y[train])

            probabilities = model.predict_proba(X_val)[:, 1]
            scores.append(roc_auc_score(y[val], probabilities))

        mean_auc = np.mean(scores)

        results.append({
            "Classifier": name,
            "Standardization": scale,
            "Hyperparameters": str(params),
            "Mean AUC": mean_auc,
            "Std AUC": np.std(scores)
        })

        if mean_auc > best_auc:
            best_auc = mean_auc
            best_config = (name, scale, params)

        print(name, scale, params, round(mean_auc, 4))

    name, scale, params = best_config
    scaler = StandardScaler().fit(X) if scale else None

    best_model = build_model(name, params)
    best_model.fit(scaler.transform(X) if scale else X, y)

    results = pd.DataFrame(results)
    results = results.sort_values("Mean AUC", ascending=False, kind="stable")

    return best_model, scaler, best_config, results


def main():
    os.makedirs("results/tables", exist_ok=True)

    X, y = load_data("data/Dataset5.A_XY.csv")
    configs = create_configurations()
    folds = create_folds(y)

    for i, fold in enumerate(folds):
        print(f"Fold {i + 1}:", np.unique(y[fold], return_counts=True))

    assert np.array_equal(
        np.sort(np.concatenate(folds)), np.arange(len(y))
    )

    model, scaler, config, results = CV(X, y, configs)

    results.to_csv("results/tables/cv_results.csv", index=False)
    results.head(1).to_csv("results/tables/best_configuration.csv", index=False)

    print("\nBest configuration:", config)
    print(results.head(1).to_string(index=False))
    print("Total models trained:", len(configs) * 5 + 1)


if __name__ == "__main__":
    main()
