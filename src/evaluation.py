
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score, roc_curve


def evaluate(model, scaler, X_test, y_test, y_train, cv_auc):
    os.makedirs("results/figures", exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)

    if scaler is not None:
        X_test = scaler.transform(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, probabilities)

    # Trivial classifier: always predict the majority class
    labels, counts = np.unique(y_train, return_counts=True)
    majority = labels[np.argmax(counts)]

    trivial = np.full(len(y_test), int(majority == 2))
    trivial_auc = roc_auc_score(y_test, trivial)

    # ROC curves
    fpr, tpr, _ = roc_curve(y_test, probabilities, pos_label=2)
    fpr_t, tpr_t, _ = roc_curve(y_test, trivial, pos_label=2)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"Best Model (AUC = {test_auc:.4f})")
    plt.plot(fpr_t, tpr_t, "--",
             label=f"Trivial Classifier (AUC = {trivial_auc:.4f})")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve on Test Dataset")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/figures/roc_curve.png", dpi=300)
    plt.close()

    results = pd.DataFrame({
        "Model": ["Best Model", "Trivial Classifier"],
        "CV AUC": [cv_auc, np.nan],
        "Test AUC": [test_auc, trivial_auc]
    })

    results.to_csv("results/tables/test_results.csv", index=False)

    print("\nTest Results:")
    print(results.round(4).to_string(index=False))
    print(f"AUC difference: {test_auc - cv_auc:.4f}")
