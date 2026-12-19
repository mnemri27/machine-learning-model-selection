
from eda import load_data
from model_selection import create_configurations, CV
from evaluation import evaluate


def main():
    X_train, y_train = load_data("data/Dataset5.A_XY.csv")
    X_test, y_test = load_data("data/Dataset5.B_XY.csv")

    configs = create_configurations()

    model, scaler, config, results = CV(
        X_train, y_train, configs
    )

    cv_auc = results.iloc[0]["Mean AUC"]

    print("\nBest configuration:", config)
    print("Total models trained:", len(configs) * 5 + 1)

    results.to_csv("results/tables/cv_results.csv", index=False)
    results.head(1).to_csv(
        "results/tables/best_configuration.csv", index=False
    )

    evaluate(model, scaler, X_test, y_test, y_train, cv_auc)


if __name__ == "__main__":
    main()
