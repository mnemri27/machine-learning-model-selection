# Machine Learning Model Selection and Evaluation

A binary classification project comparing Logistic Regression and Random Forest using stratified cross-validation, hyperparameter tuning and independent test evaluation.

## Features

- Exploratory Data Analysis (EDA)
- Stratified 5-fold cross-validation from scratch
- Hyperparameter tuning
- Feature standardization
- ROC-AUC evaluation
- Comparison with a trivial classifier

## Results

A total of 28 configurations were evaluated, resulting in 141 model fits, including the final model.

The best configuration was a Random Forest with 200 trees, a maximum depth of 10 and no standardization.

| Metric | AUC |
|---|---:|
| Cross-validation | 0.8845 |
| Independent test | 0.8734 |
| Trivial classifier | 0.5000 |

![ROC Curve](results/figures/roc_curve.png)

## Project Structure

```
src/
├── eda.py
├── model_selection.py
├── evaluation.py
└── main.py

results/
├── figures/
└── tables/
```

## Installation and Usage

Install dependencies:

```bash
uv sync
```

Run exploratory data analysis:

```bash
uv run python src/eda.py
```

Run model selection and evaluation:

```bash
uv run python src/main.py
```

The original datasets are not included in this repository and must be placed in the `data/` directory before running the scripts.

## Technologies

Python, NumPy, Pandas, scikit-learn, Matplotlib and uv.

## Academic Context

Developed for the HY-577 Introduction to Machine Learning course at the University of Crete.
