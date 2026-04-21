"""Train and compare Logistic Regression vs MLP for mode-choice prediction.

Usage:
    python src/train_baseline_mlp.py \
      --input data/raw/utm_hanoi_mode_choice.csv \
      --target mode_choice \
      --output-dir data/processed
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline and MLP models for mode choice.")
    parser.add_argument("--input", required=True, help="Path to input CSV file.")
    parser.add_argument("--target", default="mode_choice", help="Target column name.")
    parser.add_argument("--output-dir", default="data/processed", help="Directory for output artifacts.")
    parser.add_argument(
        "--drop-cols",
        nargs="*",
        default=["id", "rowid", "origlat", "origlon", "destlat", "destlon"],
        help="Optional columns to drop before training.",
    )
    return parser.parse_args()


def build_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    num_cols = x.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    cat_cols = [c for c in x.columns if c not in num_cols]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ]
    )


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)
    if args.target not in df.columns:
        raise ValueError(f"Target column '{args.target}' not found in input data.")

    drop_cols = [c for c in args.drop_cols if c in df.columns]

    x = df.drop(columns=[args.target] + drop_cols)
    y = df[args.target]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    preprocessor = build_preprocessor(x)
    x_train_proc = preprocessor.fit_transform(x_train)
    x_test_proc = preprocessor.transform(x_test)

    logreg = LogisticRegression(max_iter=300, class_weight="balanced")
    logreg.fit(x_train_proc, y_train)
    y_pred_lr = logreg.predict(x_test_proc)

    if hasattr(x_train_proc, "toarray"):
        x_train_dense = x_train_proc.toarray()
        x_test_dense = x_test_proc.toarray()
    else:
        x_train_dense = x_train_proc
        x_test_dense = x_test_proc

    x_train_dense = np.asarray(x_train_dense, dtype=np.float32)
    x_test_dense = np.asarray(x_test_dense, dtype=np.float32)

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)

    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        learning_rate_init=1e-3,
        batch_size=256,
        max_iter=200,
        early_stopping=True,
        random_state=42,
    )
    mlp.fit(x_train_dense, y_train_enc)
    y_pred_enc = mlp.predict(x_test_dense)
    y_pred_mlp = le.inverse_transform(y_pred_enc)

    metrics = {
        "logistic_accuracy": accuracy_score(y_test, y_pred_lr),
        "logistic_f1_macro": f1_score(y_test, y_pred_lr, average="macro"),
        "mlp_accuracy": accuracy_score(y_test_enc, y_pred_enc),
        "mlp_f1_macro": f1_score(y_test_enc, y_pred_enc, average="macro"),
    }

    print("=== Logistic Regression ===")
    print(f"Accuracy: {metrics['logistic_accuracy']:.4f}")
    print(f"F1-macro: {metrics['logistic_f1_macro']:.4f}")
    print(classification_report(y_test, y_pred_lr))

    print("=== MLPClassifier ===")
    print(f"Accuracy: {metrics['mlp_accuracy']:.4f}")
    print(f"F1-macro: {metrics['mlp_f1_macro']:.4f}")
    print(classification_report(y_test, y_pred_mlp))

    pd.Series(metrics).to_csv(output_dir / "metrics_summary.csv", header=["value"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ConfusionMatrixDisplay.from_estimator(logreg, x_test_proc, y_test, ax=axes[0], cmap="Blues")
    axes[0].set_title("Confusion Matrix - Logistic Regression")

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred_mlp, ax=axes[1], cmap="Blues")
    axes[1].set_title("Confusion Matrix - MLPClassifier")

    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
