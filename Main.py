

from pathlib import Path
import numpy as np

import kagglehub
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

from xgboost import XGBClassifier

# -------------------------------------------------
# Load dataset
# -------------------------------------------------
def load_bank_dataset() -> pd.DataFrame:
    dataset_dir = Path(
        kagglehub.dataset_download("yufengsui/portuguese-bank-marketing-data-set")
    )
    print("Dataset downloaded to:", dataset_dir)

    csv_path = dataset_dir / "bank-full.csv"
    if not csv_path.exists():
        matches = list(dataset_dir.rglob("bank-full.csv"))
        if not matches:
            raise FileNotFoundError("bank-full.csv not found")
        csv_path = matches[0]

    return pd.read_csv(csv_path, sep=";")


# -------------------------------------------------
# Basic checks & EDA prints
# -------------------------------------------------
def basic_checks(df: pd.DataFrame) -> None:
    print(df.head(10))
    print("\nShape:", df.shape)

    print(f"Unique jobs: {df['job'].nunique()}")
    print(f"Unknown job entries: {(df['job'] == 'unknown').sum()}")

    print("\nNull counts per column:")
    print(df.isnull().sum())

    print(
        f"\nAge stats -> min={df['age'].min()}, "
        f"max={df['age'].max()}, mean={df['age'].mean():.4f}"
    )

    print("\nEducation categories:", df["education"].unique().tolist())
    print("Default value counts:")
    print(df["default"].value_counts())


# -------------------------------------------------
# Numeric EDA plots
# -------------------------------------------------
def plot_numeric_eda(df: pd.DataFrame) -> None:
    numeric_df = df.select_dtypes(include=["int64", "float64"])
    numeric_cols = list(numeric_df.columns)

    plt.figure(figsize=(12, 8))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    # Limit plots to first 9 columns (subplot safety)
    cols = numeric_cols[:9]

    plt.figure(figsize=(16, 12))
    for i, col in enumerate(cols, 1):
        plt.subplot(3, 3, i)
        sns.boxplot(x=df[col])
        plt.title(col)
    plt.tight_layout()
    plt.show()


# -------------------------------------------------
# Feature engineering (NO NaNs from pd.cut)
# -------------------------------------------------
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    print("\nTarget distribution (raw):")
    print(df["y"].value_counts())

    df["y"] = df["y"].map({"yes": 1, "no": 0})

    df["age_group"] = pd.cut(
        df["age"],
        bins=[-np.inf, 30, 40, 50, 60, np.inf],
        labels=["<=30", "30-40", "40-50", "50-60", "60+"],
        include_lowest=True,
    )

    df["balance_group"] = pd.cut(
        df["balance"],
        bins=[-np.inf, 0, 500, 2000, 10000, np.inf],
        labels=["<0", "0-500", "500-2000", "2000-10000", "10000+"],
        include_lowest=True,
    )

    df["long_call"] = (df["duration"] > 180).astype(int)
    df["contacted_before"] = (df["pdays"] != -1).astype(int)
    df["previous_contact_flag"] = (df["previous"] > 0).astype(int)
    df["balance_campaign_ratio"] = df["balance"] / (df["campaign"] + 1)

    # Drop education correctly
    df = df.drop(columns=["education"])

    print("\nNaNs after feature engineering:")
    print(df[["age_group", "balance_group"]].isna().sum())

    return df



# -------------------------------------------------
# Train XGBoost with correct eval_set handling
# -------------------------------------------------
def train_xgb(preprocessor, xgb, X_train, y_train, X_test, y_test):
    preprocessor.fit(X_train)

    Xtr = preprocessor.transform(X_train)
    Xte = preprocessor.transform(X_test)

    eval_set = [(Xtr, y_train), (Xte, y_test)]
    xgb.fit(Xtr, y_train, eval_set=eval_set, verbose=True)

    return xgb


def plot_logloss(results: dict) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(results["validation_0"]["logloss"], label="Train")
    plt.plot(results["validation_1"]["logloss"], label="Test")
    plt.xlabel("Boosting Iteration")
    plt.ylabel("Log Loss")
    plt.title("XGBoost Training vs Test Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main():
    df = load_bank_dataset()

    basic_checks(df)
    plot_numeric_eda(df)

    df = feature_engineering(df)

    X = df.drop(columns=["y"])
    y = df["y"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale_pos_weight = neg / pos
    print(f"\nClass imbalance -> neg={neg}, pos={pos}, scale_pos_weight={scale_pos_weight:.2f}")

    numeric_cols = X_train.select_dtypes(include=["int64", "float64"]).columns
    categorical_cols = X_train.select_dtypes(include=["object", "category"]).columns

    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    xgb = XGBClassifier(
        tree_method="hist",
        device="cuda",  # fallback handled below
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
    )

    try:
        xgb = train_xgb(preprocessor, xgb, X_train, y_train, X_test, y_test)
    except Exception as e:
        print("\nGPU training failed → switching to CPU")
        print("Reason:", repr(e))
        xgb.set_params(device="cpu")
        xgb = train_xgb(preprocessor, xgb, X_train, y_train, X_test, y_test)

    model = Pipeline(
        [
            ("preprocess", preprocessor),
            ("xgb", xgb),
        ]
    )

    results = xgb.evals_result()
    plot_logloss(results)

    y_pred = model.predict(X_test)
    print("\nAccuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification report:\n", classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
