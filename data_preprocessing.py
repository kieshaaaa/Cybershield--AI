import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from config import DATASET, PREPROCESSING


def load_real_dataset():

    path = DATASET["real_data_path"]

    print("\nLoading real dataset...")
    print(f"Path: {path}")

    df = pd.read_csv(path)

    df.columns = df.columns.str.strip()

    print(f"Original shape: {df.shape}")

    df["label"] = df["Label"].apply(
        lambda x: 0 if str(x).strip().upper() == "BENIGN" else 1
    )

    df = df.drop(columns=["Label"])

    # Replace infinity with NaN
    df = df.replace([np.inf, -np.inf], np.nan)

    # Convert all columns to numeric safely
    for col in df.columns:
        if col != "label":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # MINIMAL CHANGE: fill instead of drop
    df = df.fillna(0)

    print("Cleaned dataset shape:", df.shape)

    return df


def encode_categoricals(df):

    label_col = DATASET["label_column"]

    encoders = {}

    cat_cols = df.select_dtypes(include=["object"]).columns

    cat_cols = [c for c in cat_cols if c != label_col]

    for col in cat_cols:

        print(f"Encoding: {col}")

        le = LabelEncoder()

        df[col] = le.fit_transform(df[col].astype(str))

        encoders[col] = le

    return df, encoders


def split_and_scale(df):

    label_col = DATASET["label_column"]

    X = df.drop(columns=[label_col])

    y = df[label_col]

    feature_names = X.columns.tolist()

    print("\nSplitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=PREPROCESSING["test_size"],
        random_state=DATASET["random_seed"],
        stratify=y
    )

    scaler = None

    if PREPROCESSING["scale_features"]:

        print("Applying StandardScaler...")

        # MINIMAL FIX: clean before scaling
        X_train = X_train.replace([np.inf, -np.inf], np.nan)
        X_test = X_test.replace([np.inf, -np.inf], np.nan)

        X_train = X_train.clip(-1e15, 1e15)
        X_test = X_test.clip(-1e15, 1e15)

        X_train = X_train.fillna(0)
        X_test = X_test.fillna(0)

        scaler = StandardScaler()

        X_train = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=feature_names
        )

        X_test = pd.DataFrame(
            scaler.transform(X_test),
            columns=feature_names
        )

    print(f"Train size: {len(X_train)}")
    print(f"Test size: {len(X_test)}")

    return X_train, X_test, y_train, y_test, feature_names, scaler


def run_preprocessing():

    print("\n" + "="*60)
    print("STEP 1: DATA PREPROCESSING")
    print("="*60)

    if DATASET["use_real_data"]:

        df = load_real_dataset()

    else:
        raise ValueError("Set use_real_data = True in config.py")

    if PREPROCESSING["encode_categoricals"]:

        df, encoders = encode_categoricals(df)

    else:
        encoders = {}

    X_train, X_test, y_train, y_test, feature_names, scaler = split_and_scale(df)

    print("\nPreprocessing complete")

    return X_train, X_test, y_train, y_test, feature_names, scaler, encoders


if __name__ == "__main__":

    run_preprocessing()

