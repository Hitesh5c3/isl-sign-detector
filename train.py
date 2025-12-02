# ============================================================
#  train.py  —  ISL Landmark Classifier Trainer
#  Converts CSV landmark data into a trained Keras model.
#  Saves scaler, label encoder, and model for TFJS conversion.
# ============================================================

import os
import glob
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib

def load_csvs(data_dir):
    pattern = os.path.join(data_dir, "*.csv")
    files = glob.glob(pattern)
    if not files:
        raise SystemExit(f"No CSV files found in {data_dir}")

    dfs = []
    for f in files:
        print("Loading:", f)
        df = pd.read_csv(f)
        dfs.append(df)

    data = pd.concat(dfs, ignore_index=True)
    return data

def prepare_data(df):
    if "label" not in df.columns:
        raise SystemExit("CSV must contain 'label' as first column")

    X = df.drop(columns=["label"]).values.astype(np.float32)
    y = df["label"].values

    # label encoding
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y_enc, le, scaler

def build_model(n_features, n_classes):
    inputs = keras.Input(shape=(n_features,), name="landmarks")

    x = keras.layers.Dense(256, activation="relu")(inputs)
    x = keras.layers.Dropout(0.35)(x)

    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(0.25)(x)

    x = keras.layers.Dense(64, activation="relu")(x)

    outputs = keras.layers.Dense(n_classes, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

def main(args):
    os.makedirs(args.out_dir, exist_ok=True)

    print("\n===== LOADING DATA =====")
    df = load_csvs(args.data_dir)
    print("Total samples:", len(df))

    print("\n===== PREPARING DATA =====")
    X, y, le, scaler = prepare_data(df)
    print("Classes:", len(np.unique(y)))

    n_features = X.shape[1]
    n_classes = len(np.unique(y))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.12, stratify=y, random_state=42
    )

    print("\n===== BUILDING MODEL =====")
    model = build_model(n_features, n_classes)
    model.summary()

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.4, patience=5, min_lr=1e-6
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=12, restore_best_weights=True
        )
    ]

    print("\n===== TRAINING =====")
    history = model.fit(
        X_train, y_train,
        validation_split=0.15,
        epochs=args.epochs,
        batch_size=64,
        callbacks=callbacks,
        verbose=2
    )

    print("\n===== TEST EVALUATION =====")
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {acc:.4f}")

    print("\n===== SAVING MODEL =====")
    model.save(args.out_dir)

    # Save label encoder
    joblib.dump(le, os.path.join(args.out_dir, "label_encoder.joblib"))

    # Save scaler
    joblib.dump(scaler, os.path.join(args.out_dir, "scaler.joblib"))

    # Save labels list for browser use
    labels_path = os.path.join(args.out_dir, "labels.json")
    with open(labels_path, "w") as f:
        import json
        json.dump(le.classes_.tolist(), f)

    print("\nTraining Complete! Saved to:", args.out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="saved_model/landmark_classifier")
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()

    main(args)
