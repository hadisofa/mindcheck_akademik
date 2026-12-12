import numpy as np
import pandas as pd
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

import train_model


def get_data():
    df = train_model.load_or_generate_dataset(n_samples=1200, random_state=42)
    X = df.drop(columns=["tingkat_stres"])
    y = df["tingkat_stres"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    return X_train, X_test, y_train, y_test


def run_scenario_1(X_train, X_test, y_train, y_test):
    architectures = [(32,), (64,), (64, 32), (128, 64), (128, 64, 32)]
    rows = []
    for arch in architectures:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=arch,
                activation="relu",
                learning_rate_init=0.001,
                max_iter=500,
                random_state=42,
            )),
        ])
        t0 = time.time()
        pipe.fit(X_train, y_train)
        elapsed = time.time() - t0
        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred) * 100
        f1 = f1_score(y_test, y_pred, average="macro")
        rows.append({
            "Hidden Layer": str(arch),
            "Accuracy (%)": round(acc, 2),
            "Macro F1-Score": round(f1, 4),
            "Waktu Latih (detik)": round(elapsed, 4),
        })
    df = pd.DataFrame(rows)
    df.to_csv("hasil_skenario_1.csv", index=False)
    print("=== Skenario 1: Arsitektur Hidden Layer ===")
    print(df.to_string(index=False))
    return df


def run_scenario_2(X_train, X_test, y_train, y_test):
    activations = ["relu", "tanh", "logistic"]
    rows = []
    for act in activations:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation=act,
                learning_rate_init=0.001,
                max_iter=500,
                random_state=42,
            )),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred) * 100
        prec = precision_score(y_test, y_pred, average="macro")
        rec = recall_score(y_test, y_pred, average="macro")
        f1 = f1_score(y_test, y_pred, average="macro")
        rows.append({
            "Aktivasi": act,
            "Accuracy (%)": round(acc, 2),
            "Macro Precision": round(prec, 4),
            "Macro Recall": round(rec, 4),
            "Macro F1-Score": round(f1, 4),
        })
    df = pd.DataFrame(rows)
    df.to_csv("hasil_skenario_2.csv", index=False)
    print("\n=== Skenario 2: Fungsi Aktivasi ===")
    print(df.to_string(index=False))
    return df


def run_scenario_3(X_train, X_test, y_train, y_test):
    combos = [
        (0.01, 0.0001),
        (0.001, 0.0001),
        (0.001, 0.01),
        (0.0005, 0.001),
    ]
    rows = []
    for lr, alpha in combos:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                learning_rate_init=lr,
                alpha=alpha,
                max_iter=500,
                random_state=42,
            )),
        ])
        pipe.fit(X_train, y_train)
        mlp = pipe.named_steps["mlp"]
        train_acc = pipe.score(X_train, y_train) * 100
        test_acc = pipe.score(X_test, y_test) * 100
        gap = train_acc - test_acc
        rows.append({
            "learning_rate_init": lr,
            "alpha": alpha,
            "Jumlah Iterasi Konvergen": mlp.n_iter_,
            "Train Accuracy (%)": round(train_acc, 2),
            "Test Accuracy (%)": round(test_acc, 2),
            "Selisih Gap (%)": round(gap, 2),
        })
    df = pd.DataFrame(rows)
    df.to_csv("hasil_skenario_3.csv", index=False)
    print("\n=== Skenario 3: Learning Rate & Regularization ===")
    print(df.to_string(index=False))
    return df


def main():
    X_train, X_test, y_train, y_test = get_data()
    run_scenario_1(X_train, X_test, y_train, y_test)
    run_scenario_2(X_train, X_test, y_train, y_test)
    run_scenario_3(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()
