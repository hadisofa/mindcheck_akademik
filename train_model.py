import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def load_or_generate_dataset(n_samples=1200, random_state=42):
    """
    Membuat dataset sintetis realistis untuk klasifikasi tingkat stres akademik.

    Untuk menggunakan dataset Kaggle asli, ganti baris di bawah dengan:
        df = pd.read_csv('dataset_kaggle.csv')
        # pastikan kolom sesuai: beban_tugas, tekanan_studi, dukungan_sosial,
        # jam_tidur, kualitas_tidur, tingkat_cemas, tingkat_stres
        return df
    """
    rng = np.random.default_rng(random_state)

    beban_tugas = rng.integers(1, 6, size=n_samples)
    tekanan_studi = rng.integers(1, 6, size=n_samples)
    dukungan_sosial = rng.integers(1, 6, size=n_samples)
    jam_tidur = np.round(rng.uniform(3.5, 9.5, size=n_samples), 1)
    kualitas_tidur = rng.integers(1, 6, size=n_samples)
    tingkat_cemas = rng.integers(1, 6, size=n_samples)

    skor = (
        beban_tugas * 1.4
        + tekanan_studi * 1.3
        + tingkat_cemas * 1.2
        - dukungan_sosial * 1.1
        - (jam_tidur - 3.5) * 0.6
        - kualitas_tidur * 0.8
    )
    skor += rng.normal(0, 1.5, size=n_samples)

    t1, t2 = np.quantile(skor, [0.33, 0.66])
    tingkat_stres = np.where(skor <= t1, 0, np.where(skor <= t2, 1, 2))

    df = pd.DataFrame({
        "beban_tugas": beban_tugas,
        "tekanan_studi": tekanan_studi,
        "dukungan_sosial": dukungan_sosial,
        "jam_tidur": jam_tidur,
        "kualitas_tidur": kualitas_tidur,
        "tingkat_cemas": tingkat_cemas,
        "tingkat_stres": tingkat_stres,
    })
    return df


def main():
    df = load_or_generate_dataset(n_samples=1200, random_state=42)

    X = df.drop(columns=["tingkat_stres"])
    y = df["tingkat_stres"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    mlp_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            alpha=0.001,
            max_iter=500,
            early_stopping=True,
            random_state=42,
        )),
    ])

    rf_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(random_state=42)),
    ])
    svc_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", probability=True, random_state=42)),
    ])

    models = {
        "MLP (64,32)": mlp_pipeline,
        "Random Forest": rf_pipeline,
        "SVC (RBF)": svc_pipeline,
    }

    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred) * 100
        prec = precision_score(y_test, y_pred, average="macro")
        rec = recall_score(y_test, y_pred, average="macro")
        f1 = f1_score(y_test, y_pred, average="macro")
        rows.append({
            "Model": name,
            "Accuracy (%)": round(acc, 2),
            "Macro Precision": round(prec, 4),
            "Macro Recall": round(rec, 4),
            "Macro F1-Score": round(f1, 4),
        })

    eval_df = pd.DataFrame(rows)
    eval_df.to_csv("hasil_evaluasi_model.csv", index=False)
    print(eval_df.to_string(index=False))

    joblib.dump(mlp_pipeline, "model_mlp_stres.pkl")
    print("\nModel disimpan ke model_mlp_stres.pkl")

    os.makedirs("static", exist_ok=True)
    y_pred_mlp = mlp_pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_mlp)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="GnBu",
                xticklabels=["Rendah", "Sedang", "Tinggi"],
                yticklabels=["Rendah", "Sedang", "Tinggi"])
    plt.xlabel("Prediksi")
    plt.ylabel("Aktual")
    plt.title("Confusion Matrix - MLP")
    plt.tight_layout()
    plt.savefig("static/confusion_matrix.png", dpi=150)
    plt.close()
    print("Confusion Matrix disimpan ke static/confusion_matrix.png")


if __name__ == "__main__":
    main()
