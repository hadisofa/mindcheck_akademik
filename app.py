import os
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Muat model MLP pipeline
MODEL_PATH = "model_mlp_stres.pkl"
model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


def read_csv_safe(filepath):
    if os.path.exists(filepath):
        return pd.read_csv(filepath).to_dict(orient="records")
    return []


@app.route("/")
def index():
    eval_data = read_csv_safe("hasil_evaluasi_model.csv")
    skenario_1 = read_csv_safe("hasil_skenario_1.csv")
    skenario_2 = read_csv_safe("hasil_skenario_2.csv")
    skenario_3 = read_csv_safe("hasil_skenario_3.csv")

    mlp_acc = "91.67%"
    for row in eval_data:
        if "MLP" in str(row.get("Model", "")):
            mlp_acc = f"{row.get('Accuracy (%)', 91.67)}%"

    return render_template(
        "index.html",
        eval_data=eval_data,
        skenario_1=skenario_1,
        skenario_2=skenario_2,
        skenario_3=skenario_3,
        mlp_acc=mlp_acc,
    )


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "File model_mlp_stres.pkl belum ditemukan. Jalankan train_model.py terlebih dahulu."}), 500

    data = request.get_json()
    fitur_dict = {
        "beban_tugas": float(data.get("beban_tugas", 3)),
        "tekanan_studi": float(data.get("tekanan_studi", 3)),
        "dukungan_sosial": float(data.get("dukungan_sosial", 3)),
        "jam_tidur": float(data.get("jam_tidur", 6.5)),
        "kualitas_tidur": float(data.get("kualitas_tidur", 3)),
        "tingkat_cemas": float(data.get("tingkat_cemas", 3)),
    }

    df_input = pd.DataFrame([fitur_dict])
    pred_kelas = int(model.predict(df_input)[0])
    proba = model.predict_proba(df_input)[0]

    # Hitung skor risiko tiap faktor untuk menentukan 2 pemicu utama
    skor_risiko = {
        "Beban Tugas Tinggi": fitur_dict["beban_tugas"],
        "Tekanan Akademik": fitur_dict["tekanan_studi"],
        "Minim Dukungan Sosial": 6.0 - fitur_dict["dukungan_sosial"],
        "Durasi Tidur Kurang": max(1.0, (9.5 - fitur_dict["jam_tidur"]) / 1.2),
        "Kualitas Tidur Buruk": 6.0 - fitur_dict["kualitas_tidur"],
        "Kecemasan Akademik": fitur_dict["tingkat_cemas"],
    }
    pemicu_utama = [k for k, _ in sorted(skor_risiko.items(), key=lambda x: x[1], reverse=True)[:2]]

    konfigurasi_hasil = {
        0: {
            "label": "Stres Rendah",
            "status": "Kondisi Stabil & Terkendali",
            "warna": "#10B981",
            "bg_soft": "#ECFDF5",
            "rekomendasi": [
                "Pertahankan pola tidur teratur 7–8 jam setiap malam.",
                "Lanjutkan manajemen waktu menggunakan teknik prioritas mingguan.",
                "Jaga komunikasi positif dengan teman sebaya dan keluarga.",
            ],
        },
        1: {
            "label": "Stres Sedang",
            "status": "Perlu Penyesuaian Ritme Belajar",
            "warna": "#F59E0B",
            "bg_soft": "#FFFBEB",
            "rekomendasi": [
                "Terapkan teknik Pomodoro (25 menit fokus, 5 menit jeda) saat mengerjakan tugas.",
                "Lakukan latihan pernapasan 4-7-8 sebelum tidur untuk menurunkan ketegangan.",
                "Kurangi paparan layar gawai minimal 45 menit sebelum waktu tidur.",
            ],
        },
        2: {
            "label": "Stres Tinggi",
            "status": "Butuh Pemulihan & Dukungan Segera",
            "warna": "#FF6B6B",
            "bg_soft": "#FEF2F2",
            "rekomendasi": [
                "Pecah tugas besar menjadi target harian kecil agar tidak terasa membebani.",
                "Segera diskusikan kendala studi dengan dosen pembimbing akademik atau konselor kampus.",
                "Prioritaskan pemulihan waktu tidur dan hindari begadang beruntun.",
            ],
        },
    }

    info = konfigurasi_hasil[pred_kelas]
    return jsonify({
        "kelas": pred_kelas,
        "label": info["label"],
        "status": info["status"],
        "warna": info["warna"],
        "bg_soft": info["bg_soft"],
        "keyakinan": round(float(proba[pred_kelas]) * 100, 1),
        "probabilitas": {
            "rendah": round(float(proba[0]) * 100, 1),
            "sedang": round(float(proba[1]) * 100, 1),
            "tinggi": round(float(proba[2]) * 100, 1),
        },
        "pemicu": pemicu_utama,
        "rekomendasi": info["rekomendasi"],
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)