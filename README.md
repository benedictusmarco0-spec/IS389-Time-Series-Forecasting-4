# IS389 Time Series Forecasting — Streamlit Deployment

Aplikasi ini merupakan prototipe deployment untuk **Process 3 — Time Series Forecasting** pada laporan IS389.

## Model dan variabel

- Target: `DailySaleAvg` (rata-rata unit penjualan per hari)
- Variabel waktu: `ArrivalDate`
- Agregasi: rata-rata `DailySaleAvg` per `ArrivalDate`
- Chronological split: 80% training dan 20% testing
- Metode pembanding: Simple Average, SMA (3), SES, ARIMA (0,1,1)
- Model utama yang ditampilkan: ARIMA (0,1,1), sesuai laporan IS389
- Horizon forecast: 7 hari

## Struktur folder

```text
Food_Waste_Time_Series_Streamlit/
├── app.py
├── requirements.txt
└── README.md
```

Tidak perlu menyimpan dataset di GitHub. Aplikasi menyediakan contoh data IS389 dan fitur upload dataset Excel/CSV.

## Format dataset yang diunggah

File Excel atau CSV wajib memiliki dua kolom:

| ArrivalDate | DailySaleAvg |
|---|---:|
| 2025-06-12 | 8.63 |
| 2025-06-13 | 21.80 |

Jika file berisi data per batch seperti dataset BigBasket, aplikasi akan mengelompokkan data berdasarkan `ArrivalDate` dan menghitung rata-rata `DailySaleAvg` untuk setiap tanggal.

## Menjalankan secara lokal (Windows)

Buka Anaconda Prompt atau Command Prompt, lalu masuk ke folder proyek. Contoh:

```cmd
cd /d "D:\Kuliah\Semster 3\Data Analysis\Lab Mah\Week 13\Food_Waste_Time_Series_Streamlit"
```

Install dependency:

```cmd
pip install -r requirements.txt
```

Jalankan aplikasi:

```cmd
streamlit run app.py
```

Buka alamat lokal yang muncul, biasanya:

```text
http://localhost:8501
```

Biarkan terminal tetap terbuka selama aplikasi digunakan. Tekan `Ctrl+C` di terminal untuk menghentikan aplikasi.

## Deploy ke Streamlit Community Cloud

1. Buat repository baru di GitHub, misalnya `is389-time-series`.
2. Upload `app.py`, `requirements.txt`, dan `README.md` ke root repository.
3. Pastikan dataset tidak ikut diunggah jika belum dipastikan boleh dibagikan secara publik.
4. Buka https://share.streamlit.io dan login menggunakan GitHub.
5. Klik **Create app**.
6. Pilih repository, branch `main`, dan file utama `app.py`.
7. Klik **Deploy**.
8. Setelah aplikasi berjalan, salin URL berakhiran `streamlit.app` untuk laporan.

Panduan resmi: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Catatan metodologi penting

- Notebook/laporan IS389 menggunakan 15 observasi tanggal, dengan 12 observasi training dan 3 testing.
- Terdapat tanggal yang tidak muncul pada rangkaian data historis. Mode default mempertahankan observasi yang tersedia agar hasil perbandingan tetap sejalan dengan laporan. ARIMA pada mode ini memperlakukan setiap observasi sebagai satu langkah waktu; untuk forecasting harian operasional, data harian lengkap lebih baik.
- Opsi interpolasi tanggal yang hilang tersedia di sidebar, tetapi jika diaktifkan hasil evaluasi tidak lagi identik dengan angka laporan.
- Laporan menunjukkan nilai RMSE/MAPE yang hampir sama untuk Simple Average, SES, dan ARIMA (0,1,1). Karena itu ARIMA dipertahankan sebagai metode utama sesuai metodologi Process 3, bukan diklaim unggul mutlak.
- Tujuh hari forecast adalah estimasi penjualan, bukan kuantitas pembelian. Keputusan pembelian juga membutuhkan stok aktual, lead time, safety stock, dan sisa masa simpan.
- Hanya 15 observasi pada dataset contoh; hasil ini merupakan prototipe akademik, belum cukup untuk menyimpulkan ketahanan model pada semua kondisi operasional.
