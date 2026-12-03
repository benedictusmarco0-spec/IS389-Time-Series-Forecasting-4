import io
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import SimpleExpSmoothing

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="BigBasket | Time Series Forecasting",
    page_icon="📈",
    layout="wide"
)

# ------------------------------------------------------------
# IS389 reference series: daily means aggregated from the
# attached BigBasket dataset used in the project report.
# The missing date 17 June is intentionally preserved.
# ------------------------------------------------------------
SAMPLE_DATA = pd.DataFrame({
    "ArrivalDate": pd.to_datetime([
        "2025-06-12", "2025-06-13", "2025-06-14", "2025-06-15",
        "2025-06-16", "2025-06-18", "2025-06-19", "2025-06-20",
        "2025-06-21", "2025-06-22", "2025-06-23", "2025-06-24",
        "2025-06-25", "2025-06-26", "2025-06-27"
    ]),
    "AverageDailySale": [
        8.628421, 21.800000, 12.931522, 9.448101, 9.311111,
        15.231683, 13.664286, 12.143182, 12.933333, 18.017949,
        17.244231, 10.141304, 13.666667, 13.644681, 13.200000
    ],
    "TotalBatch": [95, 15, 92, 79, 108, 101, 98, 44, 27, 39, 52, 46, 93, 94, 17]
})

st.markdown("""
<style>
    .main-title {font-size: 2.0rem; font-weight: 750; margin-bottom: .15rem;}
    .sub-title {color: #64748b; margin-bottom: 1.2rem;}
    div[data-testid="stMetric"] {
        background: rgba(100, 116, 139, 0.07);
        border: 1px solid rgba(100, 116, 139, 0.18);
        padding: 12px 14px;
        border-radius: 12px;
    }
    .small-note {font-size: .88rem; color: #64748b;}
</style>
""", unsafe_allow_html=True)


def read_uploaded_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith((".xlsx", ".xls")):
        raw = pd.read_excel(uploaded_file)
    elif name.endswith(".csv"):
        raw = pd.read_csv(uploaded_file, sep=None, engine="python")
    else:
        raise ValueError("Format file harus Excel (.xlsx/.xls) atau CSV.")

    raw.columns = raw.columns.astype(str).str.strip()
    required = {"ArrivalDate", "DailySaleAvg"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(
            "Kolom wajib tidak ditemukan: " + ", ".join(sorted(missing))
        )

    raw["ArrivalDate"] = pd.to_datetime(raw["ArrivalDate"], errors="coerce")
    raw["DailySaleAvg"] = pd.to_numeric(raw["DailySaleAvg"], errors="coerce")
    clean = raw.dropna(subset=["ArrivalDate", "DailySaleAvg"]).copy()

    if clean.empty:
        raise ValueError("Tidak ada baris valid setelah pemeriksaan tanggal dan DailySaleAvg.")

    daily = (
        clean.groupby("ArrivalDate")
        .agg(
            AverageDailySale=("DailySaleAvg", "mean"),
            TotalBatch=("DailySaleAvg", "count")
        )
        .sort_index()
    )
    daily.index.name = "ArrivalDate"
    return raw, daily


def prepare_series(daily, fill_missing=False):
    series = daily["AverageDailySale"].astype(float).copy().sort_index()
    series.index = pd.to_datetime(series.index)

    if fill_missing:
        full_index = pd.date_range(series.index.min(), series.index.max(), freq="D")
        series = series.reindex(full_index)
        series.index.name = "ArrivalDate"
        series = series.interpolate(method="time").ffill().bfill()

    if len(series) < 8:
        raise ValueError(
            f"Minimal 8 observasi diperlukan. Data saat ini hanya {len(series)} observasi."
        )
    if not np.isfinite(series.to_numpy()).all():
        raise ValueError("Series masih memiliki nilai kosong atau tidak finite.")
    return series


def safe_mape(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = np.abs(actual) > 1e-12
    if not mask.any():
        return np.nan
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def build_and_evaluate(series):
    split_index = int(len(series) * 0.80)
    train = series.iloc[:split_index]
    test = series.iloc[split_index:]

    if len(train) < 5 or len(test) < 1:
        raise ValueError("Data tidak cukup untuk split 80:20 dan pemodelan.")

    actual = test.to_numpy(dtype=float)
    predictions = {}

    # 1. Simple Average
    predictions["Simple Average"] = np.repeat(
        float(train.mean()), len(test)
    )

    # 2. Simple Moving Average, window = 3, recursive multi-step forecast
    history = list(train.to_numpy(dtype=float))
    sma_predictions = []
    for _ in range(len(test)):
        next_value = float(np.mean(history[-3:]))
        sma_predictions.append(next_value)
        history.append(next_value)
    predictions["SMA (3)"] = np.asarray(sma_predictions)

    # 3. Simple Exponential Smoothing
    ses_model = SimpleExpSmoothing(
        train.to_numpy(dtype=float),
        initialization_method="estimated"
    ).fit(optimized=True)
    predictions["SES"] = np.asarray(
        ses_model.forecast(len(test)), dtype=float
    )

    # 4. ARIMA (0,1,1), the primary method in IS389 Process 3
    arima_test_model = ARIMA(
        train.to_numpy(dtype=float),
        order=(0, 1, 1)
    ).fit()
    predictions["ARIMA (0,1,1)"] = np.asarray(
        arima_test_model.forecast(steps=len(test)), dtype=float
    )

    metric_rows = []
    for name, pred in predictions.items():
        metric_rows.append({
            "Model": name,
            "MAE": mean_absolute_error(actual, pred),
            "RMSE": np.sqrt(mean_squared_error(actual, pred)),
            "MAPE (%)": safe_mape(actual, pred)
        })

    metrics = pd.DataFrame(metric_rows).sort_values(
        "RMSE", ascending=True
    ).reset_index(drop=True)

    forecast_test = pd.DataFrame({
        "Actual": actual,
        **predictions
    }, index=test.index)
    forecast_test.index.name = "ArrivalDate"

    return train, test, predictions, metrics, forecast_test


def forecast_arima_7_days(series, horizon=7):
    model = ARIMA(
        series.to_numpy(dtype=float),
        order=(0, 1, 1)
    ).fit()

    forecast_result = model.get_forecast(steps=horizon)
    predicted = np.asarray(forecast_result.predicted_mean, dtype=float)
    confidence = np.asarray(forecast_result.conf_int(), dtype=float)

    future_dates = pd.date_range(
        start=series.index[-1] + pd.Timedelta(days=1),
        periods=horizon,
        freq="D"
    )

    future = pd.DataFrame({
        "Date": future_dates,
        "Forecast_DailySaleAvg": np.maximum(predicted, 0),
        "Lower_95": np.maximum(confidence[:, 0], 0),
        "Upper_95": np.maximum(confidence[:, 1], 0)
    })
    return model, future


def make_excel_export(daily, metrics, test_forecast, future, train, test):
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        daily.to_excel(writer, sheet_name="Daily_Aggregation")
        metrics.to_excel(writer, sheet_name="Model_Evaluation", index=False)
        test_forecast.to_excel(writer, sheet_name="Test_Forecast")
        future.to_excel(writer, sheet_name="Forecast_7_Days", index=False)
        split_info = pd.DataFrame({
            "Dataset": ["Training", "Testing"],
            "Observations": [len(train), len(test)],
            "Start_Date": [train.index.min(), test.index.min()],
            "End_Date": [train.index.max(), test.index.max()]
        })
        split_info.to_excel(writer, sheet_name="Split_Info", index=False)
    buffer.seek(0)
    return buffer.getvalue()


# ------------------------------ Sidebar ------------------------------
st.sidebar.title("⚙️ Pengaturan Data")
data_source = st.sidebar.radio(
    "Sumber data",
    ["Contoh data IS389", "Upload dataset sendiri"],
    index=0
)

uploaded_file = None
raw_data = None
if data_source == "Upload dataset sendiri":
    uploaded_file = st.sidebar.file_uploader(
        "Upload Excel atau CSV",
        type=["xlsx", "xls", "csv"],
        help="File harus memiliki kolom ArrivalDate dan DailySaleAvg."
    )

fill_missing = st.sidebar.checkbox(
    "Interpolasi tanggal kalender yang hilang",
    value=False,
    help=(
        "Jika dicentang, tanggal yang tidak ada akan ditambahkan dan "
        "nilai DailySaleAvg diinterpolasi berdasarkan waktu. Hasil evaluasi "
        "akan berbeda dari angka laporan IS389."
    )
)

st.sidebar.markdown("---")
st.sidebar.caption("Model utama: ARIMA (0,1,1)")
st.sidebar.caption("Target: AverageDailySale / DailySaleAvg")
st.sidebar.caption("Train-test split: chronological 80:20")
st.sidebar.caption("Forecast horizon: 7 hari")

# ------------------------------ Load data ------------------------------
st.markdown('<div class="main-title">📈 BigBasket Time Series Forecasting</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">IS389 • Forecasting DailySaleAvg untuk mendukung perencanaan persediaan</div>',
    unsafe_allow_html=True
)

try:
    if data_source == "Contoh data IS389":
        daily_data = SAMPLE_DATA.set_index("ArrivalDate").copy()
        daily_data.index.name = "ArrivalDate"
        raw_data = None
        source_label = "Contoh data agregasi IS389"
    else:
        if uploaded_file is None:
            st.info(
                "Silakan upload dataset Excel/CSV dari sidebar. "
                "Kolom wajib: ArrivalDate dan DailySaleAvg."
            )
            st.stop()
        raw_data, daily_data = read_uploaded_file(uploaded_file)
        source_label = uploaded_file.name

    series = prepare_series(daily_data, fill_missing=fill_missing)
    train, test, predictions, metrics, test_forecast = build_and_evaluate(series)
    arima_model, future = forecast_arima_7_days(series, horizon=7)

except Exception as exc:
    st.error(f"Data atau proses forecasting belum dapat dijalankan: {exc}")
    st.stop()

missing_days = pd.date_range(series.index.min(), series.index.max(), freq="D").difference(series.index)
if len(missing_days) > 0 and not fill_missing:
    st.warning(
        f"Ditemukan {len(missing_days)} tanggal kalender tanpa observasi "
        f"di antara {series.index.min().date()} dan {series.index.max().date()}. "
        "Mode default mempertahankan observasi yang tersedia agar sesuai laporan IS389. "
        "Untuk forecasting operasional harian, pastikan data harian lengkap atau "
        "aktifkan interpolasi dengan memahami bahwa hasilnya tidak lagi identik dengan laporan."
    )

# ------------------------------ KPIs ------------------------------
best_report_row = metrics.loc[metrics["Model"] == "ARIMA (0,1,1)"].iloc[0]
total_forecast_sales = float(future["Forecast_DailySaleAvg"].sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Observasi Time Series", f"{len(series)}")
k2.metric("Rata-rata penjualan", f"{series.mean():.2f} unit/hari")
k3.metric("ARIMA RMSE", f"{best_report_row['RMSE']:.4f}")
k4.metric("Forecast 7 hari", f"{total_forecast_sales:.2f} unit*")

st.caption(
    f"Sumber data: {source_label} • "
    f"Periode: {series.index.min().date()} s.d. {series.index.max().date()} • "
    "*Jumlah forecast harian, bukan rekomendasi kuantitas pembelian."
)

tab_overview, tab_evaluation, tab_forecast, tab_data = st.tabs([
    "📊 Overview",
    "🧪 Evaluasi Model",
    "🔮 Forecast 7 Hari",
    "📁 Data & Export"
])

# ------------------------------ Overview ------------------------------
with tab_overview:
    st.subheader("Tren Rata-rata Penjualan Harian")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(series.index, series.values, marker="o", linewidth=2, label="Average Daily Sale")
    ax.axvline(test.index[0], linestyle="--", alpha=0.8, label="Awal Testing")
    ax.set_xlabel("Arrival Date")
    ax.set_ylabel("Average Daily Sale (unit/hari)")
    ax.set_title("DailySaleAvg berdasarkan ArrivalDate")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    left, right = st.columns(2)
    with left:
        st.markdown("**Pembagian Chronological 80:20**")
        split_table = pd.DataFrame({
            "Kelompok": ["Training", "Testing"],
            "Jumlah Observasi": [len(train), len(test)],
            "Tanggal Awal": [train.index.min().date(), test.index.min().date()],
            "Tanggal Akhir": [train.index.max().date(), test.index.max().date()]
        })
        st.dataframe(split_table, use_container_width=True, hide_index=True)
    with right:
        st.markdown("**Interpretasi bisnis**")
        st.write(
            "Forecast DailySaleAvg dapat membantu memperkirakan kecepatan "
            "penjualan pada periode berikutnya. Hasil ini dapat menjadi salah "
            "satu masukan untuk perencanaan stok, tetapi belum cukup untuk "
            "menentukan jumlah pembelian tanpa data stok saat ini, lead time, "
            "safety stock, dan sisa masa simpan."
        )

# ------------------------------ Evaluation ------------------------------
with tab_evaluation:
    st.subheader("Perbandingan Model Forecasting")
    st.dataframe(
        metrics.style.format({
            "MAE": "{:.4f}",
            "RMSE": "{:.4f}",
            "MAPE (%)": "{:.4f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(metrics["Model"], metrics["RMSE"])
    axes[0].set_title("Perbandingan RMSE")
    axes[0].set_ylabel("RMSE")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(axis="y", alpha=0.2)

    axes[1].bar(metrics["Model"], metrics["MAPE (%)"])
    axes[1].set_title("Perbandingan MAPE")
    axes[1].set_ylabel("MAPE (%)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(axis="y", alpha=0.2)

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("**Actual vs Forecast pada data testing**")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(test.index, test.values, marker="o", linewidth=2, label="Actual")
    ax.plot(test.index, predictions["ARIMA (0,1,1)"], marker="s", linestyle="--",
            linewidth=2, label="ARIMA (0,1,1)")
    ax.set_xlabel("Date")
    ax.set_ylabel("DailySaleAvg")
    ax.set_title("Actual vs Forecast — ARIMA (0,1,1)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("**Rincian prediksi pada periode testing**")
    st.dataframe(test_forecast.round(4), use_container_width=True)

    arima_row = metrics.loc[metrics["Model"] == "ARIMA (0,1,1)"].iloc[0]
    st.info(
        f"ARIMA (0,1,1) menghasilkan RMSE {arima_row['RMSE']:.4f} "
        f"dan MAPE {arima_row['MAPE (%)']:.4f}% pada holdout yang dipakai. "
        "Model ini ditampilkan sebagai model utama sesuai Process 3 IS389. "
        "Jika model lain memiliki error yang sedikit lebih kecil pada data baru, "
        "perbedaan itu harus dilaporkan, bukan disembunyikan."
    )

    st.markdown("**Interpretasi fit model**")
    st.write(
        "Evaluasi forecasting menggunakan error pada data testing, bukan accuracy. "
        "Nilai error yang kecil menunjukkan prediksi dekat dengan nilai aktual pada "
        "periode uji. Namun, jumlah observasi dan periode testing yang pendek tidak "
        "cukup untuk menyimpulkan secara kuat bahwa model sudah good fit atau bebas "
        "dari overfitting. Untuk kesimpulan yang lebih kuat diperlukan lebih banyak "
        "periode historis, rolling-origin validation, dan pemeriksaan residual."
    )

# ------------------------------ Future forecast ------------------------------
with tab_forecast:
    st.subheader("Peramalan 7 Hari ke Depan")
    st.markdown(
        "Model yang digunakan: **ARIMA (0,1,1)**, mengikuti Process 3 laporan IS389."
    )

    st.dataframe(
        future.style.format({
            "Forecast_DailySaleAvg": "{:.4f}",
            "Lower_95": "{:.4f}",
            "Upper_95": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(series.index, series.values, marker="o", linewidth=2, label="Historical")
    ax.plot(
        future["Date"], future["Forecast_DailySaleAvg"],
        marker="s", linestyle="--", linewidth=2, label="ARIMA Forecast"
    )
    ax.fill_between(
        future["Date"],
        future["Lower_95"],
        future["Upper_95"],
        alpha=0.18,
        label="95% Confidence Interval"
    )
    ax.axvline(series.index[-1], linestyle=":", color="gray", label="Forecast Start")
    ax.set_title("7-Day DailySaleAvg Forecast — ARIMA (0,1,1)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Forecast DailySaleAvg (unit/hari)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.metric("Total estimasi penjualan 7 hari", f"{total_forecast_sales:.2f} unit")
    st.caption(
        "Total ini adalah penjumlahan nilai forecast DailySaleAvg selama tujuh hari. "
        "Angka tersebut bukan rekomendasi pembelian langsung."
    )

    st.warning(
        "Untuk keputusan pengadaan, gabungkan forecast dengan stok aktual, "
        "lead time pemasok, safety stock, dan DaysUntilExpiry. Forecast penjualan "
        "sendiri tidak mengetahui stok atau masa kedaluwarsa produk."
    )

# ------------------------------ Data & export ------------------------------
with tab_data:
    st.subheader("Data Time Series yang Digunakan")
    st.dataframe(
        daily_data.reset_index().rename(columns={"AverageDailySale": "DailySaleAvg"}),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("**Hasil agregasi:** rata-rata `DailySaleAvg` dikelompokkan berdasarkan `ArrivalDate`.")
    st.markdown("**Kolom wajib untuk upload:** `ArrivalDate` dan `DailySaleAvg`.")

    export_bytes = make_excel_export(
        daily_data, metrics, test_forecast, future, train, test
    )
    st.download_button(
        label="⬇️ Download seluruh hasil sebagai Excel",
        data=export_bytes,
        file_name="IS389_Time_Series_Forecasting_Results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )

    st.download_button(
        label="⬇️ Download data agregasi sebagai CSV",
        data=daily_data.reset_index().to_csv(index=False).encode("utf-8"),
        file_name="IS389_Daily_Sales_Aggregation.csv",
        mime="text/csv",
        use_container_width=True
    )

st.markdown("---")
st.caption(
    "IS389 • Time Series Forecasting • ARIMA (0,1,1) • "
    "Prototype for academic evaluation — not an autonomous procurement system."
)
