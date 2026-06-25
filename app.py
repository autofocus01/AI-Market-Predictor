import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# =====================================================================
# CONFIGURASI HALAMAN WEB
# =====================================================================
st.set_page_config(
    page_title="AI Market Predictor Pro", page_icon="🔮", layout="wide"
)

st.title("🔮 AI Market Predictor + Live NLP Sentiment")
st.markdown(
    "Gabungan kekuatan **Machine Learning (Analisis Teknikal)** dan **Natural Language Processing (Sentimen Berita)**."
)
st.write("---")

# =====================================================================
# SIDEBAR UNTUK INPUT PENGGUNA
# =====================================================================
st.sidebar.header("⚙️ Pengaturan AI & Data")
ticker_pilihan = st.sidebar.selectbox(
    "Pilih Saham Teknologi:", ("AAPL", "NVDA", "MSFT", "TSLA", "GOOG")
)
max_depth_user = st.sidebar.slider(
    "Kedalaman Berpikir AI (Max Depth):", min_value=2, max_value=10, value=5
)


@st.cache_data
def ambil_data(ticker):
    data_tech = yf.download(ticker, start="2020-01-01", progress=False)
    data_market = yf.download("^GSPC", start="2020-01-01", progress=False)
    df = pd.DataFrame(
        {
            "Tech_Close": data_tech["Close"].squeeze(),
            "Market_Close": data_market["Close"].squeeze(),
        }
    ).dropna()
    return df


# =====================================================================
# ENGINE 1: MACHINE LEARNING + SENTUHAN UX LOADING
# =====================================================================
# Peningkatan UX 1: Membungkus kalkulasi berat dengan animasi loading spinner
with st.spinner(
    f"🔄 Sedang mengunduh data pasar terbaru dan melatih otak AI untuk {ticker_pilihan}..."
):
    df = ambil_data(ticker_pilihan)

    # Feature Engineering
    df["Market_Return"] = df["Market_Close"].pct_change()
    change = df["Tech_Close"].diff()
    gain = change.mask(change < 0, 0)
    loss = -change.mask(change > 0, 0)
    df["RSI"] = 100 - (
        100 / (1 + (gain.rolling(14).mean() / loss.rolling(14).mean()))
    )
    ema12 = df["Tech_Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Tech_Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["Signal_Line"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["Signal_Line"]
    df["Target"] = (df["Tech_Close"].shift(-1) > df["Tech_Close"]).astype(int)
    df = df.dropna()

    X = df[["Market_Return", "RSI", "MACD", "MACD_Hist"]]
    y = df["Target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=False
    )

    model = RandomForestClassifier(
        n_estimators=200, max_depth=max_depth_user, random_state=42
    )
    model.fit(X_train, y_train)
    akurasi = accuracy_score(y_test, model.predict(X_test))
    prediksi_besok = model.predict(X.iloc[[-1]])[0]

# =====================================================================
# ENGINE 2: NLP SENTIMENT ANALYZER (ANTI-BUG)
# =====================================================================


def hitung_sentimen_teks(teks):
    kata_positif = [
        "growth",
        "surge",
        "profit",
        "beats",
        "buy",
        "bullish",
        "success",
        "upgrade",
        "high",
        "ai",
        "innovative",
    ]
    kata_negatif = [
        "drop",
        "loss",
        "misses",
        "sell",
        "bearish",
        "fail",
        "downgrade",
        "low",
        "investigation",
        "risk",
        "slump",
    ]
    skor = 0
    teks_lower = teks.lower()
    for kata in kata_positif:
        if kata in teks_lower:
            skor += 1
    for kata in kata_negatif:
        if kata in teks_lower:
            skor -= 1
    if skor > 0:
        return "POSITIF", "🟢"
    elif skor < 0:
        return "NEGATIF", "🔴"
    return "NETRAL", "⚪"


berita_saham = yf.Ticker(ticker_pilihan).news
total_skor_sentimen = 0
list_berita_diproses = []

if berita_saham:
    for item in berita_saham[:5]:
        # Sistem Fallback multi-key untuk mencegah judul kosong akibat update API Yahoo
        judul = item.get("title", item.get("headline", ""))
        if not judul and "summary" in item:
            judul = item["summary"][:50] + "..."
        if not judul:
            judul = f"Berita pasar terbaru terkait emiten {ticker_pilihan}"

        sentimen, emoji = hitung_sentimen_teks(judul)
        list_berita_diproses.append(
            {"judul": judul, "sentimen": sentimen, "emoji": emoji}
        )
        if sentimen == "POSITIF":
            total_skor_sentimen += 1
        elif sentimen == "NEGATIF":
            total_skor_sentimen -= 1

    if total_skor_sentimen > 0:
        kesimpulan_sentimen = "SANGAT OPTIMIS (BULLISH)"
        warna_sentimen = "green"
    elif total_skor_sentimen < 0:
        kesimpulan_sentimen = "SANGAT KHAWATIR (BEARISH)"
        warna_sentimen = "red"
    else:
        kesimpulan_sentimen = "STABIL / NETRAL"
        warna_sentimen = "orange"
else:
    kesimpulan_sentimen = "TIDAK ADA DATA BERITA"
    warna_sentimen = "grey"

# =====================================================================
# METRIK UNTUK HARGA REAL-TIME (DELTA)
# =====================================================================
harga_terakhir = df["Tech_Close"].iloc[-1]
harga_sebelumnya = df["Tech_Close"].iloc[-2]
perubahan_harga = harga_terakhir - harga_sebelumnya
persen_perubahan = (perubahan_harga / harga_sebelumnya) * 100

# =====================================================================
# TAMPILAN DASHBOARD UTAMA (3 KOLOM PREMIUM)
# =====================================================================
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label=f"🎯 Akurasi Otak AI ({ticker_pilihan})",
        value=f"{akurasi * 100:.2f}%",
    )
    st.caption("Tingkat akurasi model Random Forest pada data uji.")

with col2:
    # Peningkatan UX 2: Menampilkan harga saham live dengan warna indikator dinamis
    st.metric(
        label=f"💵 Harga Penutupan Terakhir",
        value=f"${harga_terakhir:,.2f}",
        delta=f"{perubahan_harga:+,.2f} ({persen_perubahan:+.2f}%)",
    )
    st.caption("Harga penutupan resmi pada sesi bursa terakhir.")

with col3:
    if prediksi_besok == 1:
        st.success("🔮 PREDIKSI BESOK: BULLISH (NAIK)")
    else:
        st.error("🔮 PREDIKSI BESOK: BEARISH (TURUN)")
    st.caption("Arah pergerakan target AI untuk hari bursa berikutnya.")

st.write("---")

# Layout Kolom Baru untuk Berita vs Kesimpulan Strategis
kolom_kiri, kolom_kanan = st.columns(2)

with kolom_kiri:
    st.subheader("📰 Pemindaian Berita Terkini (NLP)")
    st.markdown(
        f"Psikologi Pasar Saat Ini: :[{kesimpulan_sentimen}]({warna_sentimen})"
    )
    with st.expander("Buka Ringkasan Judul Berita yang Di-scan"):
        for b in list_berita_diproses:
            st.write(f"{b['emoji']} **[{b['sentimen']}]** - {b['judul']}")

with kolom_kanan:
    st.subheader("💡 Kesimpulan Strategis Kombinasi AI")
    if (prediksi_besok == 1 and total_skor_sentimen > 0) or (
        prediksi_besok == 0 and total_skor_sentimen < 0
    ):
        st.info(
            "✅ **Sinyal Kuat:** Analisis Angka (ML) dan Analisis Berita (NLP) berjalan **selaras**. Tingkat akurasi keputusan lebih tinggi."
        )
    else:
        st.warning(
            "⚠️ **Sinyal Bertabrakan:** Analisis Angka dan Sentimen Berita **tidak sejalan**. Pasar mungkin sedang mengalami ketidakpastian tinggi (Konsolidasi)."
        )

st.write("---")

# Grafik Tren Interaktif di bagian paling bawah
st.subheader(f"📈 Grafik Historis Pergerakan Harga {ticker_pilihan}")
fig_price = go.Figure(
    data=[
        go.Scatter(
            x=df.index, y=df["Tech_Close"], mode="lines", name="Harga Saham"
        )
    ]
)
fig_price.update_layout(template="plotly_dark", height=350)
st.plotly_chart(fig_price, use_container_width=True)