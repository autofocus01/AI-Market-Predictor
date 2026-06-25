# =====================================================================
# PROYEK PORTOFOLIO: AI-BASED STOCK DIRECTION PREDICTOR (SEKTOR TEKNOLOGI)
# Kreator: [Nama Kamu]
# Deskripsi: Memprediksi arah pergerakan saham menggunakan Random Forest
#            dengan indikator makroekonomi dan teknikal (RSI & MACD).
# =====================================================================

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

print("🚀 Memulai Sistem AI Market Predictor...\n")

# =====================================================================
# CONFIGURATION (Bisa kamu ganti sesuka hati)
# =====================================================================
# Kamu bisa ganti dengan AAPL (Apple), MSFT (Microsoft), atau TSLA (Tesla)
SAHAM_TARGET = "AAPL"
PASAR_GLOBAL = "^GSPC"  # S&P 500 sebagai perwakilan kondisi dunia
TANGGAL_MULAI = "2020-01-01"

# =====================================================================
# 1. DATA ACQUISITION & PROCESSING
# =====================================================================
print(
    f"📥 Mengunduh data historis untuk {SAHAM_TARGET} dan {PASAR_GLOBAL}..."
)
data_tech = yf.download(SAHAM_TARGET, start=TANGGAL_MULAI, progress=False)
data_market = yf.download(PASAR_GLOBAL, start=TANGGAL_MULAI, progress=False)

df = pd.DataFrame(
    {
        "Tech_Close": data_tech["Close"].squeeze(),
        "Market_Close": data_market["Close"].squeeze(),
    }
).dropna()

# =====================================================================
# 2. FEATURE ENGINEERING (PEMBUATAN INDIKATOR)
# =====================================================================
# Indikator Makro: Return Harian Pasar Global
df["Market_Return"] = df["Market_Close"].pct_change()

# Indikator Teknikal 1: RSI (Relative Strength Index)
change = df["Tech_Close"].diff()
gain = change.mask(change < 0, 0)
loss = -change.mask(change > 0, 0)
avg_gain = gain.rolling(window=14).mean()
avg_loss = loss.rolling(window=14).mean()
rs = avg_gain / avg_loss
df["RSI"] = 100 - (100 / (1 + rs))

# Indikator Teknikal 2: MACD
ema12 = df["Tech_Close"].ewm(span=12, adjust=False).mean()
ema26 = df["Tech_Close"].ewm(span=26, adjust=False).mean()
df["MACD"] = ema12 - ema26
df["Signal_Line"] = df["MACD"].ewm(span=9, adjust=False).mean()
df["MACD_Hist"] = df["MACD"] - df["Signal_Line"]

# Target: 1 jika besok NAIK, 0 jika besok TURUN
df["Target"] = (df["Tech_Close"].shift(-1) > df["Tech_Close"]).astype(int)
df = df.dropna()

# Memisahkan Fitur dan Target
Fitur_Nama = ["Market_Return", "RSI", "MACD", "MACD_Hist"]
X = df[Fitur_Nama]
y = df["Target"]

# Split Data (80% Training, 20% Testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False
)

# =====================================================================
# 3. MODEL TRAINING (HYPERPARAMETER TUNED)
# =====================================================================
print("🤖 Melatih model AI dengan batasan anti-overfitting...")
model = RandomForestClassifier(
    n_estimators=200, max_depth=5, min_samples_leaf=5, random_state=42
)
model.fit(X_train, y_train)

# =====================================================================
# 4. EVALUATION & METRICS
# =====================================================================
y_pred = model.predict(X_test)
akurasi = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print(f"📊 LAPORAN PERFORMA AI (SAHAM: {SAHAM_TARGET})")
print("=" * 50)
print(f"Akurasi Model: {akurasi * 100:.2f}%")
print("\nDetail Metrik Klasifikasi:")
print(classification_report(y_test, y_pred, target_names=["Turun", "Naik"]))

# Prediksi Hari Esok
kondisi_terakhir = X.iloc[[-1]]
prediksi_besok = model.predict(kondisi_terakhir)[0]
status = "NAIK (Bullish)" if prediksi_besok == 1 else "TURUN (Bearish)"
print(f"🔮 Prediksi Arah Selanjutnya: {status}")
print("=" * 50)

# =====================================================================
# 5. VISUALIZATION (Untuk Nilai Plus Portofolio)
# =====================================================================
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 5))
sns.barplot(
    x=importances[indices], y=[Fitur_Nama[i] for i in indices], palette="viridis"
)
plt.title(f"Indikator Paling Berpengaruh pada AI ({SAHAM_TARGET})")
plt.xlabel("Tingkat Kepentingan (Importance Score)")
plt.ylabel("Nama Indikator")
plt.grid(axis="x", linestyle="--", alpha=0.7)
plt.show()