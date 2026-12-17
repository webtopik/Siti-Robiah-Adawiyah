import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ===== ISI IDENTITASMU DI SINI =====
NAMA = "Nama Kamu"
NIM = "NIM Kamu"
KELAS = "Kode Kelas"
KELOMPOK = "Nama/Nomor Kelompok"
# ===================================

WARNA = ["#B83B5E", "#2A7F7F"]  # ganas, jinak
LABEL = ["Malignant (ganas)", "Benign (jinak)"]

st.set_page_config(page_title="Klasifikasi Kanker Payudara", page_icon="🎗️", layout="wide")


@st.cache_data
def load_data():
    raw = load_breast_cancer(as_frame=True)
    return raw.frame.rename(columns={"target": "diagnosis"})


@st.cache_resource
def train_model(df):
    X, y = df.drop(columns="diagnosis"), df["diagnosis"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler().fit(X_train)  # fit hanya di data latih (tanpa data leakage)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(scaler.transform(X_train), y_train)
    return model, scaler, X_train, X_test, y_test, model.predict(scaler.transform(X_test))


df = load_data()
X = df.drop(columns="diagnosis")
y = df["diagnosis"]
model, scaler, X_train, X_test, y_test, y_pred = train_model(df)

st.sidebar.title("🎗️ Breast Cancer ML")
menu = st.sidebar.radio("Menu", ["Beranda & Dataset", "EDA", "Preprocessing & Model",
                                 "Evaluasi", "Prediksi"])
st.sidebar.caption(f"{NAMA}  \n{NIM}  \n{KELAS}  \n{KELOMPOK}")

if menu == "Beranda & Dataset":
    st.title("Klasifikasi Kanker Payudara")
    st.write("Breast Cancer Wisconsin (Diagnostic): memprediksi apakah tumor ganas atau jinak "
             "dari 30 ukuran inti sel, menggunakan Random Forest.")
    a, b, c = st.columns(3)
    a.metric("Jumlah data", len(df))
    b.metric("Jumlah fitur", X.shape[1])
    c.metric("Jumlah kelas", y.nunique())
    st.subheader("Cuplikan data")
    st.caption("Kolom diagnosis: 0 = malignant, 1 = benign. Sumber: sklearn (salinan dataset UCI).")
    st.dataframe(df.head(20))
    st.download_button("Unduh dataset (CSV)", df.to_csv(index=False), "breast_cancer.csv")

elif menu == "EDA":
    st.title("Exploratory Data Analysis")
    t1, t2, t3, t4, t5 = st.tabs(["Kualitas data", "Statistik", "Distribusi", "Korelasi", "Outlier"])
    with t1:
        a, b = st.columns(2)
        a.metric("Missing values", int(df.isna().sum().sum()))
        b.metric("Data duplikat", int(df.duplicated().sum()))
        st.dataframe(df.dtypes.astype(str).rename("Tipe data"))
    with t2:
        st.dataframe(X.describe().T.round(3))
    with t3:
        jumlah = y.value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar_label(ax.bar(LABEL, jumlah.values, color=WARNA))
        ax.set_title("Distribusi target")
        st.pyplot(fig)
        st.write(f"Imbalance ratio {jumlah[1] / jumlah[0]:.2f} : 1, sehingga split memakai stratify.")
        fitur = st.selectbox("Lihat sebaran fitur", X.columns)
        fig, ax = plt.subplots(figsize=(8, 3))
        bins = np.histogram_bin_edges(X[fitur], bins=30)
        for k in (0, 1):
            ax.hist(X.loc[y == k, fitur], bins=bins, alpha=0.65, color=WARNA[k], label=LABEL[k])
        ax.legend()
        ax.set_xlabel(fitur)
        st.pyplot(fig)
        skew = X.skew().sort_values(ascending=False)
        st.write(f"Ada **{int((skew.abs() > 1).sum())} fitur** dengan |skewness| > 1.")
        st.dataframe(skew.round(2).rename("Skewness"))
    with t4:
        corr = X.corr()
        fig, ax = plt.subplots(figsize=(11, 9))
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(30), corr.columns, rotation=90, fontsize=7)
        ax.set_yticks(range(30), corr.columns, fontsize=7)
        fig.colorbar(im)
        st.pyplot(fig)
        atas = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
        kuat = atas[atas.abs() >= 0.9].sort_values(ascending=False)
        st.write(f"**{len(kuat)} pasangan fitur** memiliki |r| ≥ 0,90 (multikolinearitas).")
        st.dataframe(kuat.round(3).rename("r").reset_index())
        st.subheader("10 korelasi terkuat terhadap target")
        st.bar_chart(X.corrwith(y).abs().nlargest(10), horizontal=True)
    with t5:
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        iqr = q3 - q1
        out = ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).sum()
        st.write(f"Metode IQR: **{int(out.sum())} sel** outlier pada **{int((out > 0).sum())} fitur**. "
                 "Outlier dipertahankan karena bisa menjadi sinyal penting diagnosis.")
        st.bar_chart(out.sort_values(ascending=False))

elif menu == "Preprocessing & Model":
    st.title("Preprocessing & Model")
    st.markdown("""
1. Memisahkan fitur (X) dan target diagnosis (y).
2. Membagi data 80:20 dengan `stratify=y` dan `random_state=42`.
3. `StandardScaler` di-*fit* pada data latih saja, lalu dipakai untuk data uji.
4. Melatih `RandomForestClassifier(n_estimators=100, random_state=42)`.
""")
    a, b = st.columns(2)
    a.metric("Data latih", len(X_train))
    b.metric("Data uji", len(X_test))
    st.subheader("Contoh data latih setelah scaling")
    st.dataframe(pd.DataFrame(scaler.transform(X_train.head()), columns=X.columns).round(3))

elif menu == "Evaluasi":
    st.title("Evaluasi Model")
    kolom = st.columns(4)
    for k, (nama, fungsi) in zip(kolom, [("Accuracy", accuracy_score), ("Precision", precision_score),
                                         ("Recall", recall_score), ("F1-score", f1_score)]):
        k.metric(nama, f"{fungsi(y_test, y_pred):.2%}")
    st.caption("Precision, recall, dan F1 di atas dihitung untuk kelas benign (label 1).")
    cm = confusion_matrix(y_test, y_pred)
    st.subheader("Confusion matrix")
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Malignant", "Benign"])
    ax.set_yticks([0, 1], ["Malignant", "Benign"])
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=18,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    st.pyplot(fig, width="content")
    st.write(f"Recall kelas malignant: **{cm[0, 0] / cm[0].sum():.2%}** "
             f"({cm[0, 1]} kasus ganas terprediksi jinak).")
    st.subheader("Classification report")
    rep = classification_report(y_test, y_pred, target_names=["malignant", "benign"], output_dict=True)
    st.dataframe(pd.DataFrame(rep).T.round(2))
    st.subheader("10 feature importance teratas")
    st.bar_chart(pd.Series(model.feature_importances_, index=X.columns).nlargest(10), horizontal=True)

else:
    st.title("Prediksi Diagnosis")
    st.warning("Hanya untuk pembelajaran, bukan alat diagnosis medis.")
    contoh = st.selectbox("Isi awal dari data uji", ["Contoh kasus jinak", "Contoh kasus ganas"])
    kelas = 1 if "jinak" in contoh else 0
    awal = X_test[y_test == kelas].iloc[0]
    st.caption("Ubah nilai bila perlu, lalu klik Prediksi.")
    nilai = {}
    for tab, grup in zip(st.tabs(["Mean", "Error", "Worst"]), range(3)):
        kolom = tab.columns(2)
        for i, f in enumerate(X.columns[grup * 10:(grup + 1) * 10]):
            nilai[f] = kolom[i % 2].number_input(f, min_value=0.0, value=float(awal[f]),
                                                 format="%.5f", key=f"{contoh}-{f}")
    if st.button("Prediksi", type="primary"):
        data = scaler.transform(pd.DataFrame([nilai])[X.columns])
        proba = model.predict_proba(data)[0]
        hasil = int(model.predict(data)[0])
        tampil = st.error if hasil == 0 else st.success
        tampil(f"Hasil: {LABEL[hasil]}, probabilitas {proba[hasil]:.1%}")
