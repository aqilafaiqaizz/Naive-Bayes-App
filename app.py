import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, label_binarize
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report, roc_curve, auc,
)

st.set_page_config(page_title="Naive Bayes Studio", page_icon="🧠", layout="wide")

# ---------- Styling ----------
st.markdown(
    """
    <style>
    .hero {
        padding: 1.6rem 2rem; border-radius: 18px; margin-bottom: 1.2rem;
        background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
        color: white;
    }
    .hero h1 {margin: 0; font-size: 2.1rem; color: white;}
    .hero p {margin: .3rem 0 0 0; opacity: .9;}
    div[data-testid="stMetric"] {
        background: rgba(124, 58, 237, 0.08);
        border: 1px solid rgba(124, 58, 237, 0.25);
        padding: 14px 18px; border-radius: 14px;
    }
    .result-card {
        padding: 1.2rem 1.5rem; border-radius: 16px; text-align: center;
        background: linear-gradient(120deg, #059669, #10b981); color: white;
    }
    .result-card h2 {margin: 0; color: white;}
    </style>
    <div class="hero">
        <h1>🧠 Naive Bayes Studio</h1>
        <p>Upload data, latih model, evaluasi, dan coba prediksi secara interaktif.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Pengaturan")
    sumber = st.radio("Sumber data", ["Data contoh (Iris)", "Upload CSV"])
    jenis = st.selectbox("Jenis Naive Bayes", ["Gaussian", "Multinomial", "Bernoulli"])
    test_size = st.slider("Proporsi data test", 0.1, 0.5, 0.2, 0.05)
    seed = st.number_input("Random state", 0, 9999, 42)
    st.caption(
        "Gaussian: fitur numerik kontinu. Multinomial/Bernoulli: fitur diskalakan "
        "ke 0–1 otomatis."
    )

# ---------- Load data ----------
if sumber == "Data contoh (Iris)":
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["species"] = iris.target.map(dict(enumerate(iris.target_names)))
    df = df.drop(columns="target")
else:
    file = st.file_uploader("Upload file CSV", type="csv")
    if not file:
        st.info("Upload file CSV dulu, atau pilih **Data contoh (Iris)** di sidebar.")
        st.stop()
    df = pd.read_csv(file).dropna().reset_index(drop=True)

c1, c2 = st.columns(2)
target = c1.selectbox("🎯 Variabel target", df.columns, index=len(df.columns) - 1)
pilihan = [c for c in df.columns if c != target]
fitur = c2.multiselect("📊 Fitur", pilihan, default=pilihan)

if df[target].nunique() > 20:
    st.error("Target punya terlalu banyak kategori. Pilih variabel kategorik sebagai target.")
    st.stop()
if not fitur:
    st.warning("Pilih minimal satu fitur.")
    st.stop()

# ---------- Train ----------
X = pd.get_dummies(df[fitur], drop_first=True).astype(float)
y = df[target].astype(str)
stratify = y if y.value_counts().min() >= 2 else None
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=test_size, random_state=int(seed), stratify=stratify
)

if jenis == "Gaussian":
    model = GaussianNB()
elif jenis == "Multinomial":
    model = make_pipeline(MinMaxScaler(), MultinomialNB())
else:
    model = make_pipeline(MinMaxScaler(), BernoulliNB(binarize=0.5))

model.fit(Xtr, ytr)
pred = model.predict(Xte)
proba = model.predict_proba(Xte)
kelas = list(model.classes_)

tab1, tab2, tab3 = st.tabs(["📁 Data", "📈 Evaluasi", "🔮 Prediksi"])

# ---------- Tab Data ----------
with tab1:
    a, b, c = st.columns(3)
    a.metric("Jumlah baris", f"{len(df):,}")
    b.metric("Jumlah fitur", len(fitur))
    c.metric("Jumlah kelas", len(kelas))
    st.dataframe(df.head(10), use_container_width=True)

    l, r = st.columns(2)
    dist = y.value_counts().reset_index()
    dist.columns = [target, "jumlah"]
    l.plotly_chart(
        px.pie(dist, names=target, values="jumlah", hole=0.45, title="Distribusi kelas"),
        use_container_width=True,
    )
    num_cols = [f for f in fitur if pd.api.types.is_numeric_dtype(df[f])]
    if num_cols:
        pilih = r.selectbox("Lihat distribusi fitur", num_cols)
        r.plotly_chart(
            px.histogram(df, x=pilih, color=target, barmode="overlay",
                         opacity=0.65, title=f"{pilih} per kelas"),
            use_container_width=True,
        )

# ---------- Tab Evaluasi ----------
with tab2:
    prec, rec, f1, _ = precision_recall_fscore_support(
        yte, pred, average="weighted", zero_division=0
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Akurasi", f"{accuracy_score(yte, pred):.2%}")
    m2.metric("Presisi", f"{prec:.2%}")
    m3.metric("Recall", f"{rec:.2%}")
    m4.metric("F1-score", f"{f1:.2%}")

    try:
        cv = cross_val_score(model, X, y, cv=5).mean()
        st.caption(f"Akurasi rata-rata cross-validation (5-fold): **{cv:.2%}**")
    except ValueError:
        pass

    l, r = st.columns(2)
    cm = confusion_matrix(yte, pred, labels=kelas)
    fig_cm = px.imshow(
        cm, x=kelas, y=kelas, text_auto=True, color_continuous_scale="Purples",
        labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
        title="Confusion matrix",
    )
    l.plotly_chart(fig_cm, use_container_width=True)

    Y = label_binarize(yte, classes=kelas)
    kurva = (
        [(kelas[1], Y[:, 0], proba[:, 1])]
        if len(kelas) == 2
        else [(k, Y[:, i], proba[:, i]) for i, k in enumerate(kelas)]
    )
    fig_roc = go.Figure()
    for nama, yb, ps in kurva:
        if yb.sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(yb, ps)
        fig_roc.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{nama} (AUC {auc(fpr, tpr):.2f})")
    fig_roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Acak",
                        line=dict(dash="dash", color="gray"))
    fig_roc.update_layout(title="Kurva ROC", xaxis_title="False positive rate",
                          yaxis_title="True positive rate")
    r.plotly_chart(fig_roc, use_container_width=True)

    with st.expander("Classification report lengkap"):
        st.text(classification_report(yte, pred, zero_division=0))

# ---------- Tab Prediksi ----------
with tab3:
    st.write("Isi nilai fitur, lalu klik **Prediksi**.")
    cols = st.columns(3)
    inp = {}
    for i, f in enumerate(fitur):
        with cols[i % 3]:
            if pd.api.types.is_numeric_dtype(df[f]):
                inp[f] = st.number_input(f, value=float(df[f].mean()))
            else:
                inp[f] = st.selectbox(f, df[f].unique())

    if st.button("🔮 Prediksi", type="primary"):
        new = pd.get_dummies(pd.DataFrame([inp])).reindex(columns=X.columns, fill_value=0)
        new = new.astype(float)
        hasil = model.predict(new)[0]
        p = model.predict_proba(new)[0]
        st.markdown(
            f'<div class="result-card"><p>Hasil prediksi</p><h2>{hasil}</h2></div>',
            unsafe_allow_html=True,
        )
        dfp = pd.DataFrame({"Kelas": kelas, "Probabilitas": p})
        fig = px.bar(dfp, x="Probabilitas", y="Kelas", orientation="h",
                     text=dfp["Probabilitas"].map("{:.1%}".format),
                     color="Probabilitas", color_continuous_scale="Purples",
                     range_x=[0, 1])
        fig.update_layout(coloraxis_showscale=False, title="Probabilitas tiap kelas")
        st.plotly_chart(fig, use_container_width=True)
