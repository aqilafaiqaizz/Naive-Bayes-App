import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.title("Klasifikasi Naive Bayes")

file = st.file_uploader("Upload CSV", type="csv")
if file:
    df = pd.read_csv(file).dropna()
    st.dataframe(df.head())

    target = st.selectbox("Variabel target", df.columns)
    fitur = st.multiselect("Fitur", [c for c in df.columns if c != target])
    test_size = st.slider("Proporsi data test", 0.1, 0.5, 0.2)

    if fitur:
        X = pd.get_dummies(df[fitur], drop_first=True)
        y = df[target]
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        model = GaussianNB().fit(Xtr, ytr)
        pred = model.predict(Xte)

        st.metric("Akurasi", f"{accuracy_score(yte, pred):.2%}")
        cm = confusion_matrix(yte, pred, labels=model.classes_)
        st.write("Confusion matrix")
        st.dataframe(pd.DataFrame(cm, index=model.classes_, columns=model.classes_))
        st.text(classification_report(yte, pred))

        st.subheader("Prediksi data baru")
        inp = {}
        for c in fitur:
            if pd.api.types.is_numeric_dtype(df[c]):
                inp[c] = st.number_input(c, value=float(df[c].mean()))
            else:
                inp[c] = st.selectbox(c, df[c].unique())

        if st.button("Prediksi"):
            new = pd.get_dummies(pd.DataFrame([inp])).reindex(
                columns=X.columns, fill_value=0
            )
            st.success(f"Hasil: {model.predict(new)[0]}")
            st.write(pd.DataFrame(model.predict_proba(new), columns=model.classes_))
