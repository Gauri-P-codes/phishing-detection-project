"""Streamlit app. Uses the CNN->LightGBM hybrid with explanations if models/hybrid exists,
otherwise falls back to the classic model (models/best_model.joblib).   Run:  streamlit run app.py"""
import html, os
import joblib, pandas as pd, streamlit as st
from src.features import extract

st.set_page_config(page_title="Phishing URL Detector", page_icon="🎣")
st.title("🎣 Phishing Website Detector")
st.caption("Char-CNN + LightGBM hybrid with SHAP explanations. The URL is analysed as text only - it is never visited.")

@st.cache_resource
def load_hybrid():
    if os.path.exists("models/hybrid/meta.json"):
        from src.hybrid import HybridModel
        return HybridModel.load("models/hybrid")
    return None

@st.cache_resource
def load_legacy():
    return joblib.load("models/best_model.joblib")

hm = load_hybrid()
url = st.text_input("Enter a URL", placeholder="http://paypal.secure-login.xyz/verify/account")

if st.button("Check URL") and url:
    if hm is not None:
        from src import explain as ex
        p = float(hm.predict_proba([url])[0])
    else:
        legacy = load_legacy()
        p = float(legacy["model"].predict_proba(pd.DataFrame([extract(url)])[legacy["features"]].values)[0, 1])
    st.progress(min(max(p, 0.0), 1.0)); st.subheader(f"Phishing probability: {p:.1%}")
    (st.error if p >= .5 else st.success)("⚠️ Likely PHISHING" if p >= .5 else "✅ Likely legitimate")

    if hm is not None:
        st.markdown("#### Why? Top contributing features (SHAP, log-odds)")
        top = ex.local_explanation(hm, url, top=8)
        st.bar_chart(top.rename("contribution"), horizontal=True)
        st.caption("Positive values push towards PHISHING, negative towards legitimate. "
                   "'cnn_embedding' is the character-pattern signal learned by the neural network.")

        st.markdown("#### Which parts of the URL look suspicious? (CNN fragment attribution)")
        frs, _ = ex.fragment_attribution(hm.cnn, url)
        spans = []
        for text, d in frs:
            a = min(abs(d) / 3.0, 1.0)
            colour = f"rgba(220,50,47,{a:.2f})" if d > 0 else f"rgba(38,139,210,{a:.2f})"
            spans.append(f"<span style='background:{colour};padding:1px 2px;border-radius:3px'>{html.escape(text)}</span>")
        st.markdown("<div style='font-family:monospace;font-size:1.05rem;word-break:break-all'>" + "".join(spans) + "</div>", unsafe_allow_html=True)
        st.caption("Red = pushes towards phishing, blue = pushes towards legitimate (stronger colour = stronger effect).")

    with st.expander("Extracted lexical features"):
        st.dataframe(pd.DataFrame([extract(url)]).T.rename(columns={0: "value"}))
    st.caption("Lexical models can be wrong - never rely on one signal alone.")
