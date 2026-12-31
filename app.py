import os
import time
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, precision_recall_fscore_support

from bot import Bot, THRESHOLD, clean, language

st.set_page_config(page_title=" Urdu Chatbot", page_icon="🤖", layout="wide")

GREEN = "#0F6B4F"
st.markdown(f"""<style>
h1, h2, h3 {{ color: {GREEN}; }}
div[data-testid="stMetric"] {{ border-left: 4px solid {GREEN}; padding: 8px 14px;
    background: rgba(15,107,79,.07); }}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_bot():
    return Bot()


@st.cache_resource
def load_eval():
    return load_bot().evaluate()


bot = load_bot()
st.session_state.setdefault("history", [])   # (role, text, source)
st.session_state.setdefault("times", [])     # response time in seconds

ICON = {"dataset": "🧠 Trained model", "llm": "✨ AI model", "wikipedia": "📖 Wikipedia", "unknown": "❓ Unknown"}

with st.sidebar:
    st.title("🤖 Urdu AI Chatbot System")
    st.caption("Urdu • Roman Urdu • English")
    use_llm = st.checkbox("Open-source AI model (Qwen) use karein", value=os.getenv("USE_LLM") == "1",
                          help="Sirf GPU / Colab / bari RAM wali machine par chalta hai")
    os.environ["USE_LLM"] = "1" if use_llm else "0"
    st.markdown("**Misal ke sawal**")
    for ex in ["salam", "پاکستان کا دارالحکومت کیا ہے؟", "what is machine learning",
               "pakistan ka sab se bara shehar", "who invented the telephone"]:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex
    if st.button("🗑️ Chat saaf karein", use_container_width=True):
        st.session_state.history = []
        st.session_state.times = []

tab_chat, tab_dash, tab_analyze, tab_about = st.tabs(
    ["💬 Chatbot", "📊 Dashboard", "🔍 Query Analyzer", "ℹ️ About"])

with tab_chat:
    for role, text, src in st.session_state.history:
        with st.chat_message(role):
            st.write(text)
            if role == "assistant":
                st.caption(ICON[src])
    msg = st.chat_input("Apna sawal likhein (Urdu / Roman Urdu / English)...")
    msg = msg or st.session_state.pop("pending", None)
    if msg:
        start = time.time()
        with st.spinner("Soch raha hoon..."):
            ans, src = bot.reply(msg)
        st.session_state.times.append(time.time() - start)
        st.session_state.history += [("user", msg, ""), ("assistant", ans, src)]
        st.rerun()
    if st.session_state.history:
        log = pd.DataFrame(st.session_state.history, columns=["Role", "Message", "Source"])
        st.download_button("⬇️ Download chat history", log.to_csv(index=False).encode("utf-8-sig"),
                           "chat_history.csv", "text/csv")

with tab_dash:
    ev = load_eval()
    d = bot.data
    st.header("Performance Dashboard System")
    st.write("Overview of the dataset, model quality and live usage.")

    precision, recall, f1, _ = precision_recall_fscore_support(
        ev["y_test"], ev["y_pred"], average="weighted", zero_division=0)
    c = st.columns(4)
    c[0].metric("Total questions", f"{len(d):,}")
    c[1].metric("Intents", d["Intent"].nunique())
    c[2].metric("Languages", d["Language"].nunique())
    c[3].metric("Testing accuracy", f"{ev['test_acc']*100:.1f}%")
    c = st.columns(4)
    c[0].metric("Training accuracy", f"{ev['train_acc']*100:.1f}%")
    c[1].metric("Precision", f"{precision*100:.1f}%")
    c[2].metric("Recall", f"{recall*100:.1f}%")
    c[3].metric("F1 score", f"{f1*100:.1f}%")
    st.info("Many dataset questions are similar to each other, so real-world accuracy may be lower "
            "than the figures shown here.")

    a, b = st.columns(2)
    with a:
        st.subheader("Language distribution")
        fig, ax = plt.subplots()
        d["Language"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax, ylabel="",
                                          wedgeprops={"width": 0.45})
        st.pyplot(fig)
    with b:
        st.subheader("Model comparison")
        scores = pd.Series(ev["models"]) * 100
        st.bar_chart(scores, color=GREEN)
        st.success(f"Highest test accuracy: {scores.idxmax()} ({scores.max():.1f}%)")

    a, b = st.columns(2)
    with a:
        st.subheader("Top 15 intents")
        st.bar_chart(d["Intent"].value_counts().head(15), color=GREEN)
    with b:
        st.subheader("Question length (words)")
        st.bar_chart(d["Question"].astype(str).str.split().str.len().value_counts().sort_index(),
                     color=GREEN)

    st.subheader("Confusion matrix (top 10 intents)")
    top = d["Intent"].value_counts().head(10).index
    mask = ev["y_test"].isin(top)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(ev["y_test"][mask], ev["y_pred"][mask],
                                            xticks_rotation=90, cmap="Greens", ax=ax, colorbar=False)
    st.pyplot(fig)

    with st.expander("Detailed report for each intent"):
        report = classification_report(ev["y_test"], ev["y_pred"], output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report).T.round(2))

    st.subheader("Dataset explorer")
    a, b = st.columns([2, 1])
    search = a.text_input("Search questions")
    lang_pick = b.selectbox("Language", ["All"] + sorted(d["Language"].astype(str).unique()))
    view = d
    if search:
        view = view[view["Question"].astype(str).str.contains(search, case=False, regex=False)]
    if lang_pick != "All":
        view = view[view["Language"].astype(str) == lang_pick]
    st.caption(f"{len(view):,} matching questions")
    st.dataframe(view.head(200))
    st.download_button("⬇️ Download filtered data", view.to_csv(index=False).encode("utf-8-sig"),
                       "dataset.csv", "text/csv")

    st.subheader("Live session analytics")
    srcs = [s for r, _, s in st.session_state.history if r == "assistant"]
    if srcs:
        c = st.columns(3)
        c[0].metric("Questions asked", len(srcs))
        c[1].metric("Answered by trained model", f"{srcs.count('dataset') / len(srcs) * 100:.0f}%")
        times = st.session_state.times
        c[2].metric("Average response time", f"{sum(times) / len(times):.2f} s" if times else "n/a")
        st.bar_chart(pd.Series(srcs).map(ICON).value_counts(), color=GREEN)
    else:
        st.write("Ask a few questions in the Chatbot tab to see usage statistics.")

with tab_analyze:
    st.header("Query Analyzer")
    st.write("See how the chatbot understands a question, step by step.")
    q = st.text_input("Type any question", "machine learning kya ha")
    if q.strip():
        intent, score = bot.predict(q)
        c = st.columns(3)
        c[0].metric("Detected language", language(q).title())
        c[1].metric("Predicted intent", intent)
        c[2].metric("Similarity score", f"{score:.2f}")
        st.write("**Cleaned text:**", clean(q))
        st.progress(min(max(score, 0.0), 1.0))
        if score >= THRESHOLD:
            st.success(f"Score is at least {THRESHOLD}, so the answer comes from the trained model.")
        else:
            st.warning(f"Score is below {THRESHOLD}, so the question goes to the AI model.")

with tab_about:
    st.header("About the project")
    st.write("Urdu AI Chatbot is a multilingual question-answering system. It combines a custom "
             "machine learning model with the Gemini API to answer in Urdu, Roman Urdu and English.")

    st.subheader("Key features")
    st.markdown("""
- **Multilingual:** Urdu script, Roman Urdu and English.
- **Hybrid answering:** trained model first, then Gemini, with Wikipedia as a backup.
- **Spelling tolerance:** character n-grams and Roman Urdu normalisation.
- **Transparent:** every answer shows its source.
- **Analytics:** accuracy, precision, recall, F1 score and confusion matrix.
- **Explainable:** the Query Analyzer shows each decision step.
- **Data tools:** searchable dataset and CSV downloads.
""")

    st.subheader("How it works")
    st.markdown(f"""
1. The text is cleaned and common Roman Urdu spellings are standardised.
2. The language is detected.
3. TF-IDF features and Logistic Regression predict the intent.
4. Cosine similarity measures how close the question is to the dataset.
5. A score of {THRESHOLD} or higher returns the dataset answer. Otherwise the question goes to Gemini,
   then the optional Qwen model, then Wikipedia.
""")

    st.subheader("Technology")
    st.table(pd.DataFrame({
        "Area": ["Language", "Machine learning", "Generative AI", "Data", "Interface", "Hosting"],
        "Tools": ["Python", "scikit-learn", "Gemini API, Qwen (optional)", "pandas, Excel",
                  "Streamlit, Matplotlib", "GitHub, Streamlit Community Cloud"]}))

    st.subheader("Limitations and future work")
    st.markdown("""
- The trained model only knows the topics in the dataset, and AI answers can be wrong.
- The free Gemini key has usage limits.
- Planned: a larger dataset, voice input and saved conversation history.
""")
