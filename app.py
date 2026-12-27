import os
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay

from bot import Bot

st.set_page_config(page_title="Urdu AI Chatbot", page_icon="🤖", layout="wide")


@st.cache_resource
def load_bot():
    return Bot()


@st.cache_resource
def load_eval():
    return load_bot().evaluate()


bot = load_bot()
if "history" not in st.session_state:
    st.session_state.history = []      # (role, text, source)

with st.sidebar:
    st.title("🤖 Urdu AI Chatbot")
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

tab_chat, tab_dash, tab_about = st.tabs(["💬 Chatbot", "📊 Dashboard", "ℹ️ About"])

ICON = {"dataset": "🧠 Trained model", "llm": "✨ AI model", "wikipedia": "📖 Wikipedia", "unknown": "❓ Unknown"}

with tab_chat:
    for role, text, src in st.session_state.history:
        with st.chat_message(role):
            st.write(text)
            if role == "assistant":
                st.caption(ICON[src])
    msg = st.chat_input("Apna sawal likhein (Urdu / Roman Urdu / English)...")
    msg = msg or st.session_state.pop("pending", None)
    if msg:
        with st.spinner("Soch raha hoon..."):
            ans, src = bot.reply(msg)
        st.session_state.history += [("user", msg, ""), ("assistant", ans, src)]
        st.rerun()

with tab_dash:
    ev = load_eval()
    d = bot.data
    c = st.columns(4)
    c[0].metric("Total sawal", len(d))
    c[1].metric("Intents (topics)", d["Intent"].nunique())
    c[2].metric("Training accuracy", f"{ev['train_acc']*100:.1f}%")
    c[3].metric("Testing accuracy", f"{ev['test_acc']*100:.1f}%")
    st.info("Note: dataset ke sawal aapas mein milte julte hain, is liye accuracy asal se zyada nazar aati hai.")

    a, b = st.columns(2)
    with a:
        st.subheader("Zabanon ka hissa")
        fig, ax = plt.subplots()
        d["Language"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax, ylabel="")
        st.pyplot(fig)
    with b:
        st.subheader("Model comparison (accuracy)")
        st.bar_chart(pd.Series(ev["models"]))

    a, b = st.columns(2)
    with a:
        st.subheader("Top 15 intents")
        st.bar_chart(d["Intent"].value_counts().head(15))
    with b:
        st.subheader("Sawalon ki lambai (alfaaz)")
        st.bar_chart(d["Question"].astype(str).str.split().str.len().value_counts().sort_index())

    st.subheader("Confusion matrix (top 10 intents)")
    top = d["Intent"].value_counts().head(10).index
    mask = ev["y_test"].isin(top)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(ev["y_test"][mask], ev["y_pred"][mask],
                                            xticks_rotation=90, cmap="Blues", ax=ax, colorbar=False)
    st.pyplot(fig)

    st.subheader("Is session ke jawab kahan se aaye")
    srcs = [s for r, _, s in st.session_state.history if r == "assistant"]
    if srcs:
        st.bar_chart(pd.Series(srcs).map(ICON).value_counts())
    else:
        st.write("Pehle Chatbot tab mein kuch sawal poochein.")

with tab_about:
    st.markdown("""
### Project ke baare mein
Ye chatbot **Urdu, Roman Urdu aur English** teeno samajhta hai.

**Kaam karne ka tareeqa**
1. Text ki safai (Urdu diacritics, Roman spelling)
2. TF-IDF features + Logistic Regression se **intent** pehchana jata hai
3. Zaban pehchan kar usi zaban mein jawab diya jata hai
4. Agar sawal dataset mein nahi hai to **open-source AI model (Qwen)** ya **Wikipedia** se jawab

**Tools:** Python, scikit-learn, pandas, Streamlit, Hugging Face Transformers
""")
