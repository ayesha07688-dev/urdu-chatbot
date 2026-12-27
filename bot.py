"""Urdu / Roman Urdu / English chatbot: intent model + Gemini + Wikipedia + optional open-source LLM."""
import os, re
import pandas as pd
import requests
import streamlit as st
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = 0.75
GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]

ROMAN_FIX = {"kia": "kya", "ha": "hai", "hy": "hai", "h": "hai", "nam": "naam",
             "mein": "main", "kon": "kaun", "hal": "haal", "thik": "theek"}
ROMAN_WORDS = set("kya hai kaun kaise ka ki ke ko aap tum mujhe batao batayen kab kahan "
                  "kitne kis se sab salam shukriya hun hoon nahi karen".split())


def clean(text):
    text = str(text).lower()
    text = re.sub("[\u064B-\u065F\u0670]", "", text)
    text = text.replace("ي", "ی").replace("ك", "ک")
    text = re.sub(r"[^\w\s\u0600-\u06FF]|[؟۔،]", " ", text)
    return " ".join(ROMAN_FIX.get(w, w) for w in text.split())


def language(text):
    if re.search("[\u0600-\u06FF]", text):
        return "urdu"
    return "roman" if set(clean(text).split()) & ROMAN_WORDS else "english"


def new_features():
    return make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), token_pattern=r"\S+"))


class Bot:
    def __init__(self):
        path = os.path.join(HERE, "chatbot_data.xlsx")
        self.data = pd.read_excel(path, sheet_name="Dataset")
        self.answers = pd.read_excel(path, sheet_name="Answers").set_index("Intent")
        self.q = self.data["Question"].map(clean)
        self.model = make_pipeline(new_features(), LogisticRegression(C=30, max_iter=3000))
        self.model.fit(self.q, self.data["Intent"])
        self.matrix = self.model[0].transform(self.q)
        self._llm = None

    # ---------- evaluation (dashboard) ----------
    def evaluate(self):
        Xtr, Xte, ytr, yte = train_test_split(self.q, self.data["Intent"], test_size=0.2,
                                              random_state=42, stratify=self.data["Intent"])
        res, best = {}, None
        for name, algo in {"Logistic Regression": LogisticRegression(C=30, max_iter=3000),
                           "Naive Bayes": MultinomialNB(alpha=0.1), "SVM": LinearSVC()}.items():
            m = make_pipeline(new_features(), algo).fit(Xtr, ytr)
            res[name] = accuracy_score(yte, m.predict(Xte))
            if name == "Logistic Regression":
                best = m
        return {"models": res, "train_acc": best.score(Xtr, ytr), "test_acc": best.score(Xte, yte),
                "y_test": yte.reset_index(drop=True), "y_pred": pd.Series(best.predict(Xte))}

    # ---------- answering ----------
    def predict(self, text):
        q = clean(text)
        intent = self.model.predict([q])[0]
        same = (self.data["Intent"] == intent).to_numpy()
        score = float(cosine_similarity(self.model[0].transform([q]), self.matrix[same]).max())
        return intent, score

    def gemini(self, text):
        try:
            key = st.secrets["GEMINI_API_KEY"].strip()
        except Exception:
            return "Gemini error: Streamlit Secrets mein GEMINI_API_KEY nahi mili."
        prompt = ("You are a helpful assistant. Reply in the same language and script "
                  "as the user: Urdu, Roman Urdu or English.\n\nUser: " + text)
        error = ""
        for model in GEMINI_MODELS:  # aik model na chale to agla
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"x-goog-api-key": key},
                    json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=60)
                data = r.json()
                if r.ok:
                    parts = data["candidates"][0]["content"]["parts"]
                    return "".join(p.get("text", "") for p in parts if not p.get("thought"))
                error = f"{r.status_code}: {data['error']['message']}"
            except Exception as e:
                error = str(e)
        print("Gemini error:", error)
        return f"Gemini error: {error}"

    def llm(self, text):
        if os.getenv("USE_LLM") != "1":
            return None
        try:
            if self._llm is None:
                from transformers import pipeline
                name = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")
                try:
                    self._llm = pipeline("text-generation", model=name, dtype="auto", device_map="auto")
                except Exception:
                    self._llm = pipeline("text-generation", model=name, torch_dtype="auto", device_map="auto")
            chat = [{"role": "system", "content": "You are a helpful assistant. Reply briefly in the "
                     "same language and script as the user: Urdu, Roman Urdu or English."},
                    {"role": "user", "content": text}]
            return self._llm(chat, max_new_tokens=250, do_sample=False)[0]["generated_text"][-1]["content"]
        except Exception:
            return None

    @staticmethod
    def wikipedia(text, lang):
        site = "ur" if lang == "urdu" else "en"
        params = {"action": "query", "format": "json", "generator": "search", "gsrsearch": text,
                  "gsrlimit": 1, "prop": "extracts", "exintro": 1, "explaintext": 1, "exsentences": 3}
        try:
            r = requests.get(f"https://{site}.wikipedia.org/w/api.php", params=params,
                             headers={"User-Agent": "UrduChatbot-StudentProject"}, timeout=10)
            page = next(iter(r.json()["query"]["pages"].values()))
            return f"{page['extract']}\n\n(Wikipedia: {page['title']})"
        except Exception:
            return None

    def reply(self, text):
        """returns (answer, source)  source: dataset | llm | wikipedia | unknown"""
        lang = language(text)
        intent, score = self.predict(text)
        if score >= THRESHOLD:
            return self.answers.loc[intent, lang], "dataset"
        for fn, src in ((lambda: self.gemini(text), "llm"),
                        (lambda: self.llm(text), "llm"),
                        (lambda: self.wikipedia(text, lang), "wikipedia")):
            ans = fn()
            if ans:
                return ans, src
        return self.answers.loc["fallback", lang], "unknown"
