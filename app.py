"""Poem tag predictor.  Run with:  streamlit run app.py
Keep PoetryFoundationData.csv in the same folder."""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_union
from sklearn.preprocessing import Normalizer

DATA = Path(__file__).with_name("PoetryFoundationData.csv")
N_TAGS = 20

def clean(s):
    s = str(s).replace("\r\r\n", "\n").replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    return "\n".join(line.strip() for line in s.split("\n")).strip()

@st.cache_resource(show_spinner="Training the model. The first run takes a few minutes...")
def build():
    df = pd.read_csv(DATA)
    for c in ["Title", "Poem", "Poet"]:
        df[c] = df[c].fillna("").map(clean)
    df = df[df.Poem != ""].drop_duplicates("Poem").reset_index(drop=True)
    tags = df.Tags.fillna("").map(lambda s: [t.strip() for t in s.split(",") if t.strip()])
    top = tags.explode().value_counts().head(N_TAGS).index.tolist()
    Y = np.array([[t in x for t in top] for x in tags], dtype=int)

    # Word + character features with C=0.3: the best setting from the tuning notebook
    vec = make_union(
        TfidfVectorizer(stop_words="english", min_df=3, max_features=20000, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=30000, sublinear_tf=True))
    labelled = np.flatnonzero(tags.str.len() > 0)
    tr, va = next(GroupShuffleSplit(1, test_size=0.15, random_state=42)
                  .split(labelled, groups=df.Poet.iloc[labelled]))
    tr, va = labelled[tr], labelled[va]
    X = vec.fit_transform(df.Poem.iloc[tr])
    model = OneVsRestClassifier(LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000)).fit(X, Y[tr])

    # Pick each tag's cut-off, and measure quality, on poets not used for training
    P = model.predict_proba(vec.transform(df.Poem.iloc[va]))
    cut, auc = [], []
    for j in range(len(top)):
        pr, rc, th = precision_recall_curve(Y[va, j], P[:, j])
        cut.append(th[np.argmax((2 * pr * rc / np.maximum(pr + rc, 1e-9))[:-1])])
        auc.append(roc_auc_score(Y[va, j], P[:, j]))

    # Vectors for finding similar poems
    sim_vec = TfidfVectorizer(stop_words="english", min_df=5, max_df=0.5, max_features=20000, sublinear_tf=True)
    svd = TruncatedSVD(150, random_state=42)
    D = Normalizer().fit_transform(svd.fit_transform(sim_vec.fit_transform(df.Poem)))
    return df, tags, top, vec, model, np.array(cut), auc, sim_vec, svd, D

st.set_page_config(page_title="Poem explorer", page_icon="📜")
st.title("Poem explorer")
st.write("Paste a poem to see predicted themes and similar poems.")

if not DATA.exists():
    st.error(f"Put {DATA.name} in the same folder as app.py, then reload.")
    st.stop()
df, tags, top, vec, model, cut, auc, sim_vec, svd, D = build()

poem = st.text_area("Your poem", height=250)
if st.button("Analyze", type="primary"):
    poem = clean(poem)
    if len(poem.split()) < 10:
        st.warning("Please paste at least 10 words.")
        st.stop()

    scores = model.predict_proba(vec.transform([poem]))[0]
    res = pd.DataFrame({"Tag": top, "Score": scores, "Predicted": scores >= cut}) \
        .sort_values("Score", ascending=False)
    st.subheader("Predicted tags")
    picked = res[res.Predicted].Tag.tolist()
    st.write(" · ".join(picked) if picked else "No tag passed its cut-off. The closest are listed below.")
    st.dataframe(res.head(8), hide_index=True,
                 column_config={"Score": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f")})
    st.caption("Scores rank tags. They are not probabilities, and each tag has its own cut-off.")

    st.subheader("Similar poems")
    q = sim_vec.transform([poem])
    if q.nnz == 0:
        st.info("None of these words are in the dataset vocabulary.")
    else:
        s = D @ Normalizer().transform(svd.transform(q))[0]
        i = s.argsort()[::-1][:8]
        st.dataframe(pd.DataFrame({"Title": df.Title.iloc[i], "Poet": df.Poet.iloc[i],
                                   "Tags": tags.iloc[i].str.join(", "), "Similarity": s[i].round(2)}),
                     hide_index=True)

with st.expander("How reliable is this?"):
    st.write("ROC AUC by tag on poets not used for training (0.5 is guessing, 1 is perfect). "
             "These poets also set the cut-offs.")
    st.dataframe(pd.DataFrame({"Tag": top, "ROC AUC": np.round(auc, 2)}).sort_values("ROC AUC", ascending=False),
                 hide_index=True)
