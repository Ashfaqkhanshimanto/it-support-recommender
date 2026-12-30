"""Standalone browser demo: course baseline, semantic retrieval, and local RAG."""
import requests
import streamlit as st

from core import CountRecommender, load_guides
from evaluate import DATASETS, evaluate, load_cases
from rag import OllamaClient, SemanticRetriever, answer_with_sources

st.set_page_config(page_title="IT Support Recommender", page_icon="🛠️", layout="wide")
st.title("IT Support Recommender")
st.caption("Xamk Applied AI Showcase | A standalone prototype with sample data")

EXAMPLES = {
    "VPN": "My VPN keeps disconnecting",
    "Clear printer question": "The office printer will not print",
    "Same problem, different words": "The big machine next to my desk won't make a paper copy",
    "Outside the guide library": "What is the company's travel reimbursement policy?",
}

@st.cache_resource
def baseline_index():
    return CountRecommender(load_guides())

@st.cache_resource
def semantic_index():
    return SemanticRetriever(load_guides(), OllamaClient())

def show_guides(rows):
    if not rows:
        st.info("No matching guide. Please ask IT support.")
    for i, row in enumerate(rows):
        with st.expander(f"[{row['id']}] {row['title']}  ·  similarity {row['score']:.2f}", expanded=i == 0):
            st.write(row["symptoms"])
            for step in row["steps"]:
                st.write("• " + step)

def choose_example(value):
    st.session_state.question = value

def show_eval(result):
    cols = st.columns(3)
    cols[0].metric("Questions", result["n"])
    for col, key, label in [(cols[1], "hit@1", "Correct first (Hit@1)"), (cols[2], "hit@3", "Correct in top 3 (Hit@3)")]:
        score = result[key]
        col.metric(label, f"{score:.1%}", f"{round(score * result['n'])}/{result['n']}", delta_arrow="off")
    with st.expander("Inspect top-1 misses", expanded=True):
        if not result["mistakes"]:
            st.write("No top-1 misses on these examples.")
        else:
            st.table([{"Question": q, "Expected guide": expected, "Top result": found}
                      for q, expected, found in result["mistakes"]])

base = baseline_index()
demo, metrics = st.tabs(["Live demo", "Testing & limitations"])
with demo:
    st.write("Enter an IT problem and compare how the two methods handle the same wording.")
    for col, (label, value) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        col.button(label, on_click=choose_example, args=(value,))
    st.session_state.setdefault("question", EXAMPLES["VPN"])
    question = st.text_input("Describe an IT problem", key="question", max_chars=500)
    left, right = st.columns(2)
    with left:
        st.subheader("Course recommender")
        st.caption("CountVectorizer and cosine similarity rank the guides. No answer is generated.")
        show_guides(base.search(question) if question.strip() else [])
    with right:
        st.subheader("RAG assistant")
        st.caption("all-minilm retrieves guides by meaning. Qwen selects and orders steps from one guide. The app checks every displayed step against that guide.")
        retrieve, generate = st.columns(2)
        search_clicked = retrieve.button("Search by meaning", disabled=not question.strip())
        ask_clicked = generate.button("Generate RAG answer", type="primary", disabled=not question.strip())
        if search_clicked or ask_clicked:
            try:
                with st.spinner("Looking up guides with local Ollama…"):
                    docs = semantic_index().search(question)
                st.session_state.rag_result = (question, docs, None)
                if ask_clicked:
                    with st.spinner("Writing an answer with local Ollama…"):
                        response = answer_with_sources(question, docs, OllamaClient())
                    st.session_state.rag_result = (question, docs, response)
            except (requests.RequestException, ValueError, KeyError) as exc:
                st.error("Local AI did not respond. Keep Ollama open and check both models are installed.")
                with st.expander("Technical details"):
                    st.code(str(exc))
        saved = st.session_state.get("rag_result")
        if saved and saved[0] == question:
            if saved[2] is not None:
                st.write(saved[2]["answer"])
                if saved[2]["generated"]:
                    st.caption("Generated answer: Qwen selected these steps. The app verified each one appears in the cited guide.")
            st.markdown("**Retrieved guides**")
            show_guides(saved[1])
    st.caption("For demo data only. Do not enter real passwords, MFA codes or private tickets.")

with metrics:
    st.subheader("How often did retrieval find the expected guide?")
    st.write("Hand-written sample queries and guides. These rates are not real-world accuracy, and they do not measure whether a generated answer is correct.")
    dataset = st.radio("Question set", list(DATASETS), horizontal=True)
    cases = load_cases(dataset)
    st.markdown("**Course recommender**")
    show_eval(evaluate(base, cases))
    if st.button("Compare semantic retrieval on the same questions"):
        try:
            with st.spinner("Evaluating the local embedding model…"):
                st.session_state[f"semantic_{dataset}"] = evaluate(semantic_index(), cases)
        except (requests.RequestException, ValueError, KeyError) as exc:
            st.error(f"Could not run local semantic evaluation: {exc}")
    if f"semantic_{dataset}" in st.session_state:
        st.markdown("**Semantic retrieval (without generation)**")
        show_eval(st.session_state[f"semantic_{dataset}"])
    st.info("Next test: ask someone who has not read the guides to write fresh questions. For RAG, check generated claims directly against their cited guides.")
