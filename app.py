"""The web page. Run with:  streamlit run app.py"""
import hmac
import time

import streamlit as st

from rag import config, qa
from rag.ingest import ingest
from rag.llm import LLMError
from rag.store import Store

st.set_page_config(page_title="Research Paper RAG Assistant", page_icon="📚", layout="wide")


def require_login():
    if not config.APP_PASSWORD:
        st.error("Set APP_PASSWORD in the .env file, then restart the app.")
        st.stop()
    if st.session_state.get("logged_in"):
        return
    st.title("📚 Research Paper RAG Assistant")
    with st.form("login"):
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in"):
            if hmac.compare_digest(password.encode(), config.APP_PASSWORD.encode()):
                st.session_state.logged_in = True
                st.rerun()
            time.sleep(2)   # slow down password guessing
            st.error("Wrong password")
    st.stop()


@st.cache_resource
def get_store():
    return Store()


def show(result):
    st.markdown(result["answer"])
    if result["invalid"]:
        st.warning("The model cited sources that do not exist; those numbers were removed.")
    if result["sources"] and not result["used"] and not result["refused"]:
        st.warning("This answer has no citations. Do not rely on it without checking.")
    if result["used"]:
        st.caption("Sources (open one to check the original text)")
        for n in result["used"]:
            s = result["sources"][n - 1]
            with st.expander(f"[{n}] {s['title']} · page {s['page']} · {s['section']}"):
                st.text(s["text"])


def run(label, function):
    try:
        with st.spinner(label):
            return function()
    except LLMError as error:
        st.error(str(error))


require_login()
store = get_store()
papers = store.papers()
names = {p["paper_id"]: f"{p['title']} ({p['year'] or 'n.d.'})" for p in papers}

with st.sidebar:
    st.header("Search filters")
    author = st.text_input("Author contains")
    topic = st.text_input("Topic contains")
    years = None
    known = [p["year"] for p in papers if p["year"]]
    if known and min(known) < max(known) and st.checkbox("Filter by year"):
        years = st.slider("Year", min(known), max(known), (min(known), max(known)))
    chosen = st.multiselect("Only these papers", list(names), format_func=names.get)
    filtering = bool(author or topic or years or chosen)
    allowed = store.filter_ids(author, topic, years, chosen) if filtering else None
    st.caption(f"Searching {len(papers) if allowed is None else len(allowed)} of {len(papers)} papers")

st.title("📚 Research Paper RAG Assistant")
ask, library, summary, comparison = st.tabs(["Ask", "Library", "Summarize", "Compare"])

with ask:
    if not papers:
        st.info("Start in the Library tab: upload one or more PDF papers.")
    with st.form("ask"):
        question = st.text_input("Ask a question about the papers", max_chars=1000)
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted and question.strip():
        st.session_state.answer = run("Reading the papers...",
                                      lambda: qa.answer(store, question, allowed))
    if st.session_state.get("answer"):
        show(st.session_state.answer)

with library:
    files = st.file_uploader("Upload PDF papers", type="pdf", accept_multiple_files=True)
    if files and st.button("Add to library", type="primary"):
        for file in files:
            try:
                with st.spinner(f"Processing {file.name}..."):
                    paper, new = ingest(store, file.getvalue(), file.name)
                st.success(f"{'Added' if new else 'Already in library'}: {paper['title']}")
            except Exception as error:
                st.error(f"{file.name}: {error}")
        st.button("Refresh list")
    papers = store.papers()
    if papers:
        st.dataframe([{k: p[k] for k in ("title", "authors", "year", "topic", "pages")}
                      for p in papers], hide_index=True)
        st.subheader("Correct or delete a paper")
        titles = {p["paper_id"]: p["title"] for p in papers}
        pid = st.selectbox("Paper", list(titles), format_func=titles.get)
        paper = store.get(pid)
        with st.form(f"edit-{pid}"):
            title = st.text_input("Title", paper["title"])
            authors = st.text_input("Authors", paper["authors"] or "")
            year = st.number_input("Year (0 = unknown)", 0, 2100, paper["year"] or 0)
            subject = st.text_input("Topic", paper["topic"] or "")
            if st.form_submit_button("Save changes"):
                store.update(pid, title=title, authors=authors, year=year or None, topic=subject)
                st.rerun()
        if paper["abstract"]:
            with st.expander("Abstract"):
                st.write(paper["abstract"])
        confirm = st.checkbox("I want to delete this paper", key=f"confirm-{pid}")
        if st.button("Delete paper", disabled=not confirm):
            store.delete(pid)
            st.rerun()

with summary:
    if names:
        pid = st.selectbox("Paper to summarise", list(names), format_func=names.get)
        if st.button("Summarize"):
            st.session_state.summary = (pid, run("Summarising...", lambda: qa.summarize(store, pid)))
        saved = st.session_state.get("summary")
        if saved and saved[0] == pid and saved[1]:
            show(saved[1])

with comparison:
    if len(names) < 2:
        st.info("Upload at least two papers to compare.")
    else:
        picked = st.multiselect("Choose 2 to 4 papers", list(names), format_func=names.get,
                                max_selections=4)
        focus = st.text_input("Focus (optional), for example: training data")
        if st.button("Compare", disabled=len(picked) < 2):
            st.session_state.comparison = run("Comparing...",
                                              lambda: qa.compare(store, picked, focus.strip()))
        if st.session_state.get("comparison"):
            show(st.session_state.comparison)
