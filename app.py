"""The chat screen."""

from pathlib import Path

import streamlit as st

from knowledge_ai.assistant import Assistant, Reply
from knowledge_ai.config import load_settings, make_client
from knowledge_ai.search import Embedder, SearchIndex

ROOT = Path(__file__).parent
EXAMPLES = (
    "How much life insurance cover do I get?",
    "How much does GitLab contribute to the UK pension plan?",
    "How many people must respond before a manager can see survey results?",
    "How much is the signing bonus for new engineers?",
)

st.set_page_config(page_title="Company knowledge assistant")


@st.cache_resource(show_spinner="Loading the documents")
def get_assistant() -> Assistant:
    settings = load_settings()
    client = make_client(settings)
    index = SearchIndex.load(ROOT / "index", Embedder(client, settings))
    return Assistant(index, client, settings)


def safe(text: str) -> str:
    """Stops Streamlit showing amounts such as $500 to $900 as a maths formula."""
    return text.replace("$", "\\$")


def show(reply: Reply) -> None:
    st.markdown(safe(reply.text))
    if reply.rejected_quotes:
        st.warning("Part of this answer could not be matched to the documents. Please check it.")
    for source in reply.sources:
        with st.expander(f"[{source.number}] {source.passage.trail}"):
            for quote in source.quotes:
                st.markdown("> " + safe(" ".join(quote.split())))
            st.link_button("Open the page", source.passage.url)
    st.caption(f"{reply.seconds:.1f} seconds, about \\${reply.cost:.4f}")


st.title("Company knowledge assistant")
st.write("Ask about HR, benefits, travel, expenses or finance policies in the GitLab Handbook.")
st.session_state.setdefault("chat", [])

with st.sidebar:
    st.header("Try a question")
    # Draw every button first; stopping at the clicked one would hide those below it.
    pressed = [st.button(text, width="stretch") for text in EXAMPLES]
    clicked = EXAMPLES[pressed.index(True)] if any(pressed) else None
    if st.button("Start a new chat", type="primary", width="stretch"):
        st.session_state.chat = []
    st.caption("An independent demo. Not affiliated with GitLab.")

for asked, reply in st.session_state.chat:
    st.chat_message("user").write(safe(asked))
    with st.chat_message("assistant"):
        show(reply)

asked = st.chat_input("Ask a question") or clicked
if asked:
    st.chat_message("user").write(safe(asked))
    with st.chat_message("assistant"):
        history = [(question, reply.text) for question, reply in st.session_state.chat]
        try:
            with st.spinner("Searching"):
                reply = get_assistant().answer(asked, history)
        except Exception as error:
            st.error(f"Something went wrong ({type(error).__name__}). Please try again.")
        else:
            show(reply)
            st.session_state.chat.append((asked, reply))
