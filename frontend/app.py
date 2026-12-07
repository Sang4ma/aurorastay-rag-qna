import os
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:7860").rstrip("/")

st.set_page_config(page_title="AuroraStay Policy Assistant", page_icon="🏨", layout="wide")
st.title("🏨 AuroraStay Policy Assistant")
st.caption("Internal policy Q&A proof of concept")

with st.sidebar:
    st.header("Parameters")
    k = st.slider("k (chunks to retrieve)", 1, 10, 4)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)
    max_tokens = st.slider("Max tokens", 64, 2048, 512, 64)
    st.caption(f"Backend: {BACKEND_URL}")

response_type = st.radio("Response mode", ["Answer only", "Answer + Relevant Chunks"], horizontal=True)
query = st.text_input("Your question", placeholder="Is breakfast free at the Miami Brickell property?")

if st.button("Submit", type="primary"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        endpoint = "/v1/answer" if response_type == "Answer only" else "/v1/answer_with_relevant_chunks"
        request_body = {"query": query, "k": k, "temperature": temperature, "top_p": 1.0, "max_tokens": max_tokens}
        try:
            with st.spinner("Retrieving policy evidence and generating an answer..."):
                response = requests.post(f"{BACKEND_URL}{endpoint}", json=request_body, timeout=180)
                response.raise_for_status()
            result = response.json()
            st.subheader("Answer")
            st.write(result["answer"])
            if response_type == "Answer + Relevant Chunks":
                st.subheader("Relevant Chunks")
                for number, chunk in enumerate(result.get("relevant_chunks", []), 1):
                    with st.expander(f"Chunk {number}", expanded=(number == 1)):
                        st.text(chunk)
        except requests.RequestException as exc:
            st.error(f"Unable to connect to the RAG API: {exc}")

