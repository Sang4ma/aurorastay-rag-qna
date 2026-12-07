from flask import Flask, jsonify, request
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from rag_utils import rag, retrieve

EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
VECTORSTORE_PATH = "faiss_index"

rag_api = Flask("Aurora Stay API")
embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True,
)
print(f"Vectors stored: {vectorstore.index.ntotal}")


def payload():
    data = request.get_json(silent=True) or {}
    query = str(data.get("query", "")).strip()
    if not query:
        return None, (jsonify({"error": "query is required"}), 400)
    return data, None


@rag_api.get("/")
def home():
    return "Welcome to the Aurora Stay RAG API!"


@rag_api.get("/health")
def health():
    return jsonify({"status": "ok", "vectors": vectorstore.index.ntotal})


@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    data, error = payload()
    if error:
        return error
    k = int(data.get("k", 4))
    return jsonify({"query": data["query"], "k": k, "relevant_chunks": retrieve(data["query"], k, vectorstore)})


@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    data, error = payload()
    if error:
        return error
    k = int(data.get("k", 4))
    answer, chunks = rag(
        query=data["query"],
        k=k,
        model_name=data.get("model_name", "gpt-4o-mini"),
        temperature=float(data.get("temperature", 0.0)),
        top_p=float(data.get("top_p", 1.0)),
        max_tokens=int(data.get("max_tokens", 512)),
        vectorstore=vectorstore,
    )
    return jsonify({"answer": answer, "query": data["query"], "k": k, "relevant_chunks": chunks})


@rag_api.post("/v1/answer")
def answer():
    data, error = payload()
    if error:
        return error
    generated, _ = rag(
        query=data["query"],
        k=int(data.get("k", 4)),
        model_name=data.get("model_name", "gpt-4o-mini"),
        temperature=float(data.get("temperature", 0.0)),
        top_p=float(data.get("top_p", 1.0)),
        max_tokens=int(data.get("max_tokens", 512)),
        vectorstore=vectorstore,
    )
    return jsonify({"answer": generated})


if __name__ == "__main__":
    rag_api.run(host="0.0.0.0", port=7860)

