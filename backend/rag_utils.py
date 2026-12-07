import os
from langchain_openai import ChatOpenAI


def retrieve(query: str, k: int = 4, vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)
    return [
        "Content:\n"
        + item.page_content
        + "\n\nMetadata:\n"
        + str(item.metadata)
        for item in results
    ]


def generate(query, retrieved_chunks, model) -> str:
    prompt = f"""
You are an internal AuroraStay Hotels policy assistant for trained hotel staff.

User Query:
{query}

Retrieved Policy Information:
{retrieved_chunks}

Rules:
1. Use only facts explicitly supported by the retrieved policy information.
2. Answer every supported part and preserve qualifications, exclusions, deadlines, fees, and approval requirements.
3. Cite material statements using the policy code, section, and chunk ID shown in metadata.
4. Do not invent property facts, fees, deadlines, exceptions, approvals, safety conditions, or escalation owners.
5. Use AUTO_ANSWER when the retrieved evidence fully supports the response.
6. Use VERIFY_PROPERTY when a property-specific fact is absent; state what cannot be confirmed and direct staff to the live property profile or property team.
7. Use HUMAN_ESCALATION when the policy requires staff, management, security, emergency services, accessibility, privacy, legal, discrimination, media, or another specialist owner.
8. Return these four labeled fields: Answer, Supporting sources, Routing, Reason.

Answer:
"""
    return model.invoke(prompt).content


def rag(
    query: str,
    k: int = 4,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None,
):
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ["OPENAI_API_BASE"],
        max_retries=0,
    )
    chunks = retrieve(query=query, k=k, vectorstore=vectorstore)
    return generate(query, chunks, model), chunks

