"""
chat.py
-------
Step 2 of RAG: given a question, search Chroma for the most relevant
chunks, then hand those chunks + the question to an LLM so it can
answer using YOUR documents instead of its general training knowledge.

Run this after ingest.py has been run at least once:
    python chat.py

Set PROVIDER in your .env file to "openai" or "anthropic" to choose
which model answers your questions.
"""

import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

PERSIST_DIR = "chroma_db"
PROVIDER = os.getenv("PROVIDER", "openai")  # "openai" or "anthropic"


def get_llm():
    """Return a chat model from whichever provider is set in .env."""
    if PROVIDER == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o-mini", temperature=0)


def load_vector_store():
    # Must use the SAME embedding model that ingest.py used, or the
    # vector math won't line up correctly.
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)


def build_prompt(question, retrieved_chunks):
    """
    Stitch the retrieved chunks and the user's question into one prompt.
    Telling the model to only use the provided context (and admit when it
    can't answer) is what keeps RAG answers grounded instead of hallucinated.
    """
    context = "\n\n---\n\n".join(chunk.page_content for chunk in retrieved_chunks)
    return f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say you don't have that information.

Context:
{context}

Question: {question}

Answer:"""


def ask(question, vector_store, llm, k=3):
    """
    k = how many chunks to retrieve. Start small (3-4); tune it based on
    how long your chunks are and how much context the question needs.
    """
    retrieved = vector_store.similarity_search(question, k=k)
    prompt = build_prompt(question, retrieved)
    response = llm.invoke(prompt)
    return response.content, retrieved


if __name__ == "__main__":
    print(f"Loading vector store and {PROVIDER} model...")
    vector_store = load_vector_store()
    llm = get_llm()

    print("\nRAG chatbot ready. Ask a question (or type 'quit' to exit).\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue

        answer, sources = ask(question, vector_store, llm)
        print(f"\nBot: {answer}\n")
        print(f"  (retrieved {len(sources)} chunk(s) to answer this)\n")
