# Resume RAG Chatbot

A small Retrieval-Augmented Generation (RAG) project: ask questions about a resume
and get answers grounded in the actual document, not a general LLM guess.

Built to practice the core skills behind Forward Deployed / AI Engineer roles:
LangChain, vector databases (Chroma), embeddings, and prompt-grounded generation.

## How it works

1. **`ingest.py`** — loads `sample_docs/resume.txt`, splits it into small chunks,
   turns each chunk into a vector embedding, and stores those vectors in a local
   Chroma database.
2. **`chat.py`** — when you ask a question, it searches Chroma for the most
   relevant chunks, then sends those chunks + your question to an LLM (OpenAI or
   Anthropic) so the answer is grounded in the actual document.

This is the same basic pattern used in production RAG systems — just scaled down.

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and add your API key(s):
   ```
   cp .env.example .env
   ```
   - Get an OpenAI key at https://platform.openai.com/api-keys (embeddings always
     use OpenAI in this project — cheap, ~$0.00002 per 1K tokens)
   - Get an Anthropic key at https://console.anthropic.com if you want Claude to
     generate the answers instead of GPT

3. Set `PROVIDER=openai` or `PROVIDER=anthropic` in `.env` depending on which
   model you want answering questions.

## Run it

```
python ingest.py     # run once to build the vector database
python chat.py        # start asking questions
```

Try questions like:
- "What SQL optimization work has this person done?"
- "Has this person worked with AWS?"
- "What was the outcome of the Superstore project?"
- "Does this person have supply chain experience?" (watch it correctly say no —
  that's the model staying grounded instead of making things up)

## Swap in your own documents

Drop any `.txt` files into `sample_docs/`, delete the `chroma_db/` folder, and
re-run `ingest.py`. Try it on class notes, a company's public docs, or anything
else you want to build a Q&A bot over.

## Ideas to extend this (good for showing depth in an interview)

- Swap Chroma for Pinecone to practice a cloud-hosted vector DB
- Add PDF support (`PyPDFLoader` instead of `TextLoader`)
- Try LlamaIndex instead of LangChain and compare the developer experience
- Add source citations to answers (which chunk/document each fact came from)
- Wrap it in a simple Streamlit or Flask UI instead of a terminal loop
- Experiment with chunk_size and k (how many chunks are retrieved) and observe
  how answer quality changes
