# RAG Document Question Answering

A compact retrieval-augmented generation example that answers questions about a sample company document using LangChain, ChromaDB, and a Groq-hosted language model.

## How It Works

1. Split the document into 600-character chunks with 100 characters of overlap.
2. Embed the chunks with `all-MiniLM-L6-v2` and store them in ChromaDB.
3. Retrieve the chunks relevant to each question.
4. Generate an answer with `openai/gpt-oss-120b` through Groq at temperature 0.

## Getting Started

```bash
git clone https://github.com/Nandhu0107/rag-document-qa.git
cd rag-document-qa
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS and Linux, then:

```bash
pip install -r requirements.txt
python rag.py
```

Before running, copy `.env.example` to `.env` and add a Groq API key. The `.env` file is ignored by Git.

## Limitations

The document and questions are defined in `rag.py`. Running the script again adds the same chunks to the database, so delete `chroma_db/` first. Answer quality has not been formally evaluated.

## Author

**Nandhagopal Rajasekaran** | [GitHub](https://github.com/Nandhu0107) | [LinkedIn](https://www.linkedin.com/in/nandhagopal-r-/)
