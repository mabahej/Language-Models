"""
build_index.py
Builds a (persistent) Chroma index from:
- .md emails in TP4/data/emails/
- administrative PDFs in TP4/data/admin_pdfs/

Output:
- Chroma database in TP4/chroma_db/
"""

import os
import glob
import shutil
from typing import List
from tqdm import tqdm

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


DATA_DIR = os.path.join("TP4", "data")
EMAIL_DIR = os.path.join(DATA_DIR, "emails")
PDF_DIR = os.path.join(DATA_DIR, "admin_pdfs")

CHROMA_DIR = os.path.join("TP4", "chroma_db")
COLLECTION_NAME = "tp4_rag"

# Embeddings via Ollama (local or cluster tunnel)
# Look for a multilingual embedding model on Ollama
# It is recommended to choose a multilingual embedding model (search directly on Ollama)
EMBEDDING_MODEL = "qwen3-embedding:0.6b"  # TODO: your code here
PORT = 11434  # 11434 by default  # TODO: your code here

# Chunking (to adjust)
CHUNK_SIZE = 800  # TODO: your code here
CHUNK_OVERLAP = 120  # TODO: your code here


def load_emails(email_dir: str) -> List[Document]:
    docs: List[Document] = []
    for path in sorted(glob.glob(os.path.join(email_dir, "*.md"))):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "doc_type": "email",
                    "source": os.path.basename(path),
                    "path": path,
                },
            )
        )
    return docs


def load_pdfs(pdf_dir: str) -> List[Document]:
    # Minimal PDF loader (pypdf)
    from langchain_community.document_loaders import PyPDFLoader

    docs: List[Document] = []
    for path in sorted(glob.glob(os.path.join(pdf_dir, "*.pdf"))):
        loader = PyPDFLoader(path)
        pages = loader.load()  # 1 Document per page
        for p in pages:
            p.metadata["doc_type"] = "admin_pdf"
            p.metadata["source"] = os.path.basename(path)
            p.metadata["path"] = path
            docs.append(p)
    return docs


def main():
    os.makedirs("TP4", exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    email_docs = load_emails(EMAIL_DIR)
    pdf_docs = load_pdfs(PDF_DIR)
    docs = email_docs + pdf_docs

    print(f"[INFO] Emails loaded: {len(email_docs)}")
    print(f"[INFO] PDF pages loaded: {len(pdf_docs)}")
    print(f"[INFO] Total raw documents: {len(docs)}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    print(f"[INFO] Total chunks: {len(chunks)}")

    # (Option) Rebuild the index cleanly
    # Choice: delete the existing index to rebuild it (simple for the lab)
    if os.path.isdir(CHROMA_DIR):
        print(f"[WARN] {CHROMA_DIR} already exists. Deleting then rebuilding.")
        shutil.rmtree(CHROMA_DIR)

    emb = OllamaEmbeddings(base_url=f"http://127.0.0.1:{PORT}", model=EMBEDDING_MODEL)

    vectordb = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=emb,
        persist_directory=CHROMA_DIR,
    )

    BATCH_SIZE = 8  # chunks embedded per call to Ollama (can be increased on GPU)
    for i in tqdm(range(0, len(chunks), BATCH_SIZE), desc="Embedding chunks", unit="batch"):
        vectordb.add_documents(chunks[i:i + BATCH_SIZE])

    print("[INFO] Index built.")

    print(f"[DONE] Persistent index in: {CHROMA_DIR}")


if __name__ == "__main__":
    main()
