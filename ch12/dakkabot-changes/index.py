import logging
import os
from dotenv import load_dotenv
from pathlib import Path
from typing import List

# LangChain imports
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.embeddings.base import Embeddings
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from tqdm import tqdm


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

# [ch12] index location from .env instead of hard-coded paths
INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "./DATA/faiss_index")


class GeminiEmbeddings(Embeddings):
    """Simple Gemini embeddings wrapper"""

    def __init__(self):
        # [ch12] google imports moved here: the module must import without the Gemini SDK/key
        from google import genai
        from google.genai import types
        self.types = types
        self.client = genai.Client()
        # [ch12] text-embedding-004 was shut down on 2026-01-14
        self.model = os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents"""
        embeddings = []

        for text in tqdm(texts, desc="Embedding documents"):
            result = self.client.models.embed_content(
                model=self.model,
                contents=text,
                config=self.types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
            )
            embeddings.append(result.embeddings[0].values)

        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embed a query string"""
        result = self.client.models.embed_content(
            model=self.model,
            contents=text,
            config=self.types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
        )
        return result.embeddings[0].values


class OllamaNomicEmbeddings(Embeddings):
    """[ch12] Local embeddings through Ollama (nomic-embed-text).

    nomic-embed-text is trained with task prefixes, the same idea as Gemini's task_type:
    documents get "search_document: ", queries get "search_query: ".
    """

    def __init__(self):
        from langchain_ollama import OllamaEmbeddings
        self.model = OllamaEmbeddings(model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"))

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.model.embed_query("search_document: " + t)
                for t in tqdm(texts, desc="Embedding documents")]

    def embed_query(self, text: str) -> List[float]:
        return self.model.embed_query("search_query: " + text)


def get_embeddings() -> Embeddings:
    """[ch12] EMBEDDING_PROVIDER=ollama (default) or gemini. Index and queries must use the same one."""
    if os.getenv("EMBEDDING_PROVIDER", "ollama").lower() == "gemini":
        return GeminiEmbeddings()
    return OllamaNomicEmbeddings()


def load_documents(data_dir: str) -> List[Document]:
    """Load all Markdown documents"""
    loader = DirectoryLoader(
        data_dir,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    documents = loader.load()
    logger.info(f"Loaded {len(documents)} documents")
    return documents

def chunk_documents(documents: List[Document]) -> List[Document]:
    """Chunk documents into smaller pieces"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)
    logger.info(f"Created {len(chunks)} chunks")
    return chunks

def create_faiss_index(chunks: List[Document]) -> FAISS:
    """Create FAISS index from chunks"""
    embeddings = get_embeddings()

    logger.info(f"Creating FAISS index with {type(embeddings).__name__}...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    logger.info(f"Created index with {len(chunks)} chunks")

    return vectorstore

def save_index(vectorstore: FAISS, index_path: str = INDEX_PATH):
    """Save FAISS index to disk"""
    Path(index_path).parent.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(index_path)
    logger.info(f"Saved index to {index_path}")

def load_index(index_path: str = INDEX_PATH) -> FAISS:
    """Load FAISS index from disk"""
    embeddings = get_embeddings()
    vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    logger.info(f"Loaded index from {index_path}")
    return vectorstore

def main():
    """Main indexing pipeline"""
    data_dir = "./DATA"

    # Step 1: Load documents
    documents = load_documents(data_dir)

    # Step 2: Chunk documents
    chunks = chunk_documents(documents)

    # Step 3: Create FAISS index
    vectorstore = create_faiss_index(chunks)

    # Step 4: Save index
    save_index(vectorstore)

    # Step 5: Quick test
    test_query = "How do I rotate encryption keys?"
    results = vectorstore.similarity_search(test_query, k=3)

    logger.info(f"\nTest query: '{test_query}'")
    logger.info(f"Found {len(results)} results:")
    for i, result in enumerate(results, 1):
        logger.info(f"{i}. {result.page_content[:100]}...")

if __name__ == "__main__":
    main()
