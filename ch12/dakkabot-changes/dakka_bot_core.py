"""Author's dakka_bot_core.py with the ch12 changes (local providers, full tracing).

[ch12] LLM: LLM_PROVIDER=ollama (default, llama3.2) or gemini, chosen by get_llm().
[ch12] Embeddings and index path come from index.get_embeddings() / INDEX_PATH.
[ch12] Langfuse keys and host come from .env instead of keys hard-coded in the source.
[ch12] The author passed the callback only to the LLM, so traces had no retrieval step.
       Each question is now one span; the retriever and the LLM both report into it.
[ch12] The prompt f-string was indented, so Markdown renderers and the model saw
       "Documentation Context" as an indented code block. Same text, no indentation.
"""
import asyncio
import os
from typing import Dict, Any, AsyncGenerator

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

from index import get_embeddings, INDEX_PATH

load_dotenv()

INSTRUCTIONS = """**Instructions:**
- Provide accurate, detailed answers based on the documentation
- Include specific steps, code examples, or configurations when relevant
- If the question requires multiple services or procedures, explain the complete workflow
- Use proper formatting for code blocks and lists
- If you're not sure about something, say so rather than guessing
- Stay focused on DataKrypt-specific information"""


def build_prompt(context: str, query: str) -> str:
    return f"""You are DakkaBot, DataKrypt's expert developer assistant. Based on the provided DataKrypt documentation, answer the user's question accurately and helpfully.

**Documentation Context:**
{context}

**User Question:** {query}

{INSTRUCTIONS}

**Answer:**"""


def get_llm():
    """[ch12] gemini needs GEMINI_API_KEY; ollama runs locally."""
    if os.getenv("LLM_PROVIDER", "ollama").lower() == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            temperature=0.0,
            google_api_key=os.environ["GEMINI_API_KEY"],
            convert_system_message_to_human=True
        )
    from langchain_ollama import ChatOllama
    # Ollama cuts prompts longer than num_ctx without an error; 5 chunks + instructions fit in 8192
    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        temperature=0.0,
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "8192")),
    )


def to_sources(docs):
    return [{
        "index": i,
        "source": doc.metadata.get('source', 'Unknown'),
        "content_preview": doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content,
        "full_content": doc.page_content
    } for i, doc in enumerate(docs, 1)]


def to_context(docs):
    return "\n\n".join(f"**Document {i + 1}:**\n{doc.page_content}" for i, doc in enumerate(docs))


class DakkaBotCore:
    """Core DakkaBot functionality extracted for testing"""

    def __init__(self):
        self.retriever = None
        self.llm = None
        self.langfuse = None
        self.langfuse_handler = None
        self.vector_store = None
        self.initialized = False

    async def initialize(self):
        """Initialize all components"""
        try:
            # Load FAISS vector store with the same embeddings that built it
            self.vector_store = FAISS.load_local(
                INDEX_PATH,
                embeddings=get_embeddings(),
                allow_dangerous_deserialization=True
            )

            # Create retriever
            self.retriever = self.vector_store.as_retriever(
                search_kwargs={"k": 5}
            )

            self.llm = get_llm()

            # Initialize LangFuse (CallbackHandler uses this client)
            self.langfuse = Langfuse(
                public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
                secret_key=os.environ["LANGFUSE_SECRET_KEY"],
                host=os.getenv("LANGFUSE_HOST", "http://localhost:3000")
            )

            self.langfuse_handler = CallbackHandler()
            self.initialized = True

        except Exception as e:
            raise RuntimeError(f"Failed to initialize DakkaBot: {str(e)}")

    async def process_query(self, query: str) -> Dict[str, Any]:
        """
        Process a user query and return response with metadata

        Returns:
            Dict containing: response, sources, doc_count, error
        """
        if not self.initialized:
            return {"response": None, "sources": [], "doc_count": 0, "error": "DakkaBot not initialized"}

        cb = {"callbacks": [self.langfuse_handler]}
        try:
            with self.langfuse.start_as_current_span(name="dakkabot-query", input={"query": query}) as span:
                # Step 1: Retrieve relevant documents (now traced)
                docs = self.retriever.invoke(query, config=cb)
                context = to_context(docs)

                # Step 2: Generate response
                response = self.llm.invoke(build_prompt(context, query), config=cb)

                span.update(output={"response": response.content})
                span.update_trace(input={"query": query}, output={"response": response.content},
                                  metadata={"doc_count": len(docs), "context_length": len(context)})
            self.langfuse.flush()

            return {"response": response.content, "sources": to_sources(docs),
                    "doc_count": len(docs), "error": None}

        except Exception as e:
            return {"response": "Sorry! Please try again!", "sources": [], "doc_count": 0, "error": str(e)}

    async def process_query_stream(self, query: str) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Yields dicts with type "sources" | "token" | "done" | "error".
        """
        if not self.initialized:
            yield {"type": "error", "content": "DakkaBot not initialized", "sources": [], "doc_count": 0}
            return

        cb = {"callbacks": [self.langfuse_handler]}
        try:
            with self.langfuse.start_as_current_span(name="dakkabot-query-stream", input={"query": query}) as span:
                # Step 1: Retrieve relevant documents (now traced)
                docs = self.retriever.invoke(query, config=cb)
                sources = to_sources(docs)
                yield {"type": "sources", "content": None, "sources": sources, "doc_count": len(docs)}

                # Step 2: Stream response
                context = to_context(docs)
                answer = []
                async for chunk in self.llm.astream(build_prompt(context, query), config=cb):
                    if chunk.content:
                        answer.append(chunk.content)
                        yield {"type": "token", "content": chunk.content, "sources": sources, "doc_count": len(docs)}

                span.update(output={"response": "".join(answer)})
                span.update_trace(input={"query": query}, output={"response": "".join(answer)},
                                  metadata={"doc_count": len(docs), "context_length": len(context)})
            self.langfuse.flush()

            # [ch12] "done" only after the span has closed: the UI stops reading the generator at
            # "done", and closing the span later from another context fails ("Failed to detach context")
            yield {"type": "done", "content": None, "sources": sources, "doc_count": len(docs)}

        except Exception as e:
            yield {"type": "error", "content": str(e), "sources": [], "doc_count": 0}


# Global instance for reuse
_dakka_bot = None


async def get_dakka_bot():
    """Get or create DakkaBot instance"""
    global _dakka_bot
    if _dakka_bot is None:
        _dakka_bot = DakkaBotCore()
        await _dakka_bot.initialize()
    return _dakka_bot


# Simple function interface for Promptfoo
def dakka_bot_query(query: str) -> str:
    """Simple sync wrapper for DakkaBot query - for Promptfoo testing"""

    async def _process():
        bot = await get_dakka_bot()
        result = await bot.process_query(query)
        if result["error"]:
            return f"Error: {result['error']}"
        return result["response"]

    return asyncio.run(_process())


# Advanced function interface with full metadata
def dakka_bot_query_full(query: str) -> Dict[str, Any]:
    """Full wrapper returning complete response metadata - for detailed testing"""

    async def _process():
        bot = await get_dakka_bot()
        return await bot.process_query(query)

    return asyncio.run(_process())
