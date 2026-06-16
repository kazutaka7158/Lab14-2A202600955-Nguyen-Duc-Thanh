"""
Tiện ích dùng chung cho Eval Engine: khởi tạo LLM/embeddings local (Ollama),
kiểm tra Ollama có sẵn không, và ước lượng token/chi phí.

Mọi component (agent, judge, evaluator) đều đi qua đây để tránh lặp code và
để có một điểm bật/tắt fallback nhất quán.
"""

import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# Model mặc định (ghi đè qua .env)
DEFAULT_LLM_MODEL = os.environ.get("OLLAMA_LLM_MODEL", "llama3.1:latest")
DEFAULT_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL")

# Provider: "ollama" (local) hoặc "google" (Google AI Studio free API).
# Mặc định Google nếu có GOOGLE_API_KEY (tránh OOM trên máy CPU/ít RAM).
LLM_PROVIDER = os.environ.get(
    "LLM_PROVIDER", "google" if os.environ.get("GOOGLE_API_KEY") else "ollama"
)
EMBED_PROVIDER = os.environ.get("EMBED_PROVIDER", LLM_PROVIDER)
GOOGLE_LLM_MODEL = os.environ.get("GOOGLE_LLM_MODEL", "gemini-2.0-flash")
GOOGLE_EMBED_MODEL = os.environ.get("GOOGLE_EMBED_MODEL", "models/text-embedding-004")

# Giá ảo để mô phỏng "chi phí mỗi lần eval" (Ollama local thực tế miễn phí).
# Mặc định theo bậc giá gpt-4o-mini (USD / 1K token). Ghi đè qua env.
COST_PER_1K = float(os.environ.get("EVAL_COST_PER_1K", "0.00015"))


def patch_ragas_compat():
    """Vá tương thích cho ragas trên langchain-community mới (>=0.4).

    ragas hard-import `langchain_community.chat_models.vertexai.ChatVertexAI`,
    nhưng submodule này đã bị gỡ ở langchain-community >=0.4 (đang sunset).
    Vì ta dùng Ollama (không dùng Vertex), chỉ cần shim một module giả vào
    sys.modules để ragas import được. Chỉ vá khi module thật vắng mặt.
    """
    import importlib
    import sys
    import types

    name = "langchain_community.chat_models.vertexai"
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
        return  # môi trường đã có module thật -> không cần vá
    except Exception:
        pass
    stub = types.ModuleType(name)

    class ChatVertexAI:  # stub không dùng (chỉ để thoả import của ragas)
        pass

    stub.ChatVertexAI = ChatVertexAI
    sys.modules[name] = stub


def _ollama_kwargs() -> dict:
    return {"base_url": OLLAMA_BASE_URL} if OLLAMA_BASE_URL else {}


def get_chat_llm(model: str = None):
    """Chat LLM (raw langchain) theo LLM_PROVIDER: google hoặc ollama."""
    if LLM_PROVIDER == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model or GOOGLE_LLM_MODEL)
    from langchain_ollama import ChatOllama

    return ChatOllama(model=model or DEFAULT_LLM_MODEL, **_ollama_kwargs())


def get_embeddings(model: str = None):
    if EMBED_PROVIDER == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=model or GOOGLE_EMBED_MODEL)
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=model or DEFAULT_EMBED_MODEL, **_ollama_kwargs())


def get_ragas_llm(model: str = None):
    """LLM đã bọc cho RAGAS (LangchainLLMWrapper)."""
    patch_ragas_compat()
    from ragas.llms import LangchainLLMWrapper

    return LangchainLLMWrapper(get_chat_llm(model))


def get_ragas_embeddings(model: str = None):
    patch_ragas_compat()
    from ragas.embeddings import LangchainEmbeddingsWrapper

    return LangchainEmbeddingsWrapper(get_embeddings(model))


_OLLAMA_OK = None


def ollama_available() -> bool:
    """Kiểm tra (cache) xem Ollama daemon có phản hồi không -> quyết định fallback."""
    global _OLLAMA_OK
    if _OLLAMA_OK is not None:
        return _OLLAMA_OK
    try:
        import urllib.request

        url = (OLLAMA_BASE_URL or "http://localhost:11434").rstrip("/") + "/api/tags"
        with urllib.request.urlopen(url, timeout=2):
            _OLLAMA_OK = True
    except Exception:
        _OLLAMA_OK = False
    return _OLLAMA_OK


def llm_available() -> bool:
    """Có thể gọi LLM/embeddings thật không (theo provider) -> quyết định fallback.

    google: cần GOOGLE_API_KEY. ollama: cần daemon phản hồi.
    """
    if LLM_PROVIDER == "google" or EMBED_PROVIDER == "google":
        if os.environ.get("GOOGLE_API_KEY"):
            return True
    if LLM_PROVIDER == "ollama" or EMBED_PROVIDER == "ollama":
        return ollama_available()
    return False


def estimate_tokens(*texts: str) -> int:
    """Ước lượng token thô (~4 ký tự/token)."""
    total_chars = sum(len(t or "") for t in texts)
    return max(1, total_chars // 4)


def estimate_cost(tokens: int) -> float:
    return round(tokens / 1000 * COST_PER_1K, 6)
