"""Manual end-to-end smoke test against a *running* stack.

Not part of the automated pytest suite (those use a mocked RAG system and
run without external services). Use this script to sanity-check a real
deployment:

    python scripts/smoke_test.py

Requires: `ollama serve` running with at least one pulled model, and the
FastAPI backend running (`python run.py`).
"""

import sys

import ollama
import requests

BACKEND_URL = "http://localhost:8000"
OLLAMA_URL = "http://localhost:11434"


def smoke_test() -> bool:
    print("Testing live backend + Ollama integration...")

    try:
        response = requests.get(f"{BACKEND_URL}/", timeout=10)
        response.raise_for_status()
        data = response.json()
        print("Backend is running")
        print(f"  - LLM provider: {data.get('llm_provider')}")
        print(f"  - LLM available: {data.get('llm_available')}")
        print(f"  - LLM model: {data.get('llm_model')}")
        print(f"  - Document chunks: {data.get('document_count', 0)}")
    except Exception as e:
        print(f"Backend health check failed: {e}")
        return False

    try:
        client = ollama.Client(host=OLLAMA_URL)
        models = client.list()
        print(f"Ollama models: {[model['name'] for model in models['models']]}")
    except Exception as e:
        print(f"Could not reach Ollama directly: {e}")
        return False

    try:
        response = requests.post(
            f"{BACKEND_URL}/query",
            json={"question": "What is machine learning?", "top_k": 3, "use_llm": True},
            timeout=60,
        )
        response.raise_for_status()
        result = response.json()
        print("Query test successful")
        print(f"  - LLM used: {result.get('llm_used')}")
        print(f"  - Confidence: {result.get('confidence')}")
        print(f"  - Answer length: {len(result.get('answer', ''))} characters")
    except Exception as e:
        print(f"Query test failed: {e}")
        return False

    return True


if __name__ == "__main__":
    if smoke_test():
        print("\nAll smoke tests passed.")
    else:
        print("\nCheck that:")
        print("1. Backend is running: python run.py")
        print("2. Ollama is running: ollama serve")
        print("3. A model is pulled: ollama pull llama3")
        sys.exit(1)
