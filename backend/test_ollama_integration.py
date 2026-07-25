import requests
import ollama
import sys

def test_ollama_integration():
    print("🧪 Testing Complete Ollama RAG Integration...")
    
    try:
        # Test backend health
        response = requests.get('http://localhost:8000/', timeout=10)
        if response.status_code == 200:
            data = response.json()
            print("✅ Backend is running")
            print(f"   - Ollama available: {data.get('ollama_available')}")
            print(f"   - Models: {data.get('available_models', [])}")
            print(f"   - Documents: {data.get('document_count', 0)}")
        else:
            print("❌ Backend not responding")
            return False
        
        # Test Ollama directly
        client = ollama.Client(host='http://localhost:11434')
        models = client.list()
        print(f"✅ Ollama models: {[model['name'] for model in models['models']]}")
        
        # Test a simple query
        test_query = {
            "question": "What is machine learning?",
            "top_k": 3,
            "use_llm": True
        }
        
        response = requests.post('http://localhost:8000/query', json=test_query, timeout=30)
        if response.status_code == 200:
            result = response.json()
            print("✅ Query test successful")
            print(f"   - LLM used: {result.get('llm_used')}")
            print(f"   - Confidence: {result.get('confidence')}")
            print(f"   - Answer length: {len(result.get('answer', ''))} characters")
        else:
            print("❌ Query test failed")
            return False
            
        return True
        
    except Exception as e:
        print(f"❌ Integration test failed: {e}")
        return False

if __name__ == "__main__":
    success = test_ollama_integration()
    if success:
        print("\n🎉 All tests passed! Your RAG system with Ollama is ready! 🚀")
    else:
        print("\n💡 Check that:")
        print("1. Backend is running: python run.py")
        print("2. Ollama is running: ollama serve")
        print("3. Model is downloaded: ollama pull llama2")
        sys.exit(1)