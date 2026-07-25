import streamlit as st
import requests
import time
import os
from typing import Dict

# Configure the app
st.set_page_config(
    page_title="Academic Paper Q&A with Ollama",
    page_icon="🤖",
    layout="wide"
)

# Backend API URL (override with BACKEND_URL env var, e.g. when running in Docker)
API_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

def check_backend_health():
    """Check if backend is running and Ollama status"""
    try:
        response = requests.get(f"{API_URL}/", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return data
        return None
    except:
        return None

def query_backend(question: str, top_k: int = 3, use_llm: bool = True) -> Dict:
    """Send query to backend API"""
    try:
        response = requests.post(
            f"{API_URL}/query",
            json={"question": question, "top_k": top_k, "use_llm": use_llm},
            timeout=120  # Longer timeout for LLM responses
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"answer": f"Error: {str(e)}", "sources": [], "confidence": 0.0, "llm_used": False}

def upload_document(file) -> Dict:
    """Upload document to backend"""
    try:
        files = {"file": (file.name, file.getvalue(), "application/pdf")}
        response = requests.post(f"{API_URL}/upload", files=files, timeout=60)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"status": "error", "detail": str(e)}

def get_document_count() -> int:
    """Get number of chunks in database"""
    try:
        response = requests.get(f"{API_URL}/documents/count", timeout=5)
        return response.json().get("document_count", 0)
    except Exception:
        return 0


def list_documents() -> list:
    """Get list of uploaded source documents"""
    try:
        response = requests.get(f"{API_URL}/documents", timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception:
        return []


def delete_document(source: str) -> Dict:
    """Delete a document by its source filename"""
    try:
        response = requests.delete(f"{API_URL}/documents/{requests.utils.quote(source, safe='')}", timeout=15)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"error": str(e)}

def main():
    st.title("🤖 Academic Paper Q&A with Ollama LLM")
    st.markdown("Upload academic papers and get intelligent answers powered by local AI!")
    
    # Check backend connection and Ollama status
    health_data = check_backend_health()
    
    if not health_data:
        st.error("⚠️ Backend server is not running. Please start the FastAPI server first.")
        st.info("""
        **To start the backend:**
        1. Navigate to the `backend` directory
        2. Run: `python run.py`
        """)
        return
    
    # Display system status
    with st.sidebar:
        st.header("📊 System Status")
        
        if health_data.get('ollama_available'):
            st.success("✅ Ollama Connected")
            models = health_data.get('available_models', [])
            if models:
                st.info(f"**Models:** {', '.join(models)}")
        else:
            st.warning("❌ Ollama Not Available")
            st.info("Make sure Ollama is running with: `ollama serve`")
        
        st.info(f"✅ Embedding Model: {'Loaded' if health_data.get('model_loaded') else 'Not Loaded'}")
        st.info(f"✅ Database: {'Initialized' if health_data.get('db_initialized') else 'Not Ready'}")
        
        # Document count
        doc_count = get_document_count()
        st.metric("Chunks in Database", doc_count)

    # Sidebar for document management
    with st.sidebar:
        st.header("📄 Document Management")

        # Document upload
        uploaded_file = st.file_uploader("Upload Academic Paper (PDF)", type="pdf")
        if uploaded_file is not None:
            if st.button("Process Document", use_container_width=True):
                with st.spinner("Processing document..."):
                    result = upload_document(uploaded_file)
                    if result.get("status") == "success":
                        st.success(f"✅ Document processed ({result.get('chunks_created', 0)} chunks)!")
                        st.rerun()
                    else:
                        st.error(f"❌ Failed to process document: {result.get('detail', 'Unknown error')}")

        # Uploaded documents list with delete option
        documents = list_documents()
        if documents:
            st.subheader("📚 Uploaded Papers")
            for doc in documents:
                doc_col1, doc_col2 = st.columns([4, 1])
                with doc_col1:
                    st.caption(f"{doc['source']} ({doc['chunk_count']} chunks)")
                with doc_col2:
                    if st.button("🗑️", key=f"delete_{doc['source']}", help=f"Delete {doc['source']}"):
                        result = delete_document(doc["source"])
                        if "error" not in result:
                            st.success(f"Deleted {doc['source']}")
                            st.rerun()
                        else:
                            st.error(f"Failed to delete: {result['error']}")
        
        # AI Settings
        st.header("⚙️ AI Settings")
        use_llm = st.toggle("Use Ollama LLM", 
                           value=health_data.get('ollama_available', False),
                           help="Enable for AI-powered answers using Ollama")
        
        top_k = st.slider("Number of sources to use", 
                         min_value=1, max_value=10, value=3,
                         help="How many document chunks to use for answering")
        
        st.markdown("---")
        st.markdown("### 💡 How to use:")
        st.info("""
        1. 📄 Upload PDF academic papers
        2. 💬 Ask questions about the content
        3. 🤖 Get AI-powered answers with Ollama
        4. 📚 View sources and confidence scores
        """)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("💬 Ask Questions")
        
        # Question input with session state
        if 'question' not in st.session_state:
            st.session_state.question = ""
        
        question = st.text_area(
            "Enter your question about the academic papers:",
            value=st.session_state.question,
            placeholder="e.g., What are the main findings of this research? What methodology was used? What datasets were analyzed?",
            height=100,
            key="question_input"
        )
        
        col1_1, col1_2 = st.columns([3, 1])
        with col1_1:
            if st.button("Get Answer", type="primary", use_container_width=True):
                if question.strip():
                    with st.spinner("🔍 Searching through papers..." + (" 🤖 Generating AI answer..." if use_llm else "")):
                        start_time = time.time()
                        result = query_backend(question, top_k, use_llm)
                        response_time = time.time() - start_time
                    
                    # Display answer in an expandable section
                    with st.expander("🤖 Answer", expanded=True):
                        # Show LLM status and response time
                        if result.get("llm_used", False):
                            st.success(f"✅ AI Answer (took {response_time:.1f}s)")
                        else:
                            st.info(f"ℹ️ Semantic Search Result (took {response_time:.1f}s)")
                        
                        st.write(result["answer"])
                    
                    # Display confidence
                    confidence = result["confidence"]
                    st.subheader("📊 Confidence")
                    st.progress(confidence)
                    st.caption(f"Confidence Score: {confidence:.2f}")
                    
                    # Display sources
                    if result["sources"]:
                        st.subheader("📚 Sources Used")
                        for i, source in enumerate(result["sources"][:top_k], 1):
                            st.write(f"{i}. **{source}**")
                    else:
                        st.info("No specific sources referenced")
                        
                else:
                    st.warning("Please enter a question")
        
        with col1_2:
            if st.button("Clear", use_container_width=True):
                st.session_state.question = ""
                st.rerun()
    
    with col2:
        st.header("🎯 Sample Questions")
        
        sample_questions = [
            "What is the research methodology used?",
            "What are the main findings or conclusions?",
            "What datasets were used in this study?",
            "What are the limitations mentioned?",
            "What future work is suggested?",
            "Summarize the key contributions",
            "What problem does this research address?",
            "What evaluation metrics were used?"
        ]
        
        for q in sample_questions:
            if st.button(q, key=f"sample_{hash(q)}", use_container_width=True):
                st.session_state.question = q
                st.rerun()
        
        st.header("🚀 Features")
        st.markdown("""
        - **🤖 Ollama Integration**: Local LLM for intelligent answers
        - **🔍 Semantic Search**: AI-powered document retrieval
        - **📄 PDF Processing**: Automatic text extraction
        - **💾 Vector Database**: Fast similarity search
        - **📚 Source Attribution**: See which documents were used
        - **📊 Confidence Scoring**: Quality assessment
        """)

if __name__ == "__main__":
    main()