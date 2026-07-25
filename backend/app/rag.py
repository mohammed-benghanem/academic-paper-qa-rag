import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Tuple, Dict, Any
import os
import logging
import PyPDF2
import io
import hashlib
import re
import ollama
import requests
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AcademicRAGSystem:
    def __init__(self, persist_directory: str = "./chroma_db"):
        self.persist_directory = persist_directory
        self.embedding_model = None
        self.chroma_client = None
        self.collection = None
        self.ollama_available = False
        self.ollama_client = None
        self.available_models = []
        
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize all components of the RAG system"""
        try:
            # Initialize embedding model
            logger.info("Loading sentence transformer model...")
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            
            # Initialize ChromaDB
            logger.info("Initializing ChromaDB...")
            self.chroma_client = chromadb.PersistentClient(path=self.persist_directory)
            
            # Create or get collection
            self.collection = self.chroma_client.get_or_create_collection(
                name="academic_papers",
                metadata={"description": "Academic papers for Q&A system"}
            )
            
            # Initialize Ollama
            self._initialize_ollama()
            
            logger.info("✅ RAG system initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing RAG system: {e}")
            raise
    
    def _initialize_ollama(self):
        """Initialize Ollama client and check availability"""
        try:
            # Check if Ollama is running
            response = requests.get('http://localhost:11434/api/tags', timeout=10)
            if response.status_code == 200:
                self.ollama_available = True
                self.ollama_client = ollama.Client(host='http://localhost:11434')
                
                # List available models
                models_data = response.json().get('models', [])
                self.available_models = [model['name'] for model in models_data]
                
                if self.available_models:
                    logger.info(f"✅ Ollama is available. Models: {self.available_models}")
                else:
                    logger.warning("Ollama is running but no models found")
                    self.ollama_available = False
            else:
                logger.warning("Ollama is not running on localhost:11434")
                self.ollama_available = False
                
        except Exception as e:
            logger.warning(f"Ollama not available: {e}")
            self.ollama_available = False
    
    def extract_text_from_pdf(self, pdf_file) -> str:
        """Extract text from PDF file"""
        try:
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(pdf_file))
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            logger.error(f"Error extracting text from PDF: {e}")
            raise
    
    def chunk_text(self, text: str, chunk_size: int = 512, overlap: int = 50) -> List[str]:
        """Split text into overlapping chunks"""
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence.split())
            if current_length + sentence_length > chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = current_chunk[-2:]
                current_length = sum(len(s.split()) for s in current_chunk)
            
            current_chunk.append(sentence)
            current_length += sentence_length
        
        if current_chunk:
            chunks.append(" ".join(current_chunk))
            
        return chunks if chunks else [text]
    
    def add_documents(self, documents: List[Dict[str, Any]]):
        """Add documents to the vector database"""
        try:
            texts = []
            metadatas = []
            ids = []
            
            for doc in documents:
                text = doc["text"]
                metadata = doc["metadata"]
                doc_id = doc["id"]
                
                chunks = self.chunk_text(text)
                
                for i, chunk in enumerate(chunks):
                    texts.append(chunk)
                    metadatas.append({
                        **metadata,
                        "chunk_id": i,
                        "total_chunks": len(chunks),
                        "source": metadata.get('source', 'Unknown')
                    })
                    chunk_hash = hashlib.md5(f"{doc_id}_{i}".encode()).hexdigest()
                    ids.append(chunk_hash)
            
            if texts:
                embeddings = self.embedding_model.encode(texts).tolist()
                
                self.collection.add(
                    embeddings=embeddings,
                    documents=texts,
                    metadatas=metadatas,
                    ids=ids
                )
                logger.info(f"✅ Added {len(texts)} chunks from {len(documents)} documents")
                
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            raise
    
    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, Dict]]:
        """Search for relevant documents"""
        try:
            query_embedding = self.embedding_model.encode([query]).tolist()
            
            results = self.collection.query(
                query_embeddings=query_embedding,
                n_results=top_k
            )
            
            documents = results['documents'][0]
            metadatas = results['metadatas'][0]
            
            return list(zip(documents, metadatas))
            
        except Exception as e:
            logger.error(f"Error searching: {e}")
            return []
    
    def generate_answer_with_ollama(self, question: str, context: List[str]) -> str:
        """Generate answer using Ollama LLM"""
        try:
            if not self.available_models:
                return self.generate_simple_answer(question, context)
            
            model = self.available_models[0]  # Use first available model
            
            # Prepare context
            context_text = "\n\n".join([f"Source {i+1}: {doc}" for i, doc in enumerate(context)])
            
            # Create optimized prompt for academic Q&A
            system_prompt = """You are an expert academic research assistant. Your task is to provide accurate, comprehensive answers based ONLY on the provided context from academic papers.

IMPORTANT GUIDELINES:
1. Answer using ONLY the information from the provided context
2. If the context doesn't contain relevant information, clearly state: "Based on the provided documents, I cannot find specific information about this topic."
3. Provide well-structured, comprehensive answers
4. Use academic tone and proper formatting
5. When possible, reference which source contained the information
6. Do not add any information not present in the context
7. If the question is complex, break down the answer into logical sections"""

            prompt = f"""CONTEXT FROM ACADEMIC PAPERS:
{context_text}

QUESTION: {question}

Based strictly on the context above, please provide a comprehensive answer:"""
            
            # Generate response
            response = self.ollama_client.generate(
                model=model,
                prompt=prompt,
                system=system_prompt,
                options={
                    'temperature': 0.3,
                    'top_k': 40,
                    'top_p': 0.9,
                    'num_predict': 1024  # Longer responses for academic content
                }
            )
            
            return response['response']
            
        except Exception as e:
            logger.error(f"Error generating answer with Ollama: {e}")
            return self.generate_simple_answer(question, context)
    
    def generate_simple_answer(self, question: str, context: List[str]) -> str:
        """Generate simple extractive answer (fallback)"""
        if not context:
            return "I couldn't find relevant information in the uploaded documents to answer this question."
        
        # Create a comprehensive response
        context_summary = "\n".join([f"• {doc[:250]}..." for doc in context])
        
        response = f"""**Based on semantic search of your academic papers:**

**Question:** {question}

**Relevant information found:**
{context_summary}

**Summary:** The system has retrieved the most relevant sections from your academic papers. For more detailed, AI-powered answers, ensure Ollama is running with the llama2 model."""
        
        return response
    
    def query(self, question: str, top_k: int = 3, use_llm: bool = True) -> Dict[str, Any]:
        """Main query function"""
        try:
            # Search for relevant documents
            search_results = self.search(question, top_k)
            
            if not search_results:
                return {
                    "answer": "No relevant information found in the knowledge base. Please upload some academic papers (PDFs) first.",
                    "sources": [],
                    "confidence": 0.0,
                    "llm_used": False
                }
            
            # Extract documents and sources
            documents = [doc for doc, _ in search_results]
            sources = list(set([meta.get('source', 'Unknown') for _, meta in search_results]))
            
            # Generate answer
            if use_llm and self.ollama_available and self.available_models:
                answer = self.generate_answer_with_ollama(question, documents)
                llm_used = True
            else:
                answer = self.generate_simple_answer(question, documents)
                llm_used = False
            
            # Calculate confidence score
            confidence = min(1.0, len(documents) / top_k)
            
            return {
                "answer": answer,
                "sources": sources,
                "confidence": confidence,
                "llm_used": llm_used
            }
            
        except Exception as e:
            logger.error(f"Error in query: {e}")
            return {
                "answer": f"Error processing query: {str(e)}",
                "sources": [],
                "confidence": 0.0,
                "llm_used": False
            }

    def get_document_count(self) -> int:
        """Get the number of documents in the collection"""
        try:
            return self.collection.count()
        except:
            return 0
    
    def get_available_models(self) -> List[str]:
        """Get list of available Ollama models"""
        return self.available_models