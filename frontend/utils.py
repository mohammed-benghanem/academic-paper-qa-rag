import requests

BACKEND_URL = "http://localhost:8000"

def upload_paper(file):
    """Upload paper to backend"""
    files = {"file": (file.name, file.getvalue(), "application/pdf")}
    response = requests.post(f"{BACKEND_URL}/upload", files=files)
    return response.json()

def query_papers(question, paper_id=None):
    """Send query to backend"""
    payload = {"question": question, "paper_id": paper_id}
    response = requests.post(f"{BACKEND_URL}/query", json=payload)
    return response.json()

def get_papers():
    """Get list of processed papers"""
    response = requests.get(f"{BACKEND_URL}/papers")
    return response.json()