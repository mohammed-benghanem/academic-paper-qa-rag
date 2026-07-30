import json


def parse_sse_events(body: str) -> list[dict]:
    events = []
    for frame in body.strip("\n").split("\n\n"):
        if not frame.strip():
            continue
        lines = frame.splitlines()
        event_type = lines[0].removeprefix("event: ")
        data = json.loads(lines[1].removeprefix("data: "))
        events.append({"type": event_type, **data})
    return events


def test_health_check(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["reranker_available"] is True
    assert data["llm_provider"] == "fake-provider"
    assert data["llm_available"] is True
    assert data["llm_model"] == "fake-model"


def test_query_with_no_documents_returns_empty_answer(client):
    response = client.post("/query", json={"question": "What is the study about?"})
    assert response.status_code == 200
    data = response.json()
    assert data["sources"] == []
    assert data["confidence"] == 0.0


def test_query_rejects_empty_question(client):
    response = client.post("/query", json={"question": ""})
    assert response.status_code == 422


def test_upload_rejects_non_pdf(client):
    response = client.post(
        "/upload", files={"file": ("notes.txt", b"hello world", "text/plain")}
    )
    assert response.status_code == 400


def test_upload_rejects_empty_file(client):
    response = client.post("/upload", files={"file": ("paper.pdf", b"", "application/pdf")})
    assert response.status_code == 400


def test_upload_then_query_and_list_and_delete(client):
    upload_response = client.post(
        "/upload", files={"file": ("paper.pdf", b"%PDF-fake-bytes", "application/pdf")}
    )
    assert upload_response.status_code == 200
    upload_data = upload_response.json()
    assert upload_data["status"] == "success"
    assert upload_data["chunks_created"] >= 1

    list_response = client.get("/documents")
    assert list_response.status_code == 200
    documents = list_response.json()
    assert any(doc["source"] == "paper.pdf" for doc in documents)

    query_response = client.post("/query", json={"question": "What did the paper find?"})
    assert query_response.status_code == 200
    query_data = query_response.json()
    assert any(source["source"] == "paper.pdf" for source in query_data["sources"])
    assert query_data["reranked"] is True
    assert query_data["hybrid"] is True
    assert query_data["sources"][0]["rerank_score"] is not None
    assert "bm25_score" in query_data["sources"][0]

    delete_response = client.delete("/documents/paper.pdf")
    assert delete_response.status_code == 200
    assert delete_response.json()["chunks_deleted"] == 1

    missing_delete_response = client.delete("/documents/paper.pdf")
    assert missing_delete_response.status_code == 404


def test_query_with_reranker_disabled_reflects_in_response(client):
    client.post("/upload", files={"file": ("paper.pdf", b"%PDF-fake-bytes", "application/pdf")})

    response = client.post(
        "/query", json={"question": "What did the paper find?", "use_reranker": False}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["reranked"] is False
    assert all(source["rerank_score"] is None for source in data["sources"])


def test_query_with_hybrid_disabled_reflects_in_response(client):
    client.post("/upload", files={"file": ("paper.pdf", b"%PDF-fake-bytes", "application/pdf")})

    response = client.post(
        "/query", json={"question": "What did the paper find?", "use_hybrid": False}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["hybrid"] is False


def test_query_stream_emits_metadata_then_tokens_then_done(client):
    client.post("/upload", files={"file": ("paper.pdf", b"%PDF-fake-bytes", "application/pdf")})

    response = client.post("/query/stream", json={"question": "What did the paper find?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = parse_sse_events(response.text)
    assert events[0]["type"] == "metadata"
    assert events[0]["sources"][0]["source"] == "paper.pdf"
    assert events[-1]["type"] == "done"

    token_events = [e for e in events if e["type"] == "token"]
    assert token_events
    full_answer = "".join(e["text"] for e in token_events)
    assert full_answer == "Fake answer to: What did the paper find?"
