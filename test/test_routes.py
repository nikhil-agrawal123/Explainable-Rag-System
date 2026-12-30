"""RAG and upload routes end to end, with models and storage stubbed."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api.auth import AuthenticatedUser, get_current_user
from app.api.routes import auth, ingestion, rag
from app.core.config import settings
from app.main import app
from app.pipeline import query_pipeline, stage_1_ingestion
from app.models.schemas import ExtractedMetadata
from test.test_bm25_retrieval import make_pipeline


class StubDecomposer:
    def decompose_query(self, query):
        return ["quantum", query]


class StubGenerator:
    def generate_answer(self, query, chunks, graph_text):
        assert "(A) rel (B) [" in graph_text
        return f"Answer [{chunks[0].chunk_id}]"


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(query_pipeline, "QueryDecompositionPipeline", StubDecomposer)
    monkeypatch.setattr(query_pipeline, "MultiQueryRetrievalPipeline", make_pipeline)
    monkeypatch.setattr(query_pipeline, "rerank", lambda query, chunks: chunks[:3])
    monkeypatch.setattr(rag, "GenerationEngine", StubGenerator)
    monkeypatch.setattr(settings, "VIZ_DIR", str(tmp_path / "viz"))
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    app.dependency_overrides[get_current_user] = lambda: AuthenticatedUser(email="a@example.com", user_id="u1")
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_rag_routes(client):
    query = {"query": "quantum entanglement"}

    result = client.post("/api/v3/query/", params=query).json()
    assert result["status"] == "success" and len(result["retrieved_chunks"]) == 3

    graph = client.post("/api/v3/visualize_graph/", params=query).json()
    assert graph["stats"]["edges"] == 3

    full = client.post("/api/v3/full_pipeline/", params=query).json()
    assert full["final_answer"] == "Answer [DOC_CH0]"
    assert full["knowledge_graph_stats"]["edges"] == 3
    assert full["trust_report"]["trust_metrics"]["total_citations"] == 1

    trust = client.post("/api/v3/score_trust/", params=query | {"final_answer": "x [DOC_CH0]"}).json()
    assert trust["trust_report"]["verification_status"] == "HIGH"


@pytest.mark.parametrize("route", ["query", "full_pipeline"])
def test_blank_query_is_rejected(client, route):
    assert client.post(f"/api/v3/{route}/", params={"query": "  "}).json() == {"error": "Query cannot be empty."}


def test_uploads_stay_in_the_user_directory(client, monkeypatch, tmp_path):
    seen = []

    class StubIngestion:
        async def process_document(self, path, user_id):
            seen.append(path)

        def transcribe_audio(self, path, user_id):
            seen.append(path)

    monkeypatch.setattr(ingestion, "IngestionPipeline", StubIngestion)
    client.post("/api/v3/ingest_pdf/", files={"files": ("../../evil.pdf", b"x")})
    client.post("/api/v3/ingest_audio/", files={"file": ("../../evil.mp3", b"x")})

    user_dir = tmp_path / "uploads" / "u1"
    assert seen == [str(user_dir / "evil.pdf"), str(user_dir / "evil.mp3")]


def test_audio_segments_are_stored(monkeypatch):
    saved = {}

    class Collection:
        def add(self, **kwargs):
            saved.update(kwargs)

    class Whisper:
        def transcribe(self, path):
            return {"segments": [{"id": 0, "text": " hello ", "start": 0, "end": 1.5}, {"id": 1, "text": " "}]}

    class Extractor:
        def extract_metadata(self, text):
            return ExtractedMetadata(entities=["Greeting"])

    pipeline = stage_1_ingestion.IngestionPipeline.__new__(stage_1_ingestion.IngestionPipeline)
    pipeline.db_collection, pipeline.model, pipeline.metadata_extractor = Collection(), Whisper(), Extractor()

    assert pipeline.transcribe_audio("talk.mp3", "u1")["chunks"] == 1
    assert (saved["ids"], saved["documents"]) == (["talk_CH0"], ["hello"])
    assert saved["metadatas"][0]["end_time"] == 1.5


def test_login_reads_the_body_and_ignores_the_url(client, monkeypatch):
    class Supabase:
        class auth:
            @staticmethod
            def sign_in_with_password(credentials):
                assert credentials == {"email": "a@example.com", "password": "pw"}
                return SimpleNamespace(user=SimpleNamespace(id="u1"))

    monkeypatch.setattr(auth, "supabase", Supabase)
    credentials = {"email": "a@example.com", "password": "pw"}

    assert client.post("/api/v3/login/", json=credentials).json()["access_token"]
    assert client.post("/api/v3/login/", params=credentials).status_code == 422
    assert client.post("/api/v3/signup", params=credentials | {"first_name": "A", "last_name": "B"}).status_code == 422


def test_documents_lists_only_the_users_own(client, monkeypatch):
    class Collection:
        def get(self, where, include):
            assert where == {"user_id": "u1"}
            return {"metadatas": [{"document_id": "B", "source": "B.pdf"}, {"document_id": "A", "source": "A.pdf"},
                                  {"document_id": "B", "source": "B.pdf"}]}

    monkeypatch.setattr(ingestion.ChromaClient, "get_collection", lambda: Collection())

    assert client.get("/api/v3/documents/").json() == {"documents": [
        {"document_id": "A", "source": "A.pdf", "chunks": 1},
        {"document_id": "B", "source": "B.pdf", "chunks": 2},
    ]}
