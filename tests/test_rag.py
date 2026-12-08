from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_rag_sync_search_filter_and_reset() -> None:
    empty_status = client.get("/rag/status")
    assert empty_status.status_code == 200
    assert empty_status.json()["vector_backend"] == "faiss"

    chunks = [
        {
            "chunk_id": "prod_galon",
            "source_type": "PRODUCT",
            "source_id": "p1",
            "title": "Layanan & Harga: Isi Ulang Galon RO",
            "content": "Isi Ulang Galon RO 19L harganya Rp 6.000 per galon.",
            "embedding": [1.0, 0.0, 0.0, 0.0],
        },
        {
            "chunk_id": "hours_depot",
            "source_type": "HOURS",
            "source_id": "depot",
            "title": "Jam Operasional Depot",
            "content": "Depot buka Senin-Minggu pukul 07:00 - 20:00 WIB.",
            "embedding": [0.0, 1.0, 0.0, 0.0],
        },
        {
            "chunk_id": "faq_keluhan",
            "source_type": "FAQ",
            "source_id": "f1",
            "title": "FAQ: Galon bocor atau keluhan",
            "content": "Jika galon bocor atau rusak, hubungi admin untuk penggantian gratis.",
            "embedding": [0.0, 0.0, 1.0, 0.0],
        },
    ]

    synced = client.post("/rag/sync", json={"version_hash": "v1", "chunks": chunks})
    assert synced.status_code == 200
    assert synced.json()["indexed"] is True
    assert synced.json()["total_chunks"] == 3
    assert synced.json()["dimension"] == 4

    hit = client.post("/rag/search", json={"query_embedding": [0.98, 0.05, 0.0, 0.0], "top_k": 2})
    assert hit.status_code == 200
    payload = hit.json()
    assert payload["indexed"] is True
    assert payload["matches"][0]["chunk_id"] == "prod_galon"
    assert payload["matches"][0]["score"] > 0.9

    filtered = client.post(
        "/rag/search",
        json={"query_embedding": [0.98, 0.05, 0.0, 0.0], "top_k": 2, "source_types": ["FAQ"]},
    )
    assert filtered.status_code == 200
    assert len(filtered.json()["matches"]) == 1
    assert filtered.json()["matches"][0]["chunk_id"] == "faq_keluhan"

    mismatch = client.post("/rag/search", json={"query_embedding": [1.0, 0.0], "top_k": 2})
    assert mismatch.status_code == 400

    cleared = client.post("/rag/sync", json={"version_hash": "empty", "chunks": []})
    assert cleared.status_code == 200
    assert cleared.json()["indexed"] is False
    assert cleared.json()["total_chunks"] == 0
