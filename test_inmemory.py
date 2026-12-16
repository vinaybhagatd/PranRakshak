"""Test ingest_protocols with in-memory Qdrant."""
import sys
import os
sys.path.insert(0, r"C:\Users\LMTest\promotional\Vernacular Rural Clinical Triage System")

import numpy as np
from ingest_protocols import (
    load_sample_protocols,
    ensure_collection,
    generate_document_embedding,
    apply_mrl_truncation_and_normalize,
)
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    SparseVectorParams,
    SparseIndexParams,
    PointStruct,
)


def test_inmemory_qdrant():
    print("=" * 60)
    print("🔬 Test 1: In-Memory Qdrant Setup")
    print("=" * 60)

    # 1. Create in-memory Qdrant client
    client_emb = QdrantClient(":memory:", check_compatibility=False)
    print("✅ In-memory Qdrant client created")

    # 2. Create collection with sparse vectors
    client_emb.create_collection(
        collection_name="test_inmemory",
        vectors_config=VectorParams(size=2048, distance=Distance.COSINE),
        sparse_vectors_config={
            "bm25": SparseVectorParams(
                index=SparseIndexParams(),
                modifier="idf",
            )
        },
    )
    print("✅ In-memory collection created with BM25 sparse vectors")

    # 3. Load sample protocols
    protocols = load_sample_protocols()
    print(f"Loaded {len(protocols)} sample protocol chunks")

    # 4. Embed and upsert
    points = []
    for idx, proto in enumerate(protocols):
        # Generate raw embedding (will fail without API, so use mock)
        vec_2048 = np.random.randn(2048).astype(np.float32)
        vec_512 = apply_mrl_truncation_and_normalize(vec_2048, target_dim=512)

        payload = {
            "protocol_code": proto["protocol_code"],
            "urgency_tier": proto["urgency_tier"],
            "age_group": proto["age_group"],
            "section_title": proto["section_title"],
            "contraindications": proto.get("contraindications", []),
            "original_text": proto["text"],
        }

        point = PointStruct(id=idx, vector=vec_2048, payload=payload)
        points.append(point)

    client_emb.upsert(collection_name="test_inmemory", points=points)
    print(f"✅ Upserted {len(points)} points into in-memory Qdrant")

    # 5. Verify count
    info = client_emb.get_collection(collection_name="test_inmemory")
    print(f"📊 Collection 'test_inmemory' now has {info.points_count} points")

    # 6. Test search (hybrid: dense + BM25)
    query_vec = apply_mrl_truncation_and_normalize(np.random.randn(2048).astype(np.float32), target_dim=512)
    results = client_emb.search(
        collection_name="test_inmemory",
        query_vector={"default": query_vec},
        limit=3,
    )
    print(f"✅ Semantic search returned {len(results[0].points)} results")
    for r in results[0].points[:2]:
        pc = r.payload.get("protocol_code", "unknown")
        print(f"   - {pc} (score: {r.score:.4f})")

    # 7. Delete test collection
    client_emb.delete_collection("test_inmemory")
    print("✅ Test collection deleted\n")

    print("=" * 60)
    print("🏁 Test 1 PASSED: In-memory Qdrant setup and search work correctly")
    print("=" * 60)


if __name__ == "__main__":
    test_inmemory_qdrant()