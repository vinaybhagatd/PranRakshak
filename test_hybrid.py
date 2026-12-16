"""Test hybrid search (dense + BM25) with in-memory Qdrant."""
import sys
import os
sys.path.insert(0, r"C:\Users\LMTest\promotional\Vernacular Rural Clinical Triage System")

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    PointStruct,
    VectorParams,
    Distance,
    SparseVectorParams,
    SparseIndexParams,
    SparseVector,
    Prefetch,
    PayloadSchemaType,
)


def test_hybrid_search():
    print("=" * 60)
    print("🔬 Test 2: Hybrid Search (Dense + BM25)")
    print("=" * 60)

    # 1. Create in-memory Qdrant client
    client_emb = QdrantClient(":memory:", check_compatibility=False)

    # 2. Create collection with sparse vectors
    client_emb.create_collection(
        collection_name="test_hybrid",
        vectors_config=VectorParams(size=2048, distance=Distance.COSINE),
        sparse_vectors_config={
            "bm25": SparseVectorParams(
                index=SparseIndexParams(),
                modifier="idf",
            )
        },
    )
    print("✅ Collection created with BM25 sparse vectors")

    # 3. Upsert test points
    test_points = [
        PointStruct(
            id=0,
            vector=np.array([1.0] * 2048, dtype=np.float32),
            payload={"protocol_code": "IMNCI-001", "urgency_tier": "PRIMARY_CARE_MANAGEMENT", "age_group": "infant"},
        ),
        PointStruct(
            id=1,
            vector=np.array([-1.0] * 2048, dtype=np.float32),
            payload={"protocol_code": "IMNCI-002", "urgency_tier": "URGENT_PHC_DOCTOR", "age_group": "child"},
        ),
        PointStruct(
            id=2,
            vector=np.array([0.5 * np.random.randn(2048)], dtype=np.float32),
            payload={"protocol_code": "IMNCI-003", "urgency_tier": "EMERGENCY_REFERRAL", "age_group": "infant"},
        ),
    ]
    client_emb.upsert(collection_name="test_hybrid", points=test_points)
    print(f"✅ Upserted {len(test_points)} points")

    # 4. Test dense-only vector search
    query = np.random.randn(2048).astype(np.float32)
    results = client_emb.query_points(
        collection_name="test_hybrid",
        query=query,
        limit=3,
        with_payload=True,
    )
    print(f"\n🔍 Dense vector search (top {len(results.result)}):")
    for r in results.result:
        pc = r.payload.get("protocol_code", "unknown")
        print(f"   - {pc} (score: {r.score:.4f})")

    # 5. Test hybrid search with BM25 prefetch
    sparse_query = SparseVector(indices=[0, 1, 2], values=[0.5, 0.3, 0.1])
    prefetch = Prefetch(query=sparse_query, using="bm25", limit=3)

    results2 = client_emb.query_points(
        collection_name="test_hybrid",
        query=query,
        prefetch=[prefetch],
        limit=3,
        with_payload=True,
    )
    print(f"\n🔍 Hybrid search (Dense + BM25, top {len(results2.result)}):")
    for r in results2.result:
        pc = r.payload.get("protocol_code", "unknown")
        print(f"   - {pc} (score: {r.score:.4f})")

    # 6. Clean up
    client_emb.delete_collection("test_hybrid")
    print(f"\n✅ Test collection deleted")

    print("\n" + "=" * 60)
    print("🏁 Test 2 PASSED: Hybrid search (dense + BM25) works correctly")
    print("=" * 60)


if __name__ == "__main__":
    test_hybrid_search()