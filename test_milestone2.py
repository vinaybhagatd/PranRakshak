"""Test script for Milestone 2 ingestion pipeline."""
import sys
import os
sys.path.insert(0, r"C:\Users\LMTest\promotional\Vernacular Rural Clinical Triage System")

from ingest_protocols import (
    load_sample_protocols,
    ensure_collection,
    generate_document_embedding,
    generate_query_embedding,
    apply_mrl_truncation_and_normalize,
    ingest_protocols,
)

print("=" * 60)
print("🔬 Milestone 2: Testing Ingestion Pipeline")
print("=" * 60)

# 1. Load sample protocols
protocols = load_sample_protocols()
print(f"\n1. Loaded {len(protocols)} sample protocol chunks")
for p in protocols:
    print(f"   - {p['protocol_code']} | {p['urgency_tier']} | {p['age_group']}")

# 2. Test ensure_collection
print("\n2. Ensuring Qdrant collection...")
try:
    ensure_collection("vernacular_triage")
    print("   ✅ Collection created successfully")
except Exception as e:
    print(f"   ❌ Collection creation failed: {e}")

# 3. Test document embedding generation
print("\n3. Testing document embedding generation...")
try:
    proto_text = protocols[0]["text"]
    vec_2048 = generate_document_embedding(proto_text)
    print(f"   ✅ Document embedding shape: {vec_2048.shape}")
    print(f"   ✅ First 5 dims: {vec_2048[:5]}")
except Exception as e:
    print(f"   ❌ Document embedding failed: {e}")

# 4. Test MRL truncation + L2 normalization
print("\n4. Testing MRL truncation + L2 normalization...")
try:
    vec_512 = apply_mrl_truncation_and_normalize(vec_2048, MRL_DIM=512)
    print(f"   ✅ Truncated+normalized shape: {vec_512.shape}")
    norm = float(np.linalg.norm(vec_512))
    print(f"   ✅ L2 norm after normalization: {norm:.6f} (should be ~1.0)")
except NameError:
    print("   ⚠️  Skipped - vec_2048 not defined (embedding test failed)")
except Exception as e:
    print(f"   ❌ MRL truncation failed: {e}")

# 5. Test query embedding (asymmetric protocol)
print("\n5. Testing query embedding with asymmetric protocol...")
try:
    query_text = "infant with fever and convulsions"
    vec_query = generate_query_embedding(query_text, task="triage")
    print(f"   ✅ Query embedding shape: {vec_query.shape}")
    print(f"   ✅ Instructed input: 'Instruct: triage\nQuery: {query_text}'")
except Exception as e:
    print(f"   ❌ Query embedding failed: {e}")

# 6. Test full ingestion
print("\n6. Testing full ingestion pipeline...")
try:
    ingest_protocols(collection_name="vernacular_triage", protocols=protocols)
    print("   ✅ Full ingestion completed successfully")
except Exception as e:
    print(f"   ❌ Full ingestion failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("🏁 Milestone 2 test complete")
print("=" * 60)