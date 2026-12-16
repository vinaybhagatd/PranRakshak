"""Debug sparse vector configuration for qdrant-client 1.20.1."""
from qdrant_client.models import SparseVectorParams, SparseIndexParams
import inspect

print("=== SparseVectorParams source ===")
try:
    print(inspect.getsource(SparseVectorParams))
except:
    print("Could not get source")

print("\n=== SparseIndexParams source ===")
try:
    print(inspect.getsource(SparseIndexParams))
except:
    print("Could not get source")

# Try creating instances
print("\n=== Creating SparseIndexParams ===")
sip = SparseIndexParams()
print(f"SparseIndexParams created: {sip}")

print("\n=== Creating SparseVectorParams ===")
svp = SparseVectorParams(index=sip)
print(f"SparseVectorParams created: {svp}")