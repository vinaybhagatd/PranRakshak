"""Test triage_api.py endpoints using FastAPI TestClient."""
import sys
sys.path.insert(0, r"C:\Users\LMTest\promotional\Vernacular Rural Clinical Triage System")

from triage_api import app, check_red_flags, VitalSigns, SymptomInput, TriageOutput
from fastapi.testclient import TestClient

client = TestClient(app)

# Test 1: Red flag - SpO2 < 92%
print("=" * 60)
print("🔬 Test 1: SpO2 < 92% red flag")
print("=" * 60)
vitals = VitalSigns(age=5, spo2=88.0)
red_flag = check_red_flags(vitals)
result = client.post("/triage", json={
    "language": "en",
    "free_text": "child with fever",
    "vitals": vitals.dict()
})
triage_level = result.json()["triage_level"]
protocol = result.json()["protocol_code"]
print(f"Red flag: {red_flag}")
print(f"Triage level: {triage_level}")
print(f"Protocol: {protocol}")
assert result.json()["triage_level"] == "RED", f"Expected RED, got {triage_level}"
print("✅ PASSED\n")

# Test 2: No red flags, normal case
print("=" * 60)
print("🔬 Test 2: Normal case, no red flags")
print("=" * 60)
vitals2 = VitalSigns(age=5, fever_duration=2, spo2=97.0)
result2 = client.post("/triage", json={
    "language": "en",
    "free_text": "child with cough for 2 days",
    "vitals": vitals2.dict()
})
triage_level2 = result2.json()["triage_level"]
protocol2 = result2.json()["protocol_code"]
english_actions = result2.json()["english_actions"]
disclaimer = result2.json()["disclaimer"]
print(f"Triage level: {triage_level2}")
print(f"Protocol: {protocol2}")
print(f"English actions (first 80 chars): {english_actions[:80]}...")
print(f"Disclaimer: {disclaimer}")
assert triage_level2 in ("GREEN", "YELLOW"), f"Expected GREEN/YELLOW, got {triage_level2}"
assert disclaimer == "Clinical Decision Support Only — Verify with PHC Medical Officer"
print("✅ PASSED\n")

# Test 3: Convulsions red flag
print("=" * 60)
print("🔬 Test 3: Convulsions red flag")
print("=" * 60)
vitals3 = VitalSigns(age=2, convulsions=True)
result3 = client.post("/triage", json={
    "language": "en",
    "free_text": "infant with fever and convulsions",
    "vitals": vitals3.dict()
})
print(f"Red flag: {result3.json()['red_flag']}")
print(f"Triage level: {result3.json()['triage_level']}")
assert result3.json()["triage_level"] == "RED"
print("✅ PASSED\n")

# Test 4: Chest pain red flag
print("=" * 60)
print("🔬 Test 4: Chest pain red flag")
print("=" * 60)
vitals4 = VitalSigns(age=45, chest_pain=True)
result4 = client.post("/triage", json={
    "language": "en",
    "free_text": "adult with chest pain",
    "vitals": vitals4.dict()
})
print(f"Red flag: {result4.json()['red_flag']}")
print(f"Triage level: {result4.json()['triage_level']}")
assert result4.json()["triage_level"] == "RED"
print("✅ PASSED\n")

# Test 5: Obstetric bleeding red flag
print("=" * 60)
print("🔬 Test 5: Obstetric bleeding red flag")
print("=" * 60)
vitals5 = VitalSigns(age=30, obstetric_bleeding=True)
result5 = client.post("/triage", json={
    "language": "en",
    "free_text": "post-partum woman with bleeding",
    "vitals": vitals5.dict()
})
print(f"Red flag: {result5.json()['red_flag']}")
print(f"Triage level: {result5.json()['triage_level']}")
assert result5.json()["triage_level"] == "RED"
print("✅ PASSED\n")

# Test 6: Marathi language output
print("=" * 60)
print("🔬 Test 6: Marathi language output")
print("=" * 60)
result6 = client.post("/triage", json={
    "language": "mr",
    "free_text": "बुखार व खांसी",
    "vitals": vitals2.dict()
})
has_marathi = result6.json()["instructions_marathi"] is not None
print(f"Has Marathi instructions: {has_marathi}")
assert has_marathi, "Expected Marathi instructions to be present"
print("✅ PASSED\n")

# Test 7: Hindi language output
print("=" * 60)
print("🔬 Test 7: Hindi language output")
print("=" * 60)
result7 = client.post("/triage", json={
    "language": "hi",
    "free_text": "बुखार और खांसी",
    "vitals": vitals2.dict()
})
has_hindi = result7.json()["instructions_hindi"] is not None
print(f"Has Hindi instructions: {has_hindi}")
assert has_hindi, "Expected Hindi instructions to be present"
print("✅ PASSED\n")

# Test 8: Unknown protocol fallback
print("=" * 60)
print("🔬 Test 8: Unknown protocol fallback")
print("=" * 60)
result8 = client.post("/triage", json={
    "language": "en",
    "free_text": "unknown rare symptom",
    "vitals": vitals2.dict()
})
print(f"Triage level: {result8.json()['triage_level']}")
print(f"Protocol: {result8.json()['protocol_code']}")
assert result8.json()["triage_level"] == "YELLOW"
print("✅ PASSED\n")

print("=" * 60)
print("🎉 All tests PASSED!")
print("=" * 60)