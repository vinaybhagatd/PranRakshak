"""Test the running triage system."""
import requests
import json

BASE = "http://localhost:8000"

print("=" * 60)
print("🧪 Arogya-Indic Local Triage Test")
print("=" * 60)

# Test 1: Red flag - SpO2 < 92%
print("\n1. Testing SpO2 < 92% red flag...")
r = requests.post(f"{BASE}/triage", json={
    "language": "en",
    "free_text": "adult with difficulty breathing",
    "vitals": {"age": 45, "spo2": 85.0, "convulsions": False, "chest_pain": False,
               "consciousness": "alert", "obstetric_bleeding": False}
})
d = r.json()
print(f"   Triage: {d['triage_level']} | Red Flag: {d['red_flag']} | Protocol: {d['protocol_code']}")
print(f"   Disclaimer: {d['disclaimer']}")
assert d['triage_level'] == 'RED', f"Expected RED, got {d['triage_level']}"
assert d['disclaimer'] == "Clinical Decision Support Only — Verify with PHC Medical Officer"
print("   ✅ PASS")

# Test 2: Normal case
print("\n2. Testing normal case...")
r = requests.post(f"{BASE}/triage", json={
    "language": "en",
    "free_text": "child with cough for 2 days",
    "vitals": {"age": 5, "fever_duration": 48, "spo2": 98.0, "convulsions": False,
               "chest_pain": False, "consciousness": "alert", "obstetric_bleeding": False}
})
d = r.json()
print(f"   Triage: {d['triage_level']} | Protocol: {d['protocol_code']} | Disclaimer: {d['disclaimer'][:60]}...")
assert d['triage_level'] in ('YELLOW', 'GREEN')
assert d['disclaimer'] is not None
print("   ✅ PASS")

# Test 3: Marathi language
print("\n3. Testing Marathi language...")
r = requests.post(f"{BASE}/triage", json={
    "language": "mr",
    "free_text": "बुखार व खांसी",
    "vitals": {"age": 5, "spo2": 98.0, "convulsions": False, "chest_pain": False,
               "consciousness": "alert", "obstetric_bleeding": False}
})
d = r.json()
has_marathi = bool(d.get('instructions_marathi'))
has_hindi = bool(d.get('instructions_hindi'))
print(f"   Marathi instructions: {'✅' if has_marathi else '❌'}")
print(f"   Hindi instructions: {'✅' if has_hindi else '❌'}")
assert has_marathi, "Expected Marathi instructions"
print("   ✅ PASS")

# Test 4: Hindi language
print("\n4. Testing Hindi language...")
r = requests.post(f"{BASE}/triage", json={
    "language": "hi",
    "free_text": "बुखार और खांसी",
    "vitals": {"age": 5, "spo2": 98.0, "convulsions": False, "chest_pain": False,
               "consciousness": "alert", "obstetric_bleeding": False}
})
d = r.json()
has_hindi = bool(d.get('instructions_hindi'))
print(f"   Hindi instructions: {'✅' if has_hindi else '❌'}")
assert has_hindi, "Expected Hindi instructions"
print("   ✅ PASS")

# Test 5: Convulsions red flag
print("\n5. Testing convulsions red flag...")
r = requests.post(f"{BASE}/triage", json={
    "language": "en",
    "free_text": "infant with fever and convulsions",
    "vitals": {"age": 1, "spo2": 96.0, "convulsions": True, "chest_pain": False,
               "consciousness": "lethargic", "obstetric_bleeding": False}
})
d = r.json()
print(f"   Triage: {d['triage_level']} | Red Flag: {d['red_flag']}")
assert d['triage_level'] == 'RED', f"Expected RED, got {d['triage_level']}"
assert d['red_flag'] == 'Convulsions'
print("   ✅ PASS")

print("\n" + "=" * 60)
print("🎉 All local tests PASSED!")
print("=" * 60)