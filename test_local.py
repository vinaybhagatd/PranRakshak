import requests

BASE = 'http://localhost:8000'

# Test 1
r = requests.post(f'{BASE}/triage', json={
    'language': 'en', 'free_text': 'adult with difficulty breathing',
    'vitals': {'age': 45, 'spo2': 85.0, 'convulsions': False, 'chest_pain': False,
               'consciousness': 'alert', 'obstetric_bleeding': False}
})
d = r.json()
t = d['triage_level']
f = d['red_flag']
print(f'1. SpO2 < 92% -> {t} (expected RED) | Flag: {f}')
assert t == 'RED'

# Test 2
r = requests.post(f'{BASE}/triage', json={
    'language': 'en', 'free_text': 'child with cough for 2 days',
    'vitals': {'age': 5, 'fever_duration': 48, 'spo2': 98.0, 'convulsions': False,
               'chest_pain': False, 'consciousness': 'alert', 'obstetric_bleeding': False}
})
d = r.json()
t = d['triage_level']
disc = d['disclaimer'][:50]
print(f'2. Normal case -> {t} (expected YELLOW/GREEN) | Disc: {disc}...')
assert t in ('YELLOW', 'GREEN')

# Test 3
r = requests.post(f'{BASE}/triage', json={
    'language': 'mr', 'free_text': 'बुखार व खांसी',
    'vitals': {'age': 5, 'spo2': 98.0, 'convulsions': False, 'chest_pain': False,
               'consciousness': 'alert', 'obstetric_bleeding': False}
})
d = r.json()
mar = bool(d.get('instructions_marathi'))
hin = bool(d.get('instructions_hindi'))
print(f'3. Marathi: {"OK" if mar else "FAIL"} | Hindi: {"OK" if hin else "FAIL"}')
assert mar

# Test 4
r = requests.post(f'{BASE}/triage', json={
    'language': 'hi', 'free_text': 'बुखार और खांसी',
    'vitals': {'age': 5, 'spo2': 98.0, 'convulsions': False, 'chest_pain': False,
               'consciousness': 'alert', 'obstetric_bleeding': False}
})
d = r.json()
hindi_ok = bool(d.get('instructions_hindi'))
print(f'4. Hindi instructions: {"OK" if hindi_ok else "FAIL"}')
assert hindi_ok

# Test 5
r = requests.post(f'{BASE}/triage', json={
    'language': 'en', 'free_text': 'infant with fever and convulsions',
    'vitals': {'age': 1, 'spo2': 96.0, 'convulsions': True, 'chest_pain': False,
               'consciousness': 'lethargic', 'obstetric_bleeding': False}
})
d = r.json()
t = d['triage_level']
f = d['red_flag']
print(f'5. Convulsions -> {t} (expected RED) | Flag: {f}')
assert t == 'RED' and f == 'Convulsions'

print('\nOK All local tests passed!')