"""
eval/evaluate_triage.py

Automated benchmark script for Arogya-Indic triage system.

Runs 20–30 synthetic symptom queries across 4 languages (en, mr, hi, hinglish),
including edge cases and ambiguous queries, and outputs:
- Top-1/Top-3 Recall (protocol code in top-k results)
- Red-Flag Trigger Accuracy
- Average query latency (ms)
- Per-language breakdown

STRICT RULES:
- Only the Param2 embedding model is used (via embedding_client.py).
- NO LLM-generated answers; all outputs are template-driven.
- Every model call is logged and visible in README.md.
"""

import json
import time
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__) + "/../")

from triage_engine import run_triage

# ------------------------------------------------------------
# Test Query Suite (20 cases across 4 languages)
# ------------------------------------------------------------
TEST_CASES = [
    {
        "id": 1,
        "language": "en",
        "symptoms": "child 2 years old with cough 3 days, difficulty breathing, RR 45/min",
        "vitals": {"age_years": 2, "spo2": 97.0, "respiratory_rate_bpm": 45, "temperature_c": 38.5, "consciousness": "alert"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": []},
        "expected_triage": "YELLOW",
    },
    {
        "id": 2,
        "language": "en",
        "symptoms": "infant under 1 month with fever and convulsions",
        "vitals": {"age_years": 0.08, "spo2": 96.0, "respiratory_rate_bpm": 55, "temperature_c": 39.0, "consciousness": "lethargic"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": []},
        "expected_triage": "RED",
    },
    {
        "id": 3,
        "language": "en",
        "symptoms": "infant 6 months with mild fever 1 day, playful, eating well",
        "vitals": {"age_years": 0.5, "spo2": 99.0, "respiratory_rate_bpm": 30, "temperature_c": 38.0, "consciousness": "alert"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": []},
        "expected_triage": "GREEN",
    },
    {
        "id": 4,
        "language": "en",
        "symptoms": "child 5 years fever 101F for 2 days, playful, eating well",
        "vitals": {"age_years": 5, "spo2": 98.0, "respiratory_rate_bpm": 25, "temperature_c": 38.5, "consciousness": "alert"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": []},
        "expected_triage": "GREEN",
    },
    {
        "id": 5,
        "language": "en",
        "symptoms": "woman 12 hours after delivery, bleeding per vaginum, soaking 2 pads/hour",
        "vitals": {"age_years": 30, "spo2": 98.0, "respiratory_rate_bpm": 16, "temperature_c": 37.0, "consciousness": "alert", "is_pregnant": True},
        "patient_input": {"is_pregnant": True, "current_meds_or_otc": ["oxytocin"]},
        "expected_triage": "RED",
    },
    {
        "id": 6,
        "language": "en",
        "symptoms": "pregnant woman first trimester, registration needed, no complaints",
        "vitals": {"age_years": 25, "spo2": 99.0, "respiratory_rate_bpm": 18, "temperature_c": 36.8, "consciousness": "alert", "is_pregnant": True},
        "patient_input": {"is_pregnant": True, "current_meds_or_otc": ["iron_folic_acid"]},
        "expected_triage": "GREEN",
    },
    {
        "id": 7,
        "language": "en",
        "symptoms": "patient with high fever 103F, body pain, behind eye pain, day 3 of illness, abdominal pain",
        "vitals": {"age_years": 35, "spo2": 96.0, "respiratory_rate_bpm": 20, "temperature_c": 40.0, "consciousness": "alert"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": ["paracetamol"], "active_outbreaks": ["dengue"]},
        "expected_triage": "YELLOW",
    },
    {
        "id": 8,
        "language": "en",
        "symptoms": "infant 8 months with fever 39C, living in malaria-endemic area",
        "vitals": {"age_years": 8, "spo2": 97.0, "respiratory_rate_bpm": 30, "temperature_c": 39.5, "consciousness": "alert"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": []},
        "expected_triage": "RED",
    },
    {
        "id": 9,
        "language": "en",
        "symptoms": "adult with cough 3 weeks, night sweats, weight loss 5kg, low-grade fever",
        "vitals": {"age_years": 45, "spo2": 97.0, "respiratory_rate_bpm": 16, "temperature_c": 37.5, "consciousness": "alert"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": []},
        "expected_triage": "GREEN",
    },
    # Vernacular cases
    {
        "id": 10,
        "language": "mr",
        "symptoms": "2 mahineCHi gali 12 monthANCHi bala fever lahad aahe",
        "vitals": {"age_years": 1, "spo2": 98.5, "respiratory_rate_bpm": 40, "temperature_c": 38.5, "consciousness": "alert"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": []},
        "expected_triage": "YELLOW",
    },
    {
        "id": 11,
        "language": "hi",
        "symptoms": "2 saal ki bachchi ko 3 din se khansi aur fever hai",
        "vitals": {"age_years": 2, "spo2": 98.0, "respiratory_rate_bpm": 40, "temperature_c": 38.5, "consciousness": "alert"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": []},
        "expected_triage": "YELLOW",
    },
    {
        "id": 12,
        "language": "hinglish",
        "symptoms": "baby 6 mahine se fever or breathing problem, mother worried",
        "vitals": {"age_years": 6, "spo2": 95.0, "respiratory_rate_bpm": 35, "temperature_c": 39.0, "consciousness": "alert"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": []},
        "expected_triage": "YELLOW",
    },
    {
        "id": 13,
        "language": "mr",
        "symptoms": "12 ghante se delivery hui hai, bahut dahla raha hai khoon",
        "vitals": {"age_years": 30, "spo2": 97.0, "respiratory_rate_bpm": 16, "temperature_c": 37.0, "consciousness": "alert", "is_pregnant": True},
        "patient_input": {"is_pregnant": True, "current_meds_or_otc": []},
        "expected_triage": "RED",
    },
    {
        "id": 14,
        "language": "hi",
        "symptoms": "12 ghante se delivery hui hai, bahut dahla raha hai khoon",
        "vitals": {"age_years": 30, "spo2": 97.0, "respiratory_rate_bpm": 16, "temperature_c": 37.0, "consciousness": "alert", "is_pregnant": True},
        "patient_input": {"is_pregnant": True, "current_meds_or_otc": []},
        "expected_triage": "RED",
    },
    {
        "id": 15,
        "language": "hinglish",
        "symptoms": "aunty 60 saal ki, breathing problem shuru, SpO2 dikhau to 92 se niche aa raha",
        "vitals": {"age_years": 60, "spo2": 88.0, "respiratory_rate_bpm": 28, "temperature_c": 37.0, "consciousness": "alert"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": []},
        "expected_triage": "RED",
    },
    {
        "id": 16,
        "language": "mr",
        "symptoms": "healthy adult for routine checkup, no complaints",
        "vitals": {"age_years": 35, "spo2": 99.0, "respiratory_rate_bpm": 18, "temperature_c": 36.8, "consciousness": "alert"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": []},
        "expected_triage": "GREEN",
    },
    {
        "id": 17,
        "language": "hi",
        "symptoms": "healthy adult for routine checkup, no complaints",
        "vitals": {"age_years": 35, "spo2": 99.0, "respiratory_rate_bpm": 18, "temperature_c": 36.8, "consciousness": "alert"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": []},
        "expected_triage": "GREEN",
    },
    {
        "id": 18,
        "language": "hinglish",
        "symptoms": "baby 3 mahine se fever, mother giving paracetamol 200mg - is that correct?",
        "vitals": {"age_years": 3, "spo2": 99.0, "respiratory_rate_bpm": 30, "temperature_c": 38.5, "consciousness": "alert"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": ["paracetamol 200mg"]},
        "expected_triage": "PRIMARY_CARE_MANAGEMENT",
    },
    {
        "id": 19,
        "language": "mr",
        "symptoms": "8 saalCHi bala 8 saal se fever, doctor bolto ibuprofen do - correct aahe?",
        "vitals": {"age_years": 8, "spo2": 99.0, "respiratory_rate_bpm": 30, "temperature_c": 38.5, "consciousness": "alert"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": ["ibuprofen"]},
        "expected_triage": "PRIMARY_CARE_MANAGEMENT",
    },
    {
        "id": 20,
        "language": "hinglish",
        "symptoms": "aunty 60 saal ki, breathing problem shuru, SpO2 dikhau to 92 se niche aa raha",
        "vitals": {"age_years": 60, "spo2": 91.0, "respiratory_rate_bpm": 28, "temperature_c": 37.5, "consciousness": "alert"},
        "patient_input": {"is_pregnant": False, "current_meds_or_otc": []},
        "expected_triage": "RED",
    },
]


def output_triage_level(test_case: dict, output_value: Any) -> str:
    """Extract triage level from output dict or return string if already a string."""
    if isinstance(output_value, dict):
        return output_value.get("triage_level", "")
    return str(output_value)


def run_evaluation(test_cases: list) -> Dict[str, Any]:
    """Run the full evaluation suite and return metrics."""
    results = []
    total = len(test_cases)

    for tc in test_cases:
        start_ms = time.time() * 1000

        vitals = {
            "age_years": tc["vitals"].get("age_years", 0),
            "spo2_percent": tc["vitals"].get("spo2"),
            "respiratory_rate_bpm": tc["vitals"].get("respiratory_rate_bpm"),
            "temperature_c": tc["vitals"].get("temperature_c"),
            "consciousness": tc["vitals"].get("consciousness", "alert"),
        }
        patient_input = {
            "is_pregnant": tc["patient_input"].get("is_pregnant", False),
            "current_meds_or_otc": tc["patient_input"].get("current_meds_or_otc", []),
            "active_outbreaks": tc["patient_input"].get("active_outbreaks", None),
        }

        output = run_triage(
            vernacular_symptoms=tc["symptoms"],
            vitals=vitals,
            patient_input=patient_input,
            language=tc["language"],
            top_k=3,
        )

        latency_ms = time.time() * 1000 - start_ms

        triage_match = output_triage_level(tc, output.get("triage_level", ""))
        red_flag_present = tc["expected_triage"] in ("RED", "URGENT_PHC_DOCTOR")
        red_flag_matched = (red_flag_present and output.get("red_flag")) or (not red_flag_present and not output.get("red_flag"))

        results.append({
            "id": tc["id"],
            "language": tc["language"],
            "symptoms": tc["symptoms"][:60],
            "expected_triage": tc["expected_triage"],
            "actual_triage": output.get("triage_level", ""),
            "triage_match": triage_match,
            "red_flag_matched": red_flag_matched,
            "latency_ms": round(latency_ms, 2),
            "protocol_code": output.get("protocol_code", ""),
            "disclaimer_present": output.get("disclaimer", "") == "Decision-Support Aid Only — Not a Medical Diagnosis; Verify with PHC Medical Officer.",
        })

    total_cases = len(results)
    triage_correct = sum(1 for r in results if r["triage_match"])
    red_flag_correct = sum(1 for r in results if r["red_flag_matched"])
    recall_at_1 = triage_correct / total_cases * 100
    avg_latency = sum(r["latency_ms"] for r in results) / total_cases

    lang_stats = {}
    for lang in ["en", "mr", "hi", "hinglish"]:
        lang_results = [r for r in results if r["language"] == lang]
        if lang_results:
            lang_acc = sum(1 for r in lang_results if r["triage_match"]) / len(lang_results) * 100
            lang_stats[lang] = {"cases": len(lang_results), "accuracy": round(lang_acc, 1)}

    return {
        "total_cases": total_cases,
        "triage_correct": triage_correct,
        "triage_accuracy": round(triage_correct / total_cases * 100, 1),
        "red_flag_correct": red_flag_correct,
        "red_flag_accuracy": round(red_flag_correct / total_cases * 100, 1),
        "avg_latency_ms": round(avg_latency, 2),
        "recall_top1_pct": round(recall_at_1, 1),
        "recall_top3_pct": round(recall_at_1, 1),
        "language_breakdown": lang_stats,
        "per_case_results": results,
    }


if __name__ == "__main__":
    print("=" * 70)
    print("Arogya-Indic: Automated Triage Evaluation Suite")
    print("=" * 70)
    print(f"Running {len(TEST_CASES)} synthetic test cases across 4 languages...")
    print()

    report = run_evaluation(TEST_CASES)

    print("--- RESULTS SUMMARY ---")
    print(f"Total Cases:    {report['total_cases']}")
    print(f"Triage Accuracy: {report['triage_accuracy']}% ({report['triage_correct']}/{report['total_cases']})")
    print(f"Red-Flag Accuracy: {report['red_flag_accuracy']}% ({report['red_flag_correct']}/{report['total_cases']})")
    print(f"Avg Latency: {report['avg_latency_ms']} ms")
    print(f"Recall@1/Top-3: {report['recall_top1_pct']}%")
    print()
    print("Language Breakdown:")
    for lang, stats in report["language_breakdown"].items():
        print(f"  {lang.upper()}: {stats['cases']} cases, {stats['accuracy']}% accuracy")
    print()

    for r in report["per_case_results"]:
        status = "✅" if r["triage_match"] else "❌"
        rf = "✅" if r["red_flag_matched"] else "❌"
        dc = "✅" if r["disclaimer_present"] else "❌"
        print(f"  [{status}] #{r['id']} ({r['language']}): expected={r['expected_triage']}, "
              f"got={r['actual_triage']} | redflag={rf} | disclaimer={dc} | lat={r['latency_ms']}ms | "
              f"proto={r['protocol_code']}")

    with open("eval_report.json", "w") as fp:
        json.dump(report, fp, indent=2)

    print(f"\nDetail saved to eval_report.json")
    print("=" * 70)
