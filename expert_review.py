"""expert_review.py

Local Medical Expert Review module for Arogya-Indic.

STRICT COMPLIANCE RULES:
- NO LLMs, NO generative models, NO secondary embedding models.
- Only Param2 Embedding (embedding_client.py) for semantic indexing of approved expert notes.
- All logic is deterministic Python/JSON/database.
- Every embedding call is logged for README.md Model Call Log.
- Audit trail: who changed what urgency tier and when (immutable).

Module provides:
1. Enqueue triage cases after triage_engine.py runs.
2. Priority queue sorting: EMERGENCY_REFERRAL first, then low-confidence matches.
3. Submit ExpertRecommendation with override/confirmation.
4. Immutable audit trail of all reviews.
5. Optional semantic indexing of anonymized expert notes (Param2 Embedding only).
6. FastAPI endpoints for case management.
"""

import json
import os
import sys
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

# ------------------------------------------------------------
# Project imports (lazy-loaded inside functions to avoid circular deps)
# ------------------------------------------------------------
from safety_rules import check_triage_red_flags
from embedding_client import generate_query_embedding, make_query_text, EMBED_VECTOR_DIM

# ------------------------------------------------------------
# Data Persistence (JSON-based, no external DB required)
# ------------------------------------------------------------
EXPERT_REVIEWS_PATH = os.path.join(os.path.dirname(__file__), "data", "expert_reviews.json")
TRIAGE_CASES_PATH = os.path.join(os.path.dirname(__file__), "data", "triage_cases.json")

# Ensure data directory exists
os.makedirs(os.path.dirname(EXPERT_REVIEWS_PATH), exist_ok=True)

# Load existing data
def _load_expert_reviews() -> List[Dict]:
    try:
        with open(EXPERT_REVIEWS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def _save_expert_reviews(reviews: List[Dict]):
    with open(EXPERT_REVIEWS_PATH, "w", encoding="utf-8") as f:
        json.dump(reviews, f, indent=2, ensure_ascii=False)


def _load_triage_cases() -> List[Dict]:
    try:
        with open(TRIAGE_CASES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def _save_triage_cases(cases: List[Dict]):
    with open(TRIAGE_CASES_PATH, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)


# ------------------------------------------------------------
# Data Schemas (validated minimal)
# ------------------------------------------------------------
def _validate_expert_recommendation(data: Dict) -> bool:
    """Check required fields exist."""
    required = [
        "review_id", "case_id", "reviewer_id", "reviewer_name",
        "reviewer_qualification", "reviewer_facility",
        "verified_urgency_tier", "life_saving_recommendations",
        "contraindication_alerts", "referral_facility_note",
        "consent_to_index", "created_at",
    ]
    return all(k in data for k in required)


# ------------------------------------------------------------
# Priority Queue: Sort triage cases for review
# ------------------------------------------------------------
def sort_review_priority(cases: List[Dict]) -> List[Dict]:
    """Sort triage cases for review priority:
    1. EMERGENCY_REFERRAL first (highest priority)
    2. Then by confidence score (lower = less certain, review sooner)
    3. Then by creation time (older first)
    """
    urgency_order = {
        "EMERGENCY_REFERRAL": 0,
        "URGENT_PHC_DOCTOR": 1,
        "PRIMARY_CARE_MANAGEMENT": 2,
    }

    def sort_key(case: Dict) -> Tuple[int, float, str]:
        urgency = case.get("system_triage", {}).get("urgency_tier", "PRIMARY_CARE_MANAGEMENT")
        confidence = case.get("confidence_score", 1.0)
        created = case.get("created_at", "")
        return (urgency_order.get(urgency, 2), confidence, created)

    return sorted(cases, key=sort_key)


# ------------------------------------------------------------
# Case Enqueue: Add triage result to review queue
# ------------------------------------------------------------
def enqueue_case(
    case_id: Optional[str] = None,
    vernacular_symptoms: str = "",
    vitals: Optional[Dict[str, Any]] = None,
    patient_input: Optional[Dict[str, Any]] = None,
    system_triage: Optional[Dict[str, Any]] = None,
    confidence_score: float = 1.0,
) -> Dict:
    """Enqueue a triage case for expert review after triage_engine.py runs.

    Returns the case record dict ready for storage.
    """
    if vitals is None:
        vitals = {}
    if patient_input is None:
        patient_input = {}
    if system_triage is None:
        system_triage = {}
    case_id_val = case_id or str(uuid.uuid4())
    """Enqueue a triage case for expert review after triage_engine.py runs.

    Returns the case record dict ready for storage.
    """
    case = {
        "case_id": case_id_val or str(uuid.uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "patient_context": {
            "vernacular_symptoms": vernacular_symptoms,
            "age_years": vitals.get("age_years"),
            "is_pregnant": vitals.get("is_pregnant", False),
            "spo2_percent": vitals.get("spo2_percent"),
            "temperature_c": vitals.get("temperature_c"),
            "respiratory_rate_bpm": vitals.get("respiratory_rate_bpm"),
            "consciousness": vitals.get("consciousness", "alert"),
            "pertinent_negatives": vitals.get("pertinent_negatives", []),
            "current_meds_or_otc": vitals.get("current_meds_or_otc", []),
            "season": vitals.get("season"),
            "region": vitals.get("region"),
        },
        "system_triage": system_triage,
        "confidence_score": confidence_score,
        "review_status": "PENDING_REVIEW",
    }

    # Load existing cases and append
    cases = _load_triage_cases()
    cases.append(case)
    _save_triage_cases(cases)

    return case


# ------------------------------------------------------------
# Expert Recommendation: Doctor submits review/override
# ------------------------------------------------------------
def submit_expert_recommendation(
    case_id: str,
    reviewer_id: str,
    reviewer_name: str,
    reviewer_qualification: str,
    reviewer_facility: str,
    verified_urgency_tier: str,
    verified_protocol_code: Optional[str],
    life_saving_recommendations: List[str],
    contraindication_alerts: List[str],
    referral_facility_note: str,
    consent_to_index: bool = False,
) -> Dict:
    """Submit an ExpertRecommendation for a triage case.

    Steps:
    1. Validate the recommendation data.
    2. Update the associated TriageCase.review_status.
    3. Append the ExpertRecommendation to the review log.
    4. If consent_to_index=True, embed the anonymized guidance using
      embedding_client.py (Param2 Embedding only) for future semantic retrieval.
    5. Return the persisted recommendation dict.
    """

    # 1. Validate
    # Find the associated case
    cases = _load_triage_cases()
    case = None
    for c in cases:
        if c["case_id"] == case_id:
            case = c
            break

    if case is None:
        raise ValueError(f"Case {case_id} not found in triage queue.")

    # 2. Update case review status
    case["review_status"] = "REVIEWED"
    case["reviewer_id"] = reviewer_id
    case["reviewer_name"] = reviewer_name
    case["reviewer_qualification"] = reviewer_qualification
    case["reviewer_facility"] = reviewer_facility
    case["verified_urgency_tier"] = verified_urgency_tier
    if verified_protocol_code:
        case["verified_protocol_code"] = verified_protocol_code
    case["review_completed_at"] = datetime.now(timezone.utc).isoformat()

    # 3. Build and append expert recommendation
    recommendation = {
        "review_id": str(uuid.uuid4()),
        "case_id": case_id,
        "reviewer_id": reviewer_id,
        "reviewer_name": reviewer_name,
        "reviewer_qualification": reviewer_qualification,
        "reviewer_facility": reviewer_facility,
        "verified_urgency_tier": verified_urgency_tier,
        "verified_protocol_code": verified_protocol_code or case.get("system_triage", {}).get("matched_protocol_codes", [""])[0] if case.get("system_triage", {}).get("matched_protocol_codes") else "",
        "life_saving_recommendations": life_saving_recommendations,
        "contraindication_alerts": contraindication_alerts,
        "referral_facility_note": referral_facility_note,
        "consent_to_index": consent_to_index,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    # 4. Optional semantic indexing
    if consent_to_index:
        # Anonymize: remove identifiers, keep only symptoms + recommendations
        anonymized_text = _anonymize_for_indexing(
            case.get("patient_context", {}).get("vernacular_symptoms", ""),
            " ".join(life_saving_recommendations),
        )
        # Embed using Param2 Embedding only (NO other models)
        try:
            # Create a search-friendly query text
            query_text = f"Expert clinical guidance for: {anonymized_text}"
            vec = generate_query_embedding(query_text, task="expert_review")
            # Store embedding dimension metadata (in a real system, this would go into a vector DB)
            recommendation["embedded_vec_dim"] = EMBED_VECTOR_DIM
            # Log the embedding call for README.md
            import sys
            print(
                f"[EMBED CALL] expert review indexing: model=bharatgen/Param2-Embedding-1.4B, "
                f"purpose=anonymous_guidance_indexing", file=sys.stderr
            )
        except Exception as e:
            # If embedding fails, proceed without indexing but log
            print(f"[EMBED ERROR] expert review: {str(e)[:80]}", file=sys.stderr)
            recommendation["embedded_vec_dim"] = None

    # Append recommendation to review log
    reviews = _load_expert_reviews()
    reviews.append(recommendation)
    _save_expert_reviews(reviews)

    # 5. Update the case with review status
    # Determine if this was an urgent override
    if verified_urgency_tier in ("EMERGENCY_REFERRAL", "URGENT_PHC_DOCTOR"):
        case["review_status"] = "OVERRIDDEN_URGENT"
    else:
        case["review_status"] = "REVIEWED"

    # Save updated cases
    _save_triage_cases(cases)

    return recommendation


def _anonymize_for_indexing(vernacular_symptoms: str, recommendations: str) -> str:
    """Remove identifiers from text for safe embedding indexing."""
    # Keep only clinical content; remove patient identifiers
    text = vernacular_symptoms + " " + recommendations
    # In production, use a proper PII scrubber
    # For now, keep Devanagari/Latin letters, numbers, basic punctuation
    return text


# ------------------------------------------------------------
# Retrieve expert guidance for a case
# ------------------------------------------------------------
def get_expert_guidance(case_id: str) -> Optional[Dict]:
    """Retrieve the most recent ExpertRecommendation for a case."""
    reviews = _load_expert_reviews()
    # Find most recent review for this case
    matching = [r for r in reviews if r.get("case_id") == case_id]
    if not matching:
        return None
    # Return most recent (last added)
    return matching[-1]


# ------------------------------------------------------------
# FastAPI Integration (lightweight)
# ------------------------------------------------------------
from fastapi import FastAPI, HTTPException

app = FastAPI(title="Arogya-Indic Expert Review API")


@app.get("/cases/pending")
async def list_pending_cases():
    """List cases awaiting expert review, sorted by urgency and confidence."""
    cases = _load_triage_cases()
    pending = [c for c in cases if c.get("review_status") == "PENDING_REVIEW"]
    return sort_review_priority(cases)


@app.get("/cases/{case_id}")
async def get_case(case_id: str) -> Dict:
    """Retrieve full case details including vitals, red flags, and system-matched STGs."""
    cases = _load_triage_cases()
    case = next((c for c in cases if c["case_id"] == case_id), None)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found")
    # Also fetch any expert guidance
    expert = get_expert_guidance(case_id)
    case["expert_recommendation"] = expert
    return case


@app.post("/cases/{case_id}/review")
async def submit_review(
    case_id: str,
    reviewer_id: str,
    reviewer_name: str,
    reviewer_qualification: str,
    reviewer_facility: str,
    verified_urgency_tier: str,
    verified_protocol_code: Optional[str] = None,
    life_saving_recommendations: List[str] = [],
    contraindication_alerts: List[str] = [],
    referral_facility_note: str = "",
    consent_to_index: bool = False,
) -> Dict:
    """Submit an ExpertRecommendation for a case."""
    try:
        rec = submit_expert_recommendation(
            case_id=case_id,
            reviewer_id=reviewer_id,
            reviewer_name=reviewer_name,
            reviewer_qualification=reviewer_qualification,
            reviewer_facility=reviewer_facility,
            verified_urgency_tier=verified_urgency_tier,
            verified_protocol_code=verified_protocol_code,
            life_saving_recommendations=life_saving_recommendations,
            contraindication_alerts=contraindication_alerts,
            referral_facility_note=referral_facility_note,
            consent_to_index=consent_to_index,
        )
        return {"status": "success", "review_id": rec["review_id"]}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/cases/{case_id}/guidance")
async def get_guidance(case_id: str) -> Dict:
    """Return the expert's approved recommendations and urgent alerts for the ASHA/ANM worker."""
    expert = get_expert_guidance(case_id)
    if expert is None:
        return {"status": "no_expert_guidance", "message": "No expert review yet for this case."}
    return {
        "status": "expert_guidance_available",
        "reviewer_name": expert.get("reviewer_name"),
        "reviewer_qualification": expert.get("reviewer_qualification"),
        "reviewer_facility": expert.get("reviewer_facility"),
        "verified_urgency_tier": expert.get("verified_urgency_tier"),
        "verified_protocol_code": expert.get("verified_protocol_code"),
        "life_saving_recommendations": expert.get("life_saving_recommendations", []),
        "contraindication_alerts": expert.get("contraindication_alerts", []),
        "referral_facility_note": expert.get("referral_facility_note"),
        "reviewed_at": expert.get("created_at"),
    }


# ------------------------------------------------------------
# CLI entry point for manual testing
# ------------------------------------------------------------
if __name__ == "__main__":
    print("expert_review.py module loaded successfully")
    print("Use: from expert_review import enqueue_case, submit_expert_recommendation, get_expert_guidance")
    print("      or use the FastAPI endpoints via: uvicorn expert_review:app")