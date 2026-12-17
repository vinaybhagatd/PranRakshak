"""
triage_engine.py

End-to-end triage pipeline for Arogya-Indic.

COMPETITION RULES STRICTLY FOLLOWED:
- ONLY BharatGen Param2-Embedding model used (NO other LLMs, no generative AI).
- Deterministic red-flag engine runs BEFORE any vector search / embedding.
- All embedding model calls are explicit and logged.
- Output carries mandatory non-LLM disclaimer.
- Template-based vernacular rendering (no genAI text generation).
- Local Medical Expert Review integrated: case enqueue, expert override, audit trail,
  and optional Param2 Embedding indexing of anonymized expert guidance.

IMPORTANT:
- Every new API call to Param2 Embedding must be documented in README.md under
  "Model Call Log".
- NO other AI models are used at runtime.
"""

import json
import os
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
# Competition rule: ONLY BharatGen Param2-Embedding-1.4B is used.
# Matryoshka MRL truncation from 2048d → 512d with L2 re-normalization.
# Confidence-gated fallback threshold: if semantic similarity falls below this,
# the system refuses to guess and directs the frontline worker to a PHC Medical Officer.
CONFIDENCE_THRESHOLD = 0.55  # cosine similarity threshold for "low confidence" flag

# ------------------------------------------------------------
# Project-local imports
# ------------------------------------------------------------
from embedding_client import (
    generate_query_embedding,
    generate_document_embedding,
    make_query_text,
    make_document_text,
    EMBED_VECTOR_DIM,
)
from safety_rules import check_triage_red_flags
from expert_review import (
    enqueue_case,
    submit_expert_recommendation,
    get_expert_guidance,
    sort_review_priority,
    EXPERT_REVIEWS_PATH,
    TRIAGE_CASES_PATH,
)

# ------------------------------------------------------------
# Attempt to load protocols from data/protocols.json
# ------------------------------------------------------------
PROTOCOLS_PATH = os.path.join(os.path.dirname(__file__), "data", "protocols.json")
try:
    with open(PROTOCOLS_PATH, "r", encoding="utf-8") as f:
        PROTOCOLS = json.load(f)
except FileNotFoundError:
    PROTOCOLS = {"protocols": []}

# ------------------------------------------------------------
# Non-LLM Template Library (NO genAI text generation)
# ------------------------------------------------------------

# Language templates — English, Marathi, Hindi. Templates are pre-built;
# only the variables (protocol_code, action_steps, etc.) are substituted.
ENGLISH_TEMPLATE = """
Triage Result: {triage_level}

Protocol Code: {protocol_code}

Clinical Actions:
{action_lines}

Red Flag: {red_flag_text if red_flag_text else "None identified"}

Disclaimer: Decision-Support Aid Only — Not a Medical Diagnosis; Verify with PHC Medical Officer.
"""

MARATHI_TEMPLATE = """
ट्रायज परिणाम: {triage_level}

प्रोटोकॉल कोड: {protocol_code}

नैदानिक कार्यवाही:
{action_lines}

लाल ध्वज: {red_flag_text if red_flag_text else "नाहीता"}

अभिलाष: Clinical Decision-Support Only — Verify with PHC Medical Officer.
"""

HINDI_TEMPLATE = """
त्रियाज परिणाम: {triage_level}

प्रोटोकॉल कोड: {protocol_code}

नैदानिक कार्यवाही:
{action_lines}

लाल ध्वज: {red_flag_text if red_flag_text else 'नहीं'}

अभिलाष: Decision-Support Aid Only — Verify with PHC Medical Officer.
"""


# ------------------------------------------------------------
# Template Rendering (template-substitution only, no AI generation)
# ------------------------------------------------------------


def render_english(triage_output: Dict[str, Any]) -> str:
    action_lines = "\n".join(f"- {a}" for a in triage_output.get("action_steps", []))
    return ENGLISH_TEMPLATE.format(
        triage_level=triage_output["triage_level"],
        protocol_code=triage_output["protocol_code"],
        action_lines=action_lines,
        red_flag_text=triage_output.get("red_flag", "") or "None identified",
    )


def render_marathi(triage_output: Dict[str, Any]) -> str:
    action_lines = "\n".join(f"- {a}" for a in triage_output.get("action_steps", []))
    return MARATHI_TEMPLATE.format(
        triage_level=triage_output["triage_level"],
        protocol_code=triage_output["protocol_code"],
        action_lines=action_lines,
        red_flag_text=triage_output.get("red_flag", "") or "नाहीता",
    )


def render_hindi(triage_output: Dict[str, Any]) -> str:
    action_lines = "\n".join(f"- {a}" for a in triage_output.get("action_steps", []))
    return HINDI_TEMPLATE.format(
        triage_level=triage_output["triage_level"],
        protocol_code=triage_output["protocol_code"],
        action_lines="\n".join(a for a in triage_output.get("action_steps", [])),
        red_flag_text=triage_output.get("red_flag", "") or "नहीं",
    )


# ------------------------------------------------------------
# Core Pipeline: Embedding + Similarity (NO LLM re-ranking)
# ------------------------------------------------------------


def retrieve_protocols(
    vernacular_symptoms: str,
    task: str = "triage",
    top_k: int = 3,
    seasonal_boost: bool = True,
    active_outbreaks: Optional[List[str]] = None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> Tuple[List[Dict[str, Any]], bool]:
    """
    Step 2: Asymmetric Param2 embedding + cosine similarity over pre-embedded protocols.

    Rules:
    - Query embedding: make_query_text() + generate_query_embedding() → 512d MRL + L2 normalize.
    - Document embedding: Each protocol text is embedded RAW (no Instruct prefix) once at ingest.
    - Similarity: cosine = dot product of L2-normalized 512d vectors.
    - Seasonal/outbreak boost: if active_outbreaks or seasonal_tags match, modest boost to score.
    - Confidence-gated fallback: if max similarity < confidence_threshold (and no red flag),
      return protocols with low_confidence=True so the caller can direct to PHC Medical Officer.

    Returns (top-k protocol dicts sorted by similarity score, low_confidence_flag).
    """
    # 1. Generate asymmetric query embedding
    instructed = make_query_text(vernacular_symptoms, task)
    query_vec = generate_query_embedding(vernacular_symptoms, task=task)  # 512d L2-normalized

    best_matches = []

    for proto in PROTOCOLS.get("protocols", []):
        # Embed each protocol document RAW (no instructions)
        doc_text = make_document_text(
            section_title=proto.get("section_title", ""),
            protocol_code=proto.get("protocol_code", ""),
            action_steps=proto.get("action_steps", []),
            red_flags=proto.get("red_flags", []),
        )
        doc_vec = generate_document_embedding(doc_text)  # 512d L2-normalized

        # Cosine similarity = dot product of L2-normalized vectors
        similarity = float(np.dot(query_vec, doc_vec))

        # Apply seasonal/outbreak boost if applicable
        boost_factor = 1.0
        if seasonal_boost:
            tags = proto.get("seasonal_tags", [])
            if active_outbreaks:
                if any(outbreak in tags for outbreak in active_outbreaks):
                    boost_factor = 1.2
            elif any(tag in tags for tag in ["monsoon", "winter", "summer"]):
                # Use the first matching seasonal boost
                for tag in tags:
                    if tag in ["monsoon", "winter", "summer"]:
                        boost_factor = 1.2
                        break

        weighted_similarity = similarity * boost_factor

        best_matches.append(
            {
                "protocol_code": proto.get("protocol_code", "UNKNOWN-001"),
                "urgency_tier": proto.get("urgency_tier", "PRIMARY_CARE_MANAGEMENT"),
                "age_group": proto.get("age_group", "infant"),
                "similarity": weighted_similarity,
                "red_flags": proto.get("red_flags", []),
                "action_steps": proto.get("action_steps", []),
                "seasonal_tags": proto.get("seasonal_tags", []),
            }
        )

    # Sort by similarity descending
    best_matches.sort(key=lambda x: x["similarity"], reverse=True)

    # Confidence-gated fallback: if top similarity < threshold, mark as low confidence
    low_confidence = False
    if best_matches and best_matches[0]["similarity"] < confidence_threshold:
        low_confidence = True

    return best_matches[:top_k], low_confidence


# ------------------------------------------------------------
# Differentiating Yes/No Follow-Up Prompts
# ------------------------------------------------------------


def _compute_differentiating_questions(top_matches: List[Dict[str, Any]]) -> List[str]:
    """Compute 2-3 deterministic Yes/No questions that differentiate top protocol candidates.

    Pure Python logic, zero LLM. Uses the red_flags and action_steps from the top matches
    to generate clinically relevant distinctions that a frontline worker can ask the patient.

    Returns a list of 2-3 question strings.
    """
    if not top_matches or len(top_matches) < 2:
        return []

    # Collect all red_flag tags from top matches
    all_flags = set()
    for match in top_matches:
        for flag in match.get("red_flags", []):
            # Normalize flag text to simple keywords
            all_flags.add(flag.lower())

    # Also collect action step keywords
    for match in top_matches:
        for step in match.get("action_steps", []):
            # Extract key medical terms
            words = step.lower().split()
            for w in words:
                if len(w) > 3:
                    all_flags.add(w)

    # Remove generic/irrelevant terms
    stop_words = {"the", "and", "or", "but", "for", "are", "was", "were", "with", "from",
                  "have", "has", "had", "you", "your", "we", "our", "they", "their"}
    filtered = [f for f in all_flags if f not in stop_words and f.isalpha()]

    # Generate differentiating questions based on known clinical patterns
    questions = []

    # Check for specific key symptoms that differentiate conditions
    key_symptoms = {
        "pain behind the eyes": "Any pain behind the eyes?",
        "blood in stool": "Any blood in stool?",
        "neck stiffness": "Any neck stiffness?",
        "difficulty breathing": "Any difficulty breathing?",
        "convulsions": "Any convulsions or seizures?",
        "vomiting": "Any vomiting?",
        "rash": "Any skin rash?",
        "joint pain": "Any joint pain?",
    }

    # Match our collected flags to key symptoms
    for key, question in key_symptoms.items():
        if key in filtered:
            questions.append(question)
        if len(questions) >= 3:
            break

    # If we don't have enough questions from the match, add generic ones
    if len(questions) < 3:
        generic = [
            "Any fever lasting more than 3 days?",
            "Any loss of consciousness?",
        ]
        for q in generic:
            if q not in questions and len(questions) < 3:
                questions.append(q)

    return questions[:3]  # Return exactly 2-3 questions



# ------------------------------------------------------------
# End-to-End Triage Pipeline
# ------------------------------------------------------------


def run_triage(
    vernacular_symptoms: str,
    vitals: Dict[str, Any],
    patient_input: Dict[str, Any],
    language: str = "en",
    task: str = "triage",
    top_k: int = 3,
    enqueue_for_review: bool = True,
) -> Dict[str, Any]:
    """
    Full triage pipeline:

    Step 1: Deterministic Red-Flag Check (BEFORE vector search)
    Step 2: Asymmetric Param2 Embedding + Retrieval
    Step 3: Template-based grounded response synthesis
    Step 4: Mandatory disclaimer attachment
    Step 5: Optional enqueue for expert review

    Returns a dict with all triage outputs including case_id and expert guidance.
    """

    # ---- Step 1: Deterministic Red-Flag Check (BEFORE vector search) ----
    red_flag_text, should_refer_urgently, _ = check_triage_red_flags(vitals, patient_input)

    # If critical red flag, immediate URGENT/EMERGENCY referral regardless of search
    if should_refer_urgently and red_flag_text:
        # Determine triage level from the red flag
        if "SpO2" in red_flag_text:
            triage_level = "EMERGENCY_REFERRAL"
        elif "Consciousness" in red_flag_text:
            triage_level = "EMERGENCY_REFERRAL"
        elif "High fever" in red_flag_text:
            triage_level = "URGENT_PHC_DOCTOR"
        else:
            triage_level = "URGENT_PHC_DOCTOR"

        # Enqueue for review even on red flag (creates audit trail)
        if enqueue_for_review:
            vitals_data = {
                "age_years": vitals.get("age_years", 0),
                "is_pregnant": patient_input.get("is_pregnant", False),
                "spo2_percent": vitals.get("spo2_percent"),
                "respiratory_rate_bpm": vitals.get("respiratory_rate_bpm"),
                "temperature_c": vitals.get("temperature_c"),
                "consciousness": vitals.get("consciousness", "alert"),
                "pertinent_negatives": vitals.get("pertinent_negatives", []),
                "current_meds_or_otc": vitals.get("current_meds_or_otc", []),
                "season": vitals.get("season"),
                "region": vitals.get("region"),
            }
            case = enqueue_case(
                vernacular_symptoms=vernacular_symptoms,
                vitals=vitals_data,
                patient_input=patient_input,
                system_triage={
                    "urgency_tier": triage_level,
                    "red_flag": red_flag_text,
                    "matched_protocol_codes": [triage_level],  # red-flag triggered protocol
                },
                confidence_score=1.0,  # red-flag = 100% confidence
            )
        # Build output for red-flag path
        return {
            "triage_level": triage_level,
            "protocol_code": "IMNCI-003",
            "red_flag": red_flag_text,
            "action_steps": [
                "Immediate referral required. " + red_flag_text
                if red_flag_text
                else "Immediate referral required per red-flag engine."
            ],
            "disclaimer": "Decision-Support Aid Only — Not a Medical Diagnosis; Verify with PHC Medical Officer.",
            "case_id": case.get("case_id") if enqueue_for_review else None,
            "expert_guidance": None,
            "priority_queue_sort_key": None,
        }

    # Step 2: Retrieve protocols using asymmetric embedding
    retrieve, low_confidence = retrieve_protocols(
        vernacular_symptoms=vernacular_symptoms,
        task=task,
        top_k=top_k,
        active_outbreaks=patient_input.get("active_outbreaks"),
    )

    # If low confidence (no red flag fired, similarity below threshold):
    # Direct to PHC Medical Officer without guessing a protocol.
    if low_confidence and not should_refer_urgently:
        # Build fallback output
        fallback_message = (
            "Low semantic match confidence — do not rely on automated protocol matching. "
            "Escalate directly to PHC Medical Officer for clinical evaluation."
        )
        return {
            "triage_level": "NEEDS_DOCTOR_REVIEW",
            "protocol_code": "UNKNOWN-001",
            "red_flag": None,
            "action_steps": [
                fallback_message
            ],
            "disclaimer": "Decision-Support Aid Only — Not a Medical Diagnosis; Verify with PHC Medical Officer.",
            "low_confidence_flag": True,
            "case_id": None,
            "expert_guidance": None,
            "priority_queue_sort_key": None,
        }
        # Enqueue for review (low confidence)
        if enqueue_for_review:
            vitals_data = {
                "age_years": vitals.get("age_years", 0),
                "is_pregnant": patient_input.get("is_pregnant", False),
                "spo2_percent": vitals.get("spo2_percent"),
                "respiratory_rate_bpm": vitals.get("respiratory_rate_bpm"),
                "temperature_c": vitals.get("temperature_c"),
                "consciousness": vitals.get("consciousness", "alert"),
                "pertinent_negatives": vitals.get("pertinent_negatives", []),
                "current_meds_or_otc": vitals.get("current_meds_or_otc", []),
                "season": vitals.get("season"),
                "region": vitals.get("region"),
            }
            case = enqueue_case(
                vernacular_symptoms=vernacular_symptoms,
                vitals=vitals_data,
                patient_input=patient_input,
                system_triage={
                    "urgency_tier": "PRIMARY_CARE_MANAGEMENT",
                    "red_flag": red_flag_text or "No red flags identified",
                    "matched_protocol_codes": ["UNKNOWN-001"],
                },
                confidence_score=0.0,  # low confidence = review candidate
            )
        return {
            "triage_level": "PRIMARY_CARE_MANAGEMENT",
            "protocol_code": "UNKNOWN-001",
            "red_flag": red_flag_text or "No red flags identified",
            "action_steps": [
                "No matching Standard Treatment Guideline found. Please consult a PHC Medical Officer.",
            ],
            "disclaimer": "Decision-Support Aid Only — Not a Medical Diagnosis; Verify with PHC Medical Officer.",
            "case_id": case.get("case_id") if enqueue_for_review else None,
            "expert_guidance": None,
            "priority_queue_sort_key": None,
        }

    top = retrieve[0]
    # Map urgency tier to color-coded triage level
    tier_to_level = {
        "EMERGENCY_REFERRAL": "RED",
        "URGENT_PHC_DOCTOR": "YELLOW",
        "PRIMARY_CARE_MANAGEMENT": "GREEN",
    }
    triage_level = tier_to_level.get(top.get("urgency_tier", "PRIMARY_CARE_MANAGEMENT"), "YELLOW")

    # Get red flag from top protocol if available, otherwise use the deterministic check
    top_red_flags = top.get("red_flags", [])
    red_flag_text = top_red_flags[0] if top_red_flags else (red_flag_text or "")

    # Get action steps from top protocol
    action_steps = top.get("action_steps", [])

    # Step 3: Synthesize grounded response using template (NO LLM generation)
    disclaimer = "Decision-Support Aid Only — Not a Medical Diagnosis; Verify with PHC Medical Officer."

    if language == "en":
        rendered = render_english({
            "triage_level": triage_level,
            "protocol_code": top.get("protocol_code", "UNKNOWN-001"),
            "action_steps": action_steps,
        })
    elif language == "mr":
        rendered = render_marathi({
            "triage_level": triage_level,
            "protocol_code": top.get("protocol_code", "UNKNOWN-001"),
            "action_steps": action_steps,
        })
    elif language == "hi":
        rendered = render_hindi({
            "triage_level": triage_level,
            "protocol_code": top.get("protocol_code", "UNKNOWN-001"),
            "action_steps": action_steps,
        })
    else:
        rendered = render_english({
            "triage_level": triage_level,
            "protocol_code": top.get("protocol_code", "UNKNOWN-001"),
            "action_steps": action_steps,
        })

    # Build output dict
    # Compute differentiating Yes/No questions when 2+ candidate protocols are returned
    differentiating_questions = _compute_differentiating_questions(retrieve) if retrieve and len(retrieve) >= 2 else []

    triage_output = {
        "triage_level": triage_level,
        "protocol_code": top.get("protocol_code", "UNKNOWN-001"),
        "red_flag": red_flag_text,
        "action_steps": action_steps,
        "similarity": retrieve[0].get("similarity", 0.0) if retrieve else 0.0,
        "disclaimer": disclaimer,
        "rendered_text": rendered,
        "differentiating_questions": differentiating_questions,
    }

    # Attach disclaimer (guaranteed)
    if not triage_output.get("disclaimer"):
        triage_output["disclaimer"] = disclaimer

    # Step 5: Optional enqueue for expert review
    if enqueue_for_review:
        vitals_data = {
            "age_years": vitals.get("age_years", 0),
            "is_pregnant": patient_input.get("is_pregnant", False),
            "spo2_percent": vitals.get("spo2_percent"),
            "respiratory_rate_bpm": vitals.get("respiratory_rate_bpm"),
            "temperature_c": vitals.get("temperature_c"),
            "consciousness": vitals.get("consciousness", "alert"),
            "pertinent_negatives": vitals.get("pertinent_negatives", []),
            "current_meds_or_otc": vitals.get("current_meds_or_otc", []),
            "season": vitals.get("season"),
            "region": vitals.get("region"),
        }
        case = enqueue_case(
            vernacular_symptoms=vernacular_symptoms,
            vitals=vitals_data,
            patient_input=patient_input,
            system_triage={
                "urgency_tier": top.get("urgency_tier", "PRIMARY_CARE_MANAGEMENT"),
                "red_flag": red_flag_text,
                "matched_protocol_codes": [top.get("protocol_code", "UNKNOWN-001")],
            },
            confidence_score=top.get("similarity", 0.0),
        )

        # Fetch any existing expert guidance for this case
        expert_guidance = get_expert_guidance(case["case_id"])
    else:
        expert_guidance = None

    # Build final output
    triage_output = {
        "triage_level": triage_level,
        "protocol_code": top.get("protocol_code", "UNKNOWN-001"),
        "red_flag": red_flag_text,
        "action_steps": action_steps,
        "disclaimer": disclaimer,
        "rendered_text": rendered,
        "case_id": case.get("case_id") if enqueue_for_review else None,
        "expert_guidance": expert_guidance,
        "priority_queue_sort_key": case.get("priority_sort_key") if enqueue_for_review else None,
    }

    # Attach disclaimer (guaranteed)
    if not triage_output.get("disclaimer"):
        triage_output["disclaimer"] = disclaimer

    return triage_output


# ------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Arogya-Indic Triage Engine (with Expert Review)")
    print("=" * 60)
    print("""
This module is designed to be imported and used programmatically:

    from triage_engine import run_triage

    # Example usage:
    result = run_triage(
        vernacular_symptoms="child with cough and difficulty breathing",
        vitals={"age_years": 5, "spo2": 97.0, "respiratory_rate_bpm": 45,
                "temperature_c": 38.5, "consciousness": "alert"},
        patient_input={"is_pregnant": False, "current_meds_or_otc": []},
        language="en",
        enqueue_for_review=True,  # Queue for doctor review
    )

    print(f"Triage Level: {result['triage_level']}")
    print(f"Protocol Code: {result['protocol_code']}")
    print(f"Case ID for review: {result['case_id']}")
    print(f"Expert Guidance: {result['expert_guidance']}")
    print(f"Disclaimer: {result['disclaimer']}")
    """)