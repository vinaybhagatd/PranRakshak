"""
safety_rules.py

Deterministic vital-sign red-flag engine for Arogya-Indic.

STRICT RULES (competition-mandated):
- Runs BEFORE any vector search / LLM inference.
- ONLY deterministic Python logic — NO AI model calls.
- Flags EMERGENCY_REFERRAL tier when any critical threshold is met.
- Contraindication alerts (e.g., NSAIDs/ibuprofen warnings).

Output: (red_flag_text, should_refer_urgently, contraindication_alerts)
"""

from typing import List, Tuple, Optional


# ------------------------------------------------------------
# Critical Red-Flag Thresholds (deterministic, no AI)
# ------------------------------------------------------------


def check_vital_signs(
    spo2_percent: Optional[float],
    temperature_c: Optional[float],
    respiratory_rate_bpm: Optional[int],
    age_years: float,
    consciousness: str,
    is_pregnant: bool,
    current_meds_or_otc: Optional[List[str]],
) -> Tuple[Optional[str], bool, List[str]]:
    """
    Deterministic red-flag check.

    Returns:
        (red_flag_text, should_refer_urgently, contraindication_alerts)
        - red_flag_text: Human-readable description of the flag, or None if no flag.
        - should_refer_urgently: True if any critical threshold triggered EMERGENCY_REFERRAL.
        - contraindication_alerts: List of warnings (e.g., "Do NOT give Ibuprofen/NSAIDs").
    """
    alerts: List[str] = []

    # 1. SpO2 < 92%
    if spo2_percent is not None and spo2_percent < 92.0:
        alerts.append(f"SpO2 {spo2_percent}% < 92%")

    # 2. Consciousness: confused or unresponsive
    if consciousness in ("confused", "unresponsive"):
        alerts.append("Consciousness: {consciousness}")

    # 3. Pediatric fast breathing
    if age_years < 1 and respiratory_rate_bpm is not None and respiratory_rate_bpm > 50:
        alerts.append(f"Fast RR {respiratory_rate_bpm}/min for infant < 1yr")
    if 1 <= age_years <= 5 and respiratory_rate_bpm is not None and respiratory_rate_bpm > 40:
        alerts.append(f"Fast RR {respiratory_rate_bpm}/min for child 1-5yr")

    # 3b. Severe high fever (temperature_c >= 40.0)
    if temperature_c is not None and temperature_c >= 40.0:
        alerts.append(f"High fever {temperature_c}°C")

    # 4. Obstetric/pregnancy emergencies
    if is_pregnant:
        # Pre-existing contraindication checks
        if current_meds_or_otc:
            for med in current_meds_or_otc:
                if med.lower() in ("ibuprofen", "nsaids", "diclofenac"):
                    alerts.append(
                        f"Do NOT give {med}/NSAIDs during pregnancy without doctor approval"
                    )

    # --- Determine urgency ---
    if alerts:
        red_flag_text = "; ".join(alerts)
        should_refer_urgently = True
    else:
        red_flag_text = None
        should_refer_urgently = False

    return red_flag_text, should_refer_urgently, alerts


# ------------------------------------------------------------
# Convenience wrapper for the triage payload
# ------------------------------------------------------------


def check_triage_red_flags(
    vitals: dict,
    patient_input: dict,
) -> Tuple[Optional[str], bool, List[str]]:
    """
    Extract vitals and patient fields, then call the deterministic checker.

    vitals dict expected keys:
        spo2_percent, temperature_c, respiratory_rate_bpm, age_years, consciousness
    patient_input dict expected keys:
        is_pregnant, current_meds_or_otc
    """
    spo2 = vitals.get("spo2_percent")
    temp = vitals.get("temperature_c")
    rr = vitals.get("respiratory_rate_bpm")
    age = vitals.get("age_years", 0)
    conscious = vitals.get("consciousness", "alert")
    pregnant = patient_input.get("is_pregnant", False)
    meds = vitals.get("current_meds_or_otc") or patient_input.get("current_meds_or_otc") or []

    return check_vital_signs(
        spo2_percent=spo2,
        temperature_c=temp,
        respiratory_rate_bpm=rr,
        age_years=age,
        consciousness=conscious,
        is_pregnant=pregnant,
        current_meds_or_otc=meds,
    )