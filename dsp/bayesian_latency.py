"""
SvaraPrana (स्वरप्राण) - Conversational Hesitation & Clarification Assessment
Scaler × Wispr Flow Hackathon 2026

Important clinical & ethical boundary:
- Evaluates response latency, intra-utterance pauses, and (when measurable) pitch
  perturbation solely to decide when to ask a gentle clarification question or
  suggest a supportive caregiver follow-up.
- Does NOT claim to detect deception, diagnose illnesses, or predict medical emergencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class BaselineProfile:
    elder_id: str
    elder_name: str
    mu_baseline_ms: float = 550.0
    sigma_baseline_ms: float = 140.0
    mean_jitter_pct: float = 0.85
    interaction_count: int = 10


PRESET_PROFILES: Dict[str, BaselineProfile] = {
    "amma_savithri": BaselineProfile(
        elder_id="amma_savithri",
        elder_name="Savithri Devi",
        mu_baseline_ms=520.0,
        sigma_baseline_ms=130.0,
        mean_jitter_pct=0.82,
    ),
    "saraswati_74": BaselineProfile(
        elder_id="saraswati_74",
        elder_name="Savithri Devi",
        mu_baseline_ms=520.0,
        sigma_baseline_ms=130.0,
        mean_jitter_pct=0.82,
    ),
    "appa_ramaswamy": BaselineProfile(
        elder_id="appa_ramaswamy",
        elder_name="Ramaswamy Iyer",
        mu_baseline_ms=580.0,
        sigma_baseline_ms=150.0,
        mean_jitter_pct=0.90,
    ),
    "dadi_shanti": BaselineProfile(
        elder_id="dadi_shanti",
        elder_name="Shanti Sharma",
        mu_baseline_ms=560.0,
        sigma_baseline_ms=145.0,
        mean_jitter_pct=0.85,
    ),
}


class BayesianLatencyModel:
    def __init__(self, profile: Optional[BaselineProfile] = None) -> None:
        self.profile = profile or PRESET_PROFILES["amma_savithri"]

    def compute_z_score(self, observed_latency_ms: float) -> float:
        return (observed_latency_ms - self.profile.mu_baseline_ms) / max(1.0, self.profile.sigma_baseline_ms)

    def evaluate_compliance(
        self,
        observed_latency_ms: Optional[float],
        vocal_jitter_pct: Optional[float] = None,
        pause_duration_ms: float = 0.0,
        uncertain_utterance: bool = False,
    ) -> Dict[str, Any]:
        """
        Determines whether a conversational turn was clear or warrants gentle clarification
        and caregiver follow-up. Never claims deception or clinical diagnosis.
        """
        if observed_latency_ms is None and not uncertain_utterance and pause_duration_ms <= 0:
            return {
                "elder_name": self.profile.elder_name,
                "observed_latency_ms": None,
                "baseline_mean_ms": self.profile.mu_baseline_ms,
                "z_score": None,
                "vocal_jitter_pct": vocal_jitter_pct,
                "pause_duration_ms": pause_duration_ms,
                "hesitation_probability": None,
                "status": "INSUFFICIENT_TIMING_DATA",
                "needs_clarification": False,
                "recommend_caregiver_followup": False,
                "recommended_action": "Rely on explicit verbal confirmation or prompt gently if unclear.",
                "clinical_disclaimer": (
                    "Timing and acoustic metrics indicate conversational hesitation or signal quality only; "
                    "they do not detect deception or diagnose medical conditions."
                ),
            }

        latency = float(observed_latency_ms if observed_latency_ms is not None else self.profile.mu_baseline_ms)
        z_score = self.compute_z_score(latency)

        # Conservative, transparent posterior heuristic for uncertainty / hesitation
        prior_hesitant = 0.18
        if z_score >= 2.2 or latency >= 1500.0:
            lh_hesitant, lh_clear = 0.85, 0.15
        elif z_score >= 1.2 or latency >= 1000.0 or pause_duration_ms >= 750.0:
            lh_hesitant, lh_clear = 0.58, 0.38
        else:
            lh_hesitant, lh_clear = 0.14, 0.86

        if uncertain_utterance:
            lh_hesitant = min(0.96, lh_hesitant + 0.25)
            lh_clear = max(0.08, lh_clear * 0.5)

        elevated_jitter = (
            vocal_jitter_pct is not None
            and vocal_jitter_pct > max(1.5, self.profile.mean_jitter_pct * 1.8)
        )
        if elevated_jitter:
            lh_hesitant = min(0.95, lh_hesitant * 1.15)

        denom = (lh_hesitant * prior_hesitant) + (lh_clear * (1.0 - prior_hesitant))
        posterior_hesitant = (lh_hesitant * prior_hesitant) / max(1e-6, denom)

        needs_clarification = bool(
            uncertain_utterance
            or latency >= 1500.0
            or pause_duration_ms >= 900.0
            or z_score >= 2.2
            or posterior_hesitant >= 0.55
        )
        recommend_followup = bool(needs_clarification and (uncertain_utterance or latency >= 1800.0 or posterior_hesitant >= 0.65))

        if recommend_followup:
            status = "HESITATION_GENTLE_FOLLOWUP"
            action = (
                "Ask one warm, associative clarification question (e.g. referencing tea/meal time) "
                "and add a gentle caregiver follow-up note."
            )
        elif needs_clarification:
            status = "CLARIFICATION_SUGGESTED"
            action = "Pause briefly and offer a calm clarification prompt without rushing."
        else:
            status = "CLEAR_RESPONSE"
            action = "Clear conversational response recorded. No extra follow-up required."

        return {
            "elder_name": self.profile.elder_name,
            "observed_latency_ms": round(latency, 1),
            "baseline_mean_ms": self.profile.mu_baseline_ms,
            "z_score": round(z_score, 2),
            "elevated_jitter_observed": elevated_jitter,
            "vocal_jitter_pct": round(vocal_jitter_pct, 3) if vocal_jitter_pct is not None else None,
            "pause_duration_ms": round(pause_duration_ms, 1),
            "hesitation_probability": round(posterior_hesitant, 3),
            "status": status,
            "needs_clarification": needs_clarification,
            "recommend_caregiver_followup": recommend_followup,
            "recommended_action": action,
            "dignity_preserved": True,
            "clinical_disclaimer": (
                "Timing and acoustic metrics indicate conversational hesitation or signal quality only; "
                "they do not detect deception or diagnose medical conditions."
            ),
        }


def evaluate_cognitive_hesitation(
    observed_latency_ms: Optional[float],
    vocal_jitter_pct: Optional[float] = None,
    elder_profile_id: str = "amma_savithri",
    pause_duration_ms: float = 0.0,
    uncertain_utterance: bool = False,
) -> Dict[str, Any]:
    profile = PRESET_PROFILES.get(elder_profile_id, PRESET_PROFILES["amma_savithri"])
    return BayesianLatencyModel(profile).evaluate_compliance(
        observed_latency_ms=observed_latency_ms,
        vocal_jitter_pct=vocal_jitter_pct,
        pause_duration_ms=pause_duration_ms,
        uncertain_utterance=uncertain_utterance,
    )
