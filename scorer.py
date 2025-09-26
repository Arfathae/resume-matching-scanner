from __future__ import annotations

from typing import Iterable, List, Set, Tuple

import numpy as np
from rapidfuzz import fuzz

from normalizer import same_metro


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def cosine_to_unit_interval(cosine: float) -> float:
    # Map [-1, 1] -> [0, 1]
    return (cosine + 1.0) / 2.0


def fuzzy_intersection(user_skills: Iterable[str], job_skills: Iterable[str], threshold: int = 80) -> List[str]:
    user = list(user_skills)
    job = list(job_skills)
    matched: Set[str] = set()
    for u in user:
        for j in job:
            if fuzz.ratio(u, j) >= threshold:
                matched.add(j)
    return sorted(matched)


def compute_location_boost(user_location: str, job_location: str) -> float:
    if not user_location or not job_location:
        return 0.0
    if user_location == job_location:
        return 0.05
    if same_metro(user_location, job_location):
        return 0.025
    return 0.0


def final_score(semantic_similarity: float, skill_ratio: float, location_boost: float) -> float:
    score = 0.7 * semantic_similarity + 0.3 * skill_ratio + location_boost
    return clamp01(score)


def why_line(semantic_similarity: float, matched_skills_count: int) -> str:
    parts: List[str] = []
    if semantic_similarity >= 0.7:
        parts.append("High semantic match")
    elif semantic_similarity >= 0.5:
        parts.append("Good semantic match")
    if matched_skills_count >= 3:
        parts.append("3+ matched skills")
    elif matched_skills_count > 0:
        parts.append(f"{matched_skills_count} matched skill(s)")
    if not parts:
        return "Relevant match"
    return " + ".join(parts)
