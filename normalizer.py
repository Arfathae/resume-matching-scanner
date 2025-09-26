from __future__ import annotations

import re
from typing import List, Set, Tuple

# Basic synonym maps
LOCATION_SYNONYMS = {
    "bangalore": "bengaluru",
    "mysore": "mysuru",
    "bombay": "mumbai",
    "delhi": "new delhi",
}

# Simple metro alias groups for partial boost
METRO_ALIASES = [
    {"bengaluru", "bangalore"},
    {"mumbai", "bombay"},
    {"delhi", "new delhi"},
    {"hyderabad", "secunderabad"},
]

EDU_SYNONYMS = {
    "b.tech": "btech",
    "b. tech": "btech",
    "bachelor of technology": "btech",
    "be": "btech",
}

SKILL_NORMALIZATION = {
    "machine learning": "machine learning",
    "data analysis": "data analysis",
    "deep learning": "deep learning",
    "nlp": "nlp",
    "natural language processing": "nlp",
}

PUNCT_REGEX = re.compile(r"[\.,;:!\-_/\\()\[\]{}\u2013\u2014]+")
MULTISPACE_REGEX = re.compile(r"\s+")


def _basic_norm(text: str) -> str:
    text = text.lower().strip()
    text = PUNCT_REGEX.sub(" ", text)
    text = MULTISPACE_REGEX.sub(" ", text)
    return text.strip()


def normalize_location(location: str | None) -> str:
    if not location:
        return ""
    loc = _basic_norm(location)
    loc = LOCATION_SYNONYMS.get(loc, loc)
    return loc


def same_metro(a: str, b: str) -> bool:
    if not a or not b:
        return False
    a_norm = _basic_norm(a)
    b_norm = _basic_norm(b)
    for group in METRO_ALIASES:
        if a_norm in group and b_norm in group:
            return True
    return False


def normalize_education(education: str | None) -> str:
    if not education:
        return ""
    edu = _basic_norm(education)
    edu = EDU_SYNONYMS.get(edu, edu)
    return edu


def normalize_skills(skills: List[str] | None) -> List[str]:
    if not skills:
        return []
    normalized: Set[str] = set()
    for s in skills:
        s_norm = _basic_norm(s)
        s_norm = SKILL_NORMALIZATION.get(s_norm, s_norm)
        if s_norm:
            normalized.add(s_norm)
    return sorted(normalized)


def build_candidate_text(skills: List[str], education: str, location: str) -> str:
    skills_str = ", ".join(skills)
    return f"skills: {skills_str}. education: {education}. location: {location}."
