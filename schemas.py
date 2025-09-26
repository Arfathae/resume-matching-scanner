from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class MatchRequest(BaseModel):
    skills: List[str] = Field(default_factory=list)
    education: Optional[str] = None
    location: Optional[str] = None


class MatchItem(BaseModel):
    id: str
    title: str
    company: str
    location: Optional[str] = None
    matched_skills: List[str]
    similarity: float
    skill_match_ratio: float
    location_boost: float
    score: float
    apply_link: Optional[str] = None
    why: str
    snippet: Optional[str] = None


class MatchResponse(BaseModel):
    results: List[MatchItem]


class HealthResponse(BaseModel):
    status: str = "ok"
