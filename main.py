from __future__ import annotations

import json
import logging
import os
import time
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from starlette.responses import JSONResponse

from embedder import HFEmbedder
from indexer import load_or_build_index, load_id_mapping, load_meta, search_top_k
from normalizer import build_candidate_text, normalize_education, normalize_location, normalize_skills
from schemas import HealthResponse, MatchRequest, MatchResponse, MatchItem
from scorer import (
    cosine_to_unit_interval,
    fuzzy_intersection,
    compute_location_boost,
    final_score,
    why_line,
)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("app")

app = FastAPI(title="Resume Matching Backend", version="1.0.0")

ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*")
origins = [o.strip() for o in ALLOWED_ORIGINS.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

INDEX_PATH = os.getenv("INDEX_PATH", "./internships.index")
EMBEDDINGS_PATH = os.getenv("EMBEDDINGS_PATH", "./embeddings.npy")
ID_MAP_PATH = os.getenv("ID_MAP_PATH", "./id_mapping.json")
META_PATH = os.getenv("META_PATH", "./id_to_meta.json")
ADMIN_SECRET = os.getenv("ADMIN_SECRET")
CACHE_MAXSIZE = int(os.getenv("CACHE_MAXSIZE", "256"))

# Optional GCS settings for Cloud Run deployments
GCS_BUCKET = os.getenv("GCS_BUCKET")
GCS_PREFIX = os.getenv("GCS_PREFIX", "")

# Globals loaded on startup
_index = None
_dim = None
_id_map: List[str] = []
_meta: Dict[str, dict] = {}
_embedder: Optional[HFEmbedder] = None


def _maybe_download_from_gcs() -> None:
    """If GCS_BUCKET is set, try downloading assets into local paths.

    Uses Google Cloud Storage client with application default credentials.
    """
    if not GCS_BUCKET:
        return
    
    try:
        from google.cloud import storage
        client = storage.Client()
        bucket = client.bucket(GCS_BUCKET)
    except ImportError:
        logger.warning("google-cloud-storage not available; skipping GCS download")
        return
    except Exception as e:
        logger.warning("GCS client initialization failed: %s", e)
        return
    
    targets = [
        (f"{GCS_PREFIX}internships.index", INDEX_PATH),
        (f"{GCS_PREFIX}embeddings.npy", EMBEDDINGS_PATH),
        (f"{GCS_PREFIX}id_mapping.json", ID_MAP_PATH),
        (f"{GCS_PREFIX}id_to_meta.json", META_PATH),
    ]
    
    for gcs_key, local_path in targets:
        if os.path.exists(local_path):
            continue
        if not gcs_key:
            continue
        try:
            logger.info("Downloading %s -> %s", gcs_key, local_path)
            os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
            blob = bucket.blob(gcs_key)
            blob.download_to_filename(local_path)
            logger.info("Downloaded %s", gcs_key)
        except Exception as e:
            logger.warning("GCS download failed for %s: %s", gcs_key, e)


def get_embedder() -> HFEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = HFEmbedder()
    return _embedder


@app.on_event("startup")
def on_startup() -> None:
    global _index, _dim, _id_map, _meta
    t0 = time.time()
    logger.info("Loading metadata and index...")
    _maybe_download_from_gcs()
    _id_map = load_id_mapping(ID_MAP_PATH)
    _meta = load_meta(META_PATH)
    _index, _dim = load_or_build_index(INDEX_PATH, EMBEDDINGS_PATH)
    logger.info("Startup completed in %.2fs", time.time() - t0)


@lru_cache(maxsize=CACHE_MAXSIZE)
def cached_match(normalized_skills: Tuple[str, ...], normalized_education: str, normalized_location: str) -> MatchResponse:
    embedder = get_embedder()
    candidate_text = build_candidate_text(list(normalized_skills), normalized_education, normalized_location)

    t0 = time.time()
    try:
        vec = embedder.embed(candidate_text)
    except RuntimeError as e:
        if str(e) == "hf_rate_limited":
            raise HTTPException(status_code=503, detail="Rate limited by embedding service. Please retry.")
        raise HTTPException(status_code=502, detail="Embedding service error.")
    embed_ms = (time.time() - t0) * 1000
    logger.info("HF embed took %.1fms", embed_ms)

    t1 = time.time()
    scores, indices = search_top_k(_index, vec, k=10)
    search_ms = (time.time() - t1) * 1000
    logger.info("FAISS search took %.1fms", search_ms)

    user_skills = list(normalized_skills)
    results: List[MatchItem] = []
    for score, idx in zip(scores.tolist(), indices.tolist()):
        if idx < 0 or idx >= len(_id_map):
            continue
        internship_id = _id_map[idx]
        meta = _meta.get(internship_id, {})
        # Compute components
        similarity = cosine_to_unit_interval(float(score))
        job_skills = [s.lower() for s in meta.get("skills", [])]
        matched_skills = fuzzy_intersection(user_skills, job_skills, threshold=80)
        skill_match_ratio = len(matched_skills) / max(1, len(job_skills))
        location_boost = compute_location_boost(normalized_location, str(meta.get("location", "").lower()))
        score_final = final_score(similarity, skill_match_ratio, location_boost)
        if score_final < 0.45:
            continue
        desc = str(meta.get("description", ""))
        snippet = desc[:120].rstrip()
        why = why_line(similarity, len(matched_skills))
        item = MatchItem(
            id=internship_id,
            title=str(meta.get("title", "")),
            company=str(meta.get("company", "")),
            location=str(meta.get("location", "")),
            matched_skills=matched_skills,
            similarity=round(similarity, 4),
            skill_match_ratio=round(float(skill_match_ratio), 4),
            location_boost=round(float(location_boost), 4),
            score=round(float(score_final), 4),
            apply_link=str(meta.get("apply_link", "")) or None,
            why=why,
            snippet=snippet or None,
        )
        results.append(item)

    results.sort(key=lambda x: x.score, reverse=True)
    logger.info("Returning %d results", len(results))
    return MatchResponse(results=results)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse()


@app.post("/match", response_model=MatchResponse)
async def match(req: MatchRequest) -> MatchResponse:
    # Normalize inputs and call cached_match
    skills = normalize_skills(req.skills)
    edu = normalize_education(req.education or "")
    loc = normalize_location(req.location or "")
    return cached_match(tuple(skills), edu, loc)


@app.post("/admin/rebuild-index")
async def rebuild_index(x_admin_secret: Optional[str] = Header(default=None, convert_underscores=False)) -> JSONResponse:
    if not ADMIN_SECRET:
        raise HTTPException(status_code=403, detail="Admin disabled")
    if x_admin_secret != ADMIN_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")

    global _index, _dim
    t0 = time.time()
    # Force rebuild by deleting index and loading again
    try:
        if os.path.exists(INDEX_PATH):
            os.remove(INDEX_PATH)
        _index, _dim = load_or_build_index(INDEX_PATH, EMBEDDINGS_PATH)
        elapsed = time.time() - t0
        logger.info("Rebuilt index in %.2fs", elapsed)
        return JSONResponse({"status": "ok", "rebuilt": True, "seconds": round(elapsed, 3)})
    except Exception as e:  # noqa: BLE001
        logger.exception("Failed to rebuild index: %s", e)
        raise HTTPException(status_code=500, detail="Failed to rebuild index")


# Uvicorn start command (for reference):
# uvicorn main:app --host 0.0.0.0 --port $PORT --workers 1
