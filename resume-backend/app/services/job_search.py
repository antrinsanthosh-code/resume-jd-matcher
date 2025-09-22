# app/services/job_search.py
from __future__ import annotations

import os
from typing import List, Optional
import requests
from pydantic import BaseModel, Field


# ---------- Pydantic models used by the API layer ----------

class JobsIn(BaseModel):
    skills: List[str] = Field(default_factory=list)
    location: Optional[str] = None
    limit: int = 10


class JobItem(BaseModel):
    title: str
    company: Optional[str] = None
    location: Optional[str] = None
    via: Optional[str] = None
    link: Optional[str] = None


class JobsOut(BaseModel):
    query: str
    results: List[JobItem] = Field(default_factory=list)


# ---------- Helpers ----------

def _build_query(skills: List[str], location: Optional[str]) -> str:
    """
    Construct a simple human query from skills/location.
    Keep it short so public job engines don’t reject it.
    """
    skills = [s.strip() for s in skills if s and s.strip()]
    if not skills:
        return (location or "").strip()

    top = skills[:6]  # cap length
    q = " ".join(top)
    if location and location.strip():
        q = f"{q} {location.strip()}"
    return q


# ---------- Core search function ----------

def related_jobs(data: JobsIn) -> JobsOut:
    """
    Fetch related jobs via SerpAPI (Google Jobs).
    If the key is missing or the request fails, return an empty list gracefully.
    """
    query = _build_query(data.skills, data.location)
    out = JobsOut(query=query, results=[])

    api_key = os.getenv("SERPAPI_API_KEY") or os.getenv("SERP_API_KEY")
    if not api_key or not query:
        # No key or no query → return empty results without raising
        return out

    try:
        # SerpAPI Google Jobs endpoint
        url = "https://serpapi.com/search.json"
        params = {
            "engine": "google_jobs",
            "q": query,
            "num": max(1, min(data.limit, 20)),
            "api_key": api_key,
        }
        r = requests.get(url, params=params, timeout=20)
        r.raise_for_status()
        payload = r.json()

        jobs = payload.get("jobs_results") or payload.get("job_results") or []
        results: List[JobItem] = []
        for j in jobs:
            results.append(
                JobItem(
                    title=j.get("title") or "",
                    company=j.get("company_name") or j.get("company"),
                    location=j.get("location"),
                    via=j.get("via"),
                    link=j.get("link") or j.get("share_link") or j.get("apply_link"),
                )
            )
        out.results = results
        return out

    except Exception:
        # Network/API/parse issues → fail soft with empty results
        return out
