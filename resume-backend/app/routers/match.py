# app/routers/match.py
from __future__ import annotations

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from app.services.resume_parser import extract_text_from_upload
from app.services.text_analysis import make_overview, extract_keywords
from app.services.ml_utils import semantic_score

import traceback

router = APIRouter(tags=["match"])


@router.post("/match")
async def match_resume(
    resume_file: UploadFile = File(...),
    jd_file: UploadFile | None = File(None),
    jd_text: str = Form(""),
):
    try:
        # Read and parse resume
        resume_raw = await resume_file.read()
        if not resume_raw:
            raise HTTPException(status_code=400, detail="Empty resume file")
        resume_text = extract_text_from_upload(resume_file, resume_raw)

        # Pick JD: uploaded file overrides text if provided
        if jd_file is not None:
            jraw = await jd_file.read()
            if jraw:
                jd_text = extract_text_from_upload(jd_file, jraw)
        jd_text = jd_text or ""

        score = round(semantic_score(resume_text, jd_text) * 100, 1) if jd_text else 0.0

        return {
            "score": score,
            "resume_chars": len(resume_text),
            "jd_chars": len(jd_text),
            "resume_overview": make_overview(resume_text),
            "jd_overview": make_overview(jd_text) if jd_text else "",
            "resume_skills": extract_keywords(resume_text)[:25],
            "jd_skills": extract_keywords(jd_text)[:25] if jd_text else [],
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Match failed: {e}") from e
