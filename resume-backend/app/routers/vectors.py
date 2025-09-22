# app/routers/vectors.py
from __future__ import annotations
from typing import Optional

from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from pydantic import BaseModel

from app.db import init_db, upsert_resume, search_docs_by_vector
from app.services.embeddings import embed_text
from app.services.resume_parser import extract_text_from_upload

router = APIRouter(prefix="/vectors", tags=["vectors"])

@router.on_event("startup")
def _vec_startup():
    # ensure schema in case app.main didn't run init yet
    init_db()

class UpsertIn(BaseModel):
    name: str
    text: str

@router.post("/upsert-resume")
def upsert_resume_vector(body: UpsertIn):
    """
    Embed resume text and store in 'resumes'.
    """
    if not (body.text or "").strip():
        raise HTTPException(status_code=400, detail="text is required")
    rid = upsert_resume(body.name or "resume", body.text.strip(), embed_text(body.text))
    return {"id": rid}

@router.post("/upsert-resume-file")
async def upsert_resume_file(resume_file: UploadFile = File(...),
                             name: Optional[str] = None):
    """
    Upload a DOCX/PDF, extract text, embed, and store.
    """
    raw = await resume_file.read()
    text = extract_text_from_upload(resume_file, raw).strip()
    if not text:
        raise HTTPException(status_code=400, detail="Could not extract text from file")
    rid = upsert_resume(name or resume_file.filename, text, embed_text(text))
    return {"id": rid, "chars": len(text)}

class SearchIn(BaseModel):
    query_text: str
    top_k: int = 5

@router.post("/search-docs")
def search_docs(body: SearchIn):
    """
    Embed a query and return nearest docs (e.g., job posts you've stored).
    """
    q = (body.query_text or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="query_text is required")
    hits = search_docs_by_vector(embed_text(q), body.top_k)
    return {"results": hits}
