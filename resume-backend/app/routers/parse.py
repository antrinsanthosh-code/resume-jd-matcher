# app/routers/parse.py
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.text_analysis import extract_skills_auto, overview
from app.services.profile_photo import extract_first_image_from_pdf
from app.services.resume_parser import extract_text_from_upload, extract_contacts

router = APIRouter(tags=["parse"])

@router.post("/parse-resume")
async def parse_resume(resume_file: UploadFile = File(...)):
    try:
        raw = await resume_file.read()  # always grab bytes once
        text = extract_text_from_upload(resume_file, raw)
        contacts = extract_contacts(text)

        profile_img = None
        if (resume_file.filename or "").lower().endswith(".pdf"):
            profile_img = extract_first_image_from_pdf(raw)  # returns base64 or None

        return {
            "contacts": contacts,
            "skills": extract_skills_auto(text, top_k=20),
            "text_preview": overview(text),
            "profile_image": profile_img,
        }
    except Exception as e:
        # Surface a clear client error instead of hanging
        raise HTTPException(status_code=400, detail=f"Parse failed: {e}")
