from app.services.profile_photo import extract_first_image_from_pdf
from app.services.resume_parser import extract_text_from_upload, extract_contacts

@router.post("/doc")
async def analyze_doc(file: UploadFile = File(...)):
    raw = await file.read()
    text = extract_text_from_upload(file, raw)

    # extract contacts
    contacts = extract_contacts(text)

    # extract profile image (only if PDF)
    profile_image = None
    if file.filename.lower().endswith(".pdf"):
        profile_image = extract_first_image_from_pdf(raw)

    return {
        "overview": make_overview(text),
        "skills": extract_keywords(text),
        "contacts": contacts,
        "profile_image": profile_image,   # <-- new field
    }
