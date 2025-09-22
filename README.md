# 📄 Resume ⇔ JD Matcher  

An **AI-powered application** that compares resumes with job descriptions to generate a semantic match score, extract resume details, and recommend related jobs.  

---

## ✨ Features  
- 📑 **Resume Parsing**: Extracts text, skills, contact info, and overview from PDF/DOCX resumes  
- 🧠 **Semantic Match Scoring**: Uses embeddings to measure similarity between resume & JD  
- 🖼️ **Profile Photo Extraction**: Detects and displays a photo if embedded in the resume  
- 🔍 **Job Recommendations**: Fetches similar jobs via [SerpAPI](https://serpapi.com/)  
- 🌐 **Frontend + Backend**: Angular frontend with a FastAPI backend  

---

## 🛠️ Tech Stack  
**Frontend**: Angular, TypeScript, Bootstrap  
**Backend**: FastAPI, Python, Uvicorn  
**AI/NLP**: spaCy, SentenceTransformers, PyMuPDF  
**API**: SerpAPI (Google Jobs API)  

---

## 🚀 Getting Started  

### 1. Clone the repo
```bash
git clone https://github.com/your-username/resume-jd-matcher.git
cd resume-jd-matcher
