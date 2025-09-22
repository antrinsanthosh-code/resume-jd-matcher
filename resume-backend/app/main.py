# app/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import health, match, parse, analyze, train
from app.db import init_db

app = FastAPI(title="Resume Matcher API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200", "http://127.0.0.1:4200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(match.router)
app.include_router(parse.router)
app.include_router(train.router)
app.include_router(analyze.router, prefix="/analyze")  # <-- single, correct prefix

def _print_routes():
    print("\n=== ROUTES ===")
    for r in app.routes:
        try:
            methods = ",".join(sorted(r.methods))
            print(f"{methods:15s} {r.path}")
        except Exception:
            pass
    print("==============\n")

@app.on_event("startup")
def _startup():
    try:
        init_db()  # ok if this logs a warning when PG isn’t running
    except Exception as e:
        print("pg init skipped:", e)
    _print_routes()
