# app/routers/train.py
from fastapi import APIRouter

router = APIRouter()

@router.post("/train")
async def start_training():
    # Hook your training pipeline here later
    return {"status": "stubbed"}
