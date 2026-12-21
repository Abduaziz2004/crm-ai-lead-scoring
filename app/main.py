"""
FastAPI servisi — CRM tizimi har bir yangi lidni shu API'ga yuborib, ball oladi.

Ishga tushirish:  uvicorn app.main:app --reload
Hujjatlar:        http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import model

state: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Model server ishga tushganda bir marta xotiraga yuklanadi
    state["pipe"] = model.load()
    yield
    state.clear()


app = FastAPI(
    title="CRM AI Lead Scoring",
    description="Lidning bitimga aylanish ehtimolini bashorat qiluvchi ML servis",
    version="1.0.0",
    lifespan=lifespan,
)


class Lead(BaseModel):
    """Bitta lid haqidagi ma'lumot. Pydantic noto'g'ri qiymatlarni avtomatik rad etadi."""

    source: Literal["website", "instagram", "telegram", "referral", "ads", "cold_call"]
    industry: str = Field(examples=["retail"])
    company_size: Literal["1-10", "11-50", "51-200", "200+"]
    pages_visited: int = Field(ge=0, examples=[6])
    time_on_site_min: float = Field(ge=0, examples=[12.5])
    viewed_pricing: bool = Field(examples=[True])
    email_opens: int = Field(ge=0, examples=[3])
    response_time_hours: float = Field(ge=0, description="Menejer qancha vaqtda javob berdi", examples=[1.5])
    budget_mln: float = Field(ge=0, examples=[20])


class ScoreResult(BaseModel):
    probability: float
    score: int = Field(description="0–100 ball")
    tier: Literal["hot", "warm", "cold"]
    recommendation: str


RECOMMEND = {
    "hot": "🔥 1 soat ichida qo'ng'iroq qiling va tijoriy taklif yuboring",
    "warm": "📧 Keys-stadi va narxlar bilan email yuboring, 2 kunda qayta bog'laning",
    "cold": "🌱 Email-rassilka (nurturing) ketma-ketligiga qo'shing",
}


def _with_reco(r: dict) -> ScoreResult:
    return ScoreResult(**r, recommendation=RECOMMEND[r["tier"]])


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "pipe" in state}


@app.post("/score", response_model=ScoreResult)
def score_one(lead: Lead):
    """Bitta lidni baholash."""
    return _with_reco(model.score(state["pipe"], [lead.model_dump()])[0])


@app.post("/score/batch", response_model=list[ScoreResult])
def score_batch(leads: list[Lead]):
    """Ko'p lidlarni bir so'rovda baholash (masalan, kechagi barcha lidlar)."""
    return [_with_reco(r) for r in model.score(state["pipe"], [l.model_dump() for l in leads])]


@app.get("/model/insights")
def insights():
    """Qaysi omillar konversiyaga eng ko'p ta'sir qiladi — marketing uchun foydali."""
    return {"top_features": model.feature_importance(state["pipe"])}


@app.post("/model/retrain")
def retrain():
    """Yangi ma'lumotlar bilan modelni qayta o'qitish."""
    metrics = model.train()
    state["pipe"] = model.load()
    return {"roc_auc": metrics["roc_auc"], "conversion_rate": metrics["conversion_rate"]}
