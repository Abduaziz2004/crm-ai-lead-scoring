"""API sxemalari. Pydantic noto'g'ri qiymatlarni avtomatik 422 bilan rad etadi."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Source = Literal["website", "instagram", "telegram", "referral", "ads", "cold_call"]
Industry = Literal["retail", "it", "manufacturing", "education", "medicine", "logistics", "other"]
Size = Literal["1-10", "11-50", "51-200", "200+"]
Tier = Literal["hot", "warm", "cold"]


class Lead(BaseModel):
    """Bitta lid haqidagi ma'lumot."""

    model_config = ConfigDict(json_schema_extra={"example": {
        "source": "website", "industry": "it", "company_size": "51-200", "pages_visited": 7,
        "time_on_site_min": 9, "viewed_pricing": True, "email_opens": 3, "response_time_hours": 2,
        "budget_mln": 25}})

    id: str | None = Field(default=None, max_length=64, description="CRM'dagi lid ID si (javobda qaytadi)")
    source: Source
    industry: Industry = "other"
    company_size: Size
    pages_visited: int = Field(ge=0, le=1000)
    time_on_site_min: float = Field(ge=0, le=1440)
    viewed_pricing: bool
    email_opens: int = Field(ge=0, le=1000)
    response_time_hours: float = Field(ge=0, le=24 * 60, description="Menejer qancha vaqtda javob berdi")
    budget_mln: float = Field(ge=0, le=1_000_000)


class Factor(BaseModel):
    feature: str
    label: str
    value: str | float | int | bool
    impact: float = Field(description="Ehtimollikka ta'siri: +0.12 = ballni 12 punktga oshirgan")


class ScoreResult(BaseModel):
    id: str | None = None
    probability: float
    score: int = Field(description="0–100 ball")
    tier: Tier
    recommendation: str
    factors: list[Factor] | None = None


class BatchSummary(BaseModel):
    count: int
    tiers: dict[str, int]
    avg_score: float
    results: list[ScoreResult]


class TrainResult(BaseModel):
    algorithm: str
    version: str
    n_rows: int
    roc_auc: float
    top20_lift: float
    cv_roc_auc: dict[str, float]
