"""
FastAPI servisi — CRM tizimi har bir yangi lidni shu API'ga yuborib, ball va tushuntirish oladi.

Ishga tushirish:  uvicorn app.main:app --reload
Demo sahifa:      http://127.0.0.1:8000/
Hujjatlar:        http://127.0.0.1:8000/docs
"""
import io
import logging
import secrets
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from . import model
from .config import Settings, get_settings
from .data import FEATURES, DataError, clean_features, generate, validate_training_frame
from .schemas import BatchSummary, Lead, ScoreResult, TrainResult

log = logging.getLogger("lead_scoring")
STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 20 * 1024 * 1024  # 20 MB
TRAIN_FILE_HELP = f"Tarixiy lidlar CSV: {', '.join(FEATURES)}, converted (0/1). Bo'sh — demo ma'lumot"

RECOMMEND = {
    "hot": "🔥 1 soat ichida qo'ng'iroq qiling va tijoriy taklif yuboring",
    "warm": "📧 Keys-stadi va narxlar bilan email yuboring, 2 kunda qayta bog'laning",
    "cold": "🌱 Email-rassilka (nurturing) ketma-ketligiga qo'shing",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.bundle = model.load_or_train(settings.model_dir)   # bir marta xotiraga yuklanadi
    app.state.train_lock = threading.Lock()
    app.state.sample = generate(500, seed=7)                       # umumiy ta'sirni hisoblash uchun
    yield


app = FastAPI(
    title="CRM AI Lead Scoring",
    description="Lidning bitimga aylanish ehtimolini bashorat qiluvchi va **sababini tushuntiruvchi** ML servis.\n\n"
                "O'qitish endpointlari `X-API-Key` sarlavhasini talab qiladi.",
    version="2.0.0",
    lifespan=lifespan,
    openapi_tags=[{"name": "Baholash"}, {"name": "Model"}, {"name": "Tizim"}],
)


def bundle_dep(request: Request) -> model.ModelBundle:
    return request.app.state.bundle


def settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def require_api_key(settings: Annotated[Settings, Depends(settings_dep)],
                    x_api_key: Annotated[str | None, Header()] = None) -> None:
    if not settings.api_key:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "O'qitish o'chirilgan: API_KEY sozlanmagan")
    # compare_digest — vaqt bo'yicha hujumdan himoya
    if not x_api_key or not secrets.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Noto'g'ri API kalit")


Bundle = Annotated[model.ModelBundle, Depends(bundle_dep)]


def _result(b: model.ModelBundle, lead: dict, r: dict, explain: bool) -> ScoreResult:
    return ScoreResult(id=lead.get("id"), **r, recommendation=RECOMMEND[r["tier"]],
                       factors=b.explain(lead) if explain else None)


# ---------------------------------------------------------------- Baholash
@app.post("/score", response_model=ScoreResult, tags=["Baholash"])
def score_one(lead: Lead, b: Bundle, explain: bool = Query(True, description="Omillar tushuntirishini qo'shish")):
    """Bitta lidni baholash va ballga nima ta'sir qilganini tushuntirish."""
    row = lead.model_dump()
    return _result(b, row, b.score([row])[0], explain)


@app.post("/score/batch", response_model=BatchSummary, tags=["Baholash"])
def score_batch(leads: list[Lead], b: Bundle, settings: Annotated[Settings, Depends(settings_dep)],
                explain: bool = False):
    """Ko'p lidlarni bir so'rovda baholash; natijalar balli bo'yicha kamayish tartibida."""
    if not leads:
        raise HTTPException(422, "Bo'sh ro'yxat")
    if len(leads) > settings.max_batch:
        raise HTTPException(413, f"Bir so'rovda ko'pi bilan {settings.max_batch} ta lid")
    rows = [x.model_dump() for x in leads]
    results = sorted((_result(b, row, r, explain) for row, r in zip(rows, b.score(rows), strict=True)),
                     key=lambda r: r.score, reverse=True)
    tiers = {t: sum(r.tier == t for r in results) for t in ("hot", "warm", "cold")}
    return BatchSummary(count=len(results), tiers=tiers,
                        avg_score=round(sum(r.score for r in results) / len(results), 1), results=results)


async def _read_csv(file: UploadFile) -> pd.DataFrame:
    raw = await file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "Fayl 20 MB dan katta")
    try:
        return pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    except Exception as e:  # noqa: BLE001 — har qanday buzilgan CSV foydalanuvchi xatosi
        raise HTTPException(422, f"CSV o'qib bo'lmadi: {e}") from e


@app.post("/score/csv", tags=["Baholash"], response_class=StreamingResponse,
          responses={200: {"content": {"text/csv": {}}, "description": "Ball, toifa va tavsiya qo'shilgan CSV"}})
async def score_csv(b: Bundle, file: UploadFile = File(description="CRM'dan eksport qilingan lidlar")):
    """CSV yuklang — har bir qatorga `score`, `tier`, `recommendation` qo'shilgan CSV qaytadi (Excel uchun)."""
    df = await _read_csv(file)
    try:
        clean = clean_features(df)
    except DataError as e:
        raise HTTPException(422, str(e)) from e
    proba = b.predict_proba(clean)
    df["score"] = (proba * 100).round().astype(int)
    df["tier"] = [b.tier(p) for p in proba]
    df["recommendation"] = df["tier"].map(RECOMMEND)
    df = df.sort_values("score", ascending=False)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return StreamingResponse(iter(["\ufeff" + buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="scored_leads.csv"'})


# ---------------------------------------------------------------- Model
@app.get("/model", tags=["Model"])
def model_info(b: Bundle):
    """Joriy model: algoritm, versiya, sifat metrikalari, lift jadvali, toifa chegaralari."""
    return b.info()


@app.get("/model/insights", tags=["Model"])
def insights(b: Bundle, request: Request):
    """Qaysi omillar konversiyaga eng ko'p ta'sir qiladi — marketing byudjetini taqsimlash uchun."""
    return {"top_features": b.global_importance(request.app.state.sample)}


@app.post("/model/train", response_model=TrainResult, tags=["Model"], dependencies=[Depends(require_api_key)])
async def train_model(request: Request, file: UploadFile | None = File(None, description=TRAIN_FILE_HELP)):
    """
    Modelni qayta o'qitish. Yangi model **faqat** sifati yetarli bo'lsa (ROC-AUC ≥ 0.6) joriy modelni almashtiradi.
    """
    s: Settings = request.app.state.settings
    df, source = None, "synthetic"
    if file is not None:
        try:
            df = validate_training_frame(await _read_csv(file))
        except DataError as e:
            raise HTTPException(422, str(e)) from e
        source = f"upload:{file.filename}"

    lock: threading.Lock = request.app.state.train_lock
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "O'qitish allaqachon ketyapti")
    try:
        # og'ir hisob — event loop'ni bloklamaslik uchun alohida oqimda
        bundle = await run_in_threadpool(model.train, df, hot_share=s.hot_share, warm_share=s.warm_share,
                                         data_source=source)
    finally:
        lock.release()
    if bundle.metrics["roc_auc"] < 0.6:
        raise HTTPException(422, f"Model sifati past (ROC-AUC {bundle.metrics['roc_auc']}), eski model saqlandi")
    model.save(bundle, s.model_dir)
    request.app.state.bundle = bundle
    log.info("Yangi model: %s %s AUC=%s", bundle.algorithm, bundle.version, bundle.metrics["roc_auc"])
    return TrainResult(algorithm=bundle.algorithm, version=bundle.version, n_rows=bundle.n_rows,
                       roc_auc=bundle.metrics["roc_auc"], top20_lift=bundle.metrics["top20_lift"],
                       cv_roc_auc=bundle.cv_scores)


# ---------------------------------------------------------------- Tizim
@app.get("/health", tags=["Tizim"])
def health(request: Request):
    b = getattr(request.app.state, "bundle", None)
    return {"status": "ok", "model_version": b.version if b else None}


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")
