"""Sozlamalar muhit o'zgaruvchilaridan o'qiladi (12-factor)."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    model_dir: Path
    api_key: str             # bo'sh bo'lsa — o'qitish endpointlari o'chiq (xavfsiz standart)
    hot_share: float         # eng yuqori ehtimolli lidlarning qancha ulushi "hot"
    warm_share: float        # keyingi ulush "warm", qolgani "cold"
    max_batch: int


def get_settings() -> Settings:
    return Settings(
        model_dir=Path(os.getenv("MODEL_DIR", ROOT / "models")),
        api_key=os.getenv("API_KEY", ""),
        hot_share=float(os.getenv("HOT_SHARE", "0.2")),
        warm_share=float(os.getenv("WARM_SHARE", "0.3")),
        max_batch=int(os.getenv("MAX_BATCH", "5000")),
    )
