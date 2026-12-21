"""
Sintetik (sun'iy) o'quv ma'lumotlari generatori va ma'lumotlar sxemasi.

Haqiqiy loyihada ma'lumot CRM bazasidan olinadi: o'tgan lidlar va ularning natijasi
(bitimga aylandimi yoki yo'q) — CSV qilib /model/train ga yuklanadi. Demo uchun esa
real hayotga yaqin qonuniyatlar bilan ma'lumot yaratamiz:
  * tavsiya (referral) orqali kelgan lidlar ko'proq sotib oladi
  * saytda ko'p vaqt o'tkazgan va narxlar sahifasini ko'rganlar issiqroq
  * tez javob berilgan lidlar yaxshiroq konvert bo'ladi
"""
import numpy as np
import pandas as pd

SOURCES = ["website", "instagram", "telegram", "referral", "ads", "cold_call"]
INDUSTRIES = ["retail", "it", "manufacturing", "education", "medicine", "logistics", "other"]
COMPANY_SIZES = ["1-10", "11-50", "51-200", "200+"]

CATEGORICAL = ["source", "industry", "company_size"]
NUMERIC = ["pages_visited", "time_on_site_min", "viewed_pricing", "email_opens", "response_time_hours", "budget_mln"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "converted"

# Tushuntirishlar uchun o'zbekcha nomlar
LABELS = {
    "source": "Lid manbasi", "industry": "Soha", "company_size": "Kompaniya hajmi",
    "pages_visited": "Ko'rilgan sahifalar", "time_on_site_min": "Saytdagi vaqt (daq.)",
    "viewed_pricing": "Narxlar sahifasini ko'rgan", "email_opens": "Email ochishlar",
    "response_time_hours": "Menejer javob vaqti (soat)", "budget_mln": "Byudjet (mln so'm)",
}

# Har bir manbaning konversiyaga ta'siri (log-odds)
SOURCE_EFFECT = {"referral": 1.4, "website": 0.4, "telegram": 0.3, "instagram": 0.0, "ads": -0.3, "cold_call": -1.0}
SIZE_EFFECT = {"1-10": -0.4, "11-50": 0.2, "51-200": 0.6, "200+": 0.3}


def generate(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "source": rng.choice(SOURCES, n, p=[.22, .25, .2, .1, .15, .08]),
        "industry": rng.choice(INDUSTRIES[:-1], n),
        "company_size": rng.choice(COMPANY_SIZES, n, p=[.35, .35, .2, .1]),
        "pages_visited": rng.poisson(4, n),
        "time_on_site_min": rng.gamma(2, 3, n).round(1),
        "viewed_pricing": rng.random(n) < 0.35,
        "email_opens": rng.poisson(2, n),
        "response_time_hours": rng.exponential(6, n).round(1),
        "budget_mln": rng.lognormal(2.3, 0.8, n).round(1),
    })

    # Logistik model asosida "haqiqiy" ehtimollik — keyin tasodifiy natija
    logit = (
        -2.2
        + df["source"].map(SOURCE_EFFECT)
        + df["company_size"].map(SIZE_EFFECT)
        + 0.12 * df["pages_visited"]
        + 0.05 * df["time_on_site_min"]
        + 1.1 * df["viewed_pricing"]
        + 0.15 * df["email_opens"]
        - 0.06 * df["response_time_hours"]
        + 0.01 * df["budget_mln"]
    )
    prob = 1 / (1 + np.exp(-logit))
    df[TARGET] = (rng.random(n) < prob).astype(int)
    return df


class DataError(ValueError):
    """Yuklangan ma'lumotda xato (foydalanuvchiga tushunarli matn bilan)."""


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Belgi ustunlarini tekshiradi va bir xil ko'rinishga keltiradi (baholash va o'qitish uchun umumiy)."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise DataError(f"Ustunlar yetishmayapti: {', '.join(missing)}")
    if df.empty:
        raise DataError("Fayl bo'sh")
    out = df[FEATURES].copy()
    for c in CATEGORICAL:
        out[c] = out[c].astype(str).str.strip().str.lower()
    out["viewed_pricing"] = out["viewed_pricing"].map(
        lambda v: str(v).strip().lower() in {"1", "1.0", "true", "yes", "ha"}).astype(int)
    for c in NUMERIC:
        out[c] = pd.to_numeric(out[c], errors="coerce").clip(lower=0)
    # bo'sh kataklar median bilan to'ldiriladi; butun ustun bo'sh bo'lsa — 0
    out[NUMERIC] = out[NUMERIC].fillna(out[NUMERIC].median()).fillna(0)
    return out


def validate_training_frame(df: pd.DataFrame, min_rows: int = 200) -> pd.DataFrame:
    """CSV'dan kelgan o'quv ma'lumotini (belgilar + natija) tekshiradi va tozalaydi."""
    if TARGET not in df.columns:
        raise DataError(f"Ustunlar yetishmayapti: {TARGET}")
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    target = pd.to_numeric(df[TARGET], errors="coerce")
    if not target.isin([0, 1]).all():
        raise DataError(f"'{TARGET}' ustuni faqat 0 yoki 1 bo'lishi kerak")
    if len(df) < min_rows:
        raise DataError(f"Kamida {min_rows} ta qator kerak (hozir {len(df)})")
    positives = int(target.sum())
    if min(positives, len(df) - positives) < 30:
        raise DataError("Har bir sinfdan (sotib olgan / olmagan) kamida 30 ta misol kerak")
    out = clean_features(df)
    out[TARGET] = target.astype(int)
    return out
