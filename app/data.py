"""
Sintetik (sun'iy) o'quv ma'lumotlari generatori.

Haqiqiy loyihada bu ma'lumotlar CRM bazasidan olinadi: o'tgan lidlar va
ularning natijasi (bitimga aylandimi yoki yo'q). Bu yerda real hayotga yaqin
qonuniyatlar bilan ma'lumot yaratamiz, masalan:
  * tavsiya (referral) orqali kelgan lidlar ko'proq sotib oladi
  * saytda ko'p vaqt o'tkazgan va narxlar sahifasini ko'rganlar issiqroq
  * tez javob berilgan lidlar yaxshiroq konvert bo'ladi
"""
import numpy as np
import pandas as pd

SOURCES = ["website", "instagram", "telegram", "referral", "ads", "cold_call"]
INDUSTRIES = ["retail", "it", "manufacturing", "education", "medicine", "logistics"]
COMPANY_SIZES = ["1-10", "11-50", "51-200", "200+"]

# Har bir manbaning konversiyaga ta'siri (log-odds)
SOURCE_EFFECT = {"referral": 1.4, "website": 0.4, "telegram": 0.3, "instagram": 0.0, "ads": -0.3, "cold_call": -1.0}
SIZE_EFFECT = {"1-10": -0.4, "11-50": 0.2, "51-200": 0.6, "200+": 0.3}


def generate(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "source": rng.choice(SOURCES, n, p=[.22, .25, .2, .1, .15, .08]),
        "industry": rng.choice(INDUSTRIES, n),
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
    df["converted"] = (rng.random(n) < prob).astype(int)
    return df
