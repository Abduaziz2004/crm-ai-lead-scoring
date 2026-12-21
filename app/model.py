"""
Lid baholash (lead scoring) modeli.

Pipeline:
    1. Kategorik ustunlar  -> OneHotEncoder
    2. Sonli ustunlar      -> StandardScaler
    3. GradientBoostingClassifier — lidning bitimga aylanish ehtimolini bashorat qiladi

Natija 0–100 ball ko'rinishida beriladi va "issiq / iliq / sovuq" toifaga ajratiladi,
shunda menejer birinchi navbatda eng istiqbolli lidlarga qo'ng'iroq qiladi.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import generate

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "lead_scoring.joblib"

CATEGORICAL = ["source", "industry", "company_size"]
NUMERIC = ["pages_visited", "time_on_site_min", "viewed_pricing", "email_opens",
           "response_time_hours", "budget_mln"]


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])
    clf = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42)
    return Pipeline([("pre", pre), ("clf", clf)])


def train(save: bool = True) -> dict:
    """Modelni o'qitadi, sifatini baholaydi va diskka saqlaydi."""
    df = generate()
    X, y = df[CATEGORICAL + NUMERIC], df["converted"]
    # stratify — train/test'da konversiya ulushi bir xil bo'lishi uchun
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    pipe = build_pipeline().fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 3),
        "conversion_rate": round(float(y.mean()), 3),
        "report": classification_report(y_test, proba > 0.5, output_dict=True, zero_division=0),
    }

    if save:
        MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump(pipe, MODEL_PATH)
    return metrics


def load() -> Pipeline:
    if not MODEL_PATH.exists():
        train()
    return joblib.load(MODEL_PATH)


def tier(score: int) -> str:
    if score >= 70:
        return "hot"
    if score >= 40:
        return "warm"
    return "cold"


def feature_importance(pipe: Pipeline, top: int = 8) -> list[dict]:
    """Qaysi omillar bashoratga eng ko'p ta'sir qilishini ko'rsatadi (tushuntiriladigan AI)."""
    names = pipe.named_steps["pre"].get_feature_names_out()
    imp = pipe.named_steps["clf"].feature_importances_
    order = np.argsort(imp)[::-1][:top]
    return [{"feature": names[i].split("__", 1)[1], "importance": round(float(imp[i]), 4)} for i in order]


def score(pipe: Pipeline, leads: list[dict]) -> list[dict]:
    df = pd.DataFrame(leads)[CATEGORICAL + NUMERIC]
    proba = pipe.predict_proba(df)[:, 1]
    results = []
    for p in proba:
        s = int(round(p * 100))
        results.append({"probability": round(float(p), 3), "score": s, "tier": tier(s)})
    return results


if __name__ == "__main__":
    m = train()
    print(f"[OK] Model o'qitildi. ROC-AUC: {m['roc_auc']}, umumiy konversiya: {m['conversion_rate']:.1%}")
