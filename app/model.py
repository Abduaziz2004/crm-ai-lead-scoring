"""
Lid baholash (lead scoring) modeli.

O'qitish jarayoni:
    1. Ikki nomzod model 5-fold cross-validation bilan solishtiriladi:
         * Logistic Regression — sodda, barqaror, chiziqli bog'liqliklar uchun
         * Gradient Boosting  — murakkab (chiziqsiz) qonuniyatlarni topadi
       Eng yaxshi ROC-AUC bergani tanlanadi (kichik ma'lumotda ko'pincha sodda model yutadi).
    2. Tanlangan model ajratilgan test to'plamida baholanadi: ROC-AUC, Brier, lift.
    3. "hot / warm / cold" chegaralari ehtimollar taqsimotidan olinadi:
       masalan eng yuqori 20% — hot. Shunda menejerlar soni bilan qo'ng'iroqlar soni mos tushadi.
    4. Model + metama'lumot (versiya, sana, metrikalar) bitta faylga saqlanadi.

Har bir bashorat tushuntiriladi: har bir omil "o'rtacha lid" qiymatiga almashtirilganda
ehtimollik qanchaga o'zgarishi hisoblanadi (model turidan qat'i nazar ishlaydi).
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, FEATURES, LABELS, NUMERIC, TARGET, generate

MODEL_FILE = "lead_scoring.joblib"


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])


CANDIDATES = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000),
    "gradient_boosting": lambda: GradientBoostingClassifier(
        n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=42),
}


def build_pipeline(name: str) -> Pipeline:
    return Pipeline([("pre", _preprocessor()), ("clf", CANDIDATES[name]())])


@dataclass
class ModelBundle:
    pipe: Pipeline
    algorithm: str
    version: str
    trained_at: str
    data_source: str
    n_rows: int
    metrics: dict
    thresholds: dict               # {"hot": p, "warm": p}
    reference: dict                # "o'rtacha lid" — tushuntirish uchun bazaviy qiymatlar
    cv_scores: dict = field(default_factory=dict)

    # ---- bashorat ----
    def predict_proba(self, rows: list[dict] | pd.DataFrame) -> np.ndarray:
        df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        return self.pipe.predict_proba(df[FEATURES])[:, 1]

    def tier(self, p: float) -> str:
        if p >= self.thresholds["hot"]:
            return "hot"
        if p >= self.thresholds["warm"]:
            return "warm"
        return "cold"

    def score(self, rows: list[dict]) -> list[dict]:
        return [{"probability": round(float(p), 3), "score": int(round(p * 100)), "tier": self.tier(p)}
                for p in self.predict_proba(rows)]

    def explain(self, row: dict, top: int = 5) -> list[dict]:
        """
        Omillar hissasi: har bir belgini "o'rtacha lid" qiymatiga almashtirib, ehtimollik
        qanchaga tushishi/ko'tarilishini o'lchaymiz. Musbat — ballni oshirgan omil.
        Barcha variantlar bitta predict_proba chaqiruvida hisoblanadi (tez).
        """
        variants = [row] + [{**row, f: self.reference[f]} for f in FEATURES]
        probs = self.predict_proba(variants)
        base = probs[0]
        factors = [
            {"feature": f, "label": LABELS[f], "value": row[f], "impact": round(float(base - p), 3)}
            for f, p in zip(FEATURES, probs[1:], strict=True)
        ]
        factors.sort(key=lambda x: abs(x["impact"]), reverse=True)
        return [x for x in factors[:top] if abs(x["impact"]) >= 0.005]

    def global_importance(self, sample: pd.DataFrame, top: int = 9) -> list[dict]:
        """Umumiy ta'sir: har bir omil bo'yicha o'rtacha |hissa| (marketing uchun)."""
        base = self.predict_proba(sample)
        out = []
        for f in FEATURES:
            alt = sample.copy()
            alt[f] = self.reference[f]
            out.append({"feature": f, "label": LABELS[f],
                        "importance": round(float(np.mean(np.abs(base - self.predict_proba(alt)))), 4)})
        out.sort(key=lambda x: x["importance"], reverse=True)
        return out[:top]

    def info(self) -> dict:
        return {"algorithm": self.algorithm, "version": self.version, "trained_at": self.trained_at,
                "data_source": self.data_source, "n_rows": self.n_rows, "metrics": self.metrics,
                "thresholds": {k: round(v, 3) for k, v in self.thresholds.items()}, "cv_roc_auc": self.cv_scores}


def _reference(df: pd.DataFrame) -> dict:
    ref = {c: df[c].mode().iloc[0] for c in CATEGORICAL}
    ref |= {c: float(df[c].median()) for c in NUMERIC}
    return ref


def _lift_table(y: np.ndarray, p: np.ndarray, buckets: int = 5) -> list[dict]:
    """Lidlarni ehtimollik bo'yicha 5 guruhga bo'lib, har birida haqiqiy konversiyani ko'rsatadi."""
    order = np.argsort(-p)
    groups = np.array_split(order, buckets)
    base = y.mean()
    rows = []
    for i, g in enumerate(groups, 1):
        rate = float(y[g].mean())
        rows.append({"segment": f"{(i - 1) * 100 // buckets}–{i * 100 // buckets}%", "conversion": round(rate, 3),
                     "lift": round(rate / base, 2) if base else 0.0,
                     "captured": round(float(y[g].sum() / y.sum()), 3) if y.sum() else 0.0})
    return rows


def train(df: pd.DataFrame | None = None, *, hot_share: float = 0.2, warm_share: float = 0.3,
          data_source: str = "synthetic") -> ModelBundle:
    """Modelni o'qitadi va baholaydi. df berilmasa — sintetik demo ma'lumot."""
    if df is None:
        df = generate()
    X, y = df[FEATURES], df[TARGET].astype(int)

    # 1) Model tanlash — faqat o'quv qismida cross-validation (test to'plamiga "qaramaymiz")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = {name: round(float(cross_val_score(build_pipeline(name), X_train, y_train, cv=cv,
                                                   scoring="roc_auc").mean()), 3) for name in CANDIDATES}
    best = max(cv_scores, key=cv_scores.get)

    # 2) Test to'plamida halol baholash
    pipe = build_pipeline(best).fit(X_train, y_train)
    p_test = pipe.predict_proba(X_test)[:, 1]
    y_arr = y_test.to_numpy()
    lift = _lift_table(y_arr, p_test)
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_arr, p_test)), 3),
        "brier": round(float(brier_score_loss(y_arr, p_test)), 3),
        "conversion_rate": round(float(y.mean()), 3),
        "top20_lift": lift[0]["lift"],
        "lift_table": lift,
    }

    # 3) Yakuniy model barcha ma'lumotda o'qitiladi; chegaralar taqsimotdan olinadi
    pipe = build_pipeline(best).fit(X, y)
    p_all = pipe.predict_proba(X)[:, 1]
    thresholds = {"hot": float(np.quantile(p_all, 1 - hot_share)),
                  "warm": float(np.quantile(p_all, 1 - hot_share - warm_share))}

    now = datetime.now(UTC)
    return ModelBundle(pipe=pipe, algorithm=best, version=now.strftime("%Y%m%d-%H%M%S"),
                       trained_at=now.isoformat(timespec="seconds"), data_source=data_source, n_rows=len(df),
                       metrics=metrics, thresholds=thresholds, reference=_reference(X), cv_scores=cv_scores)


def save(bundle: ModelBundle, model_dir: Path) -> Path:
    """Atomar saqlash: avval vaqtinchalik faylga, so'ng nomini almashtirish (yarim yozilgan fayl qolmaydi)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / MODEL_FILE
    fd, tmp = tempfile.mkstemp(dir=model_dir, suffix=".tmp")
    os.close(fd)
    joblib.dump(bundle, tmp)
    os.replace(tmp, target)
    return target


def load_or_train(model_dir: Path) -> ModelBundle:
    path = model_dir / MODEL_FILE
    if path.exists():
        try:
            obj = joblib.load(path)
            if isinstance(obj, ModelBundle):
                return obj
        except Exception:  # noqa: BLE001 — buzilgan/eskirgan fayl: qayta o'qitamiz, servis to'xtamaydi
            pass
    bundle = train()                 # birinchi ishga tushish yoki eski (v1) format
    save(bundle, model_dir)
    return bundle


if __name__ == "__main__":
    # MUHIM: `python -m app.model` da bu fayl `__main__` nomi bilan ishlaydi; agar shu yerdagi klass bilan
    # saqlansak, pickle uni `__main__.ModelBundle` deb yozadi va server uni o'qiy olmaydi.
    # Shuning uchun modulni o'z nomi bilan qayta import qilamiz.
    from app import model as m
    from app.config import get_settings

    s = get_settings()
    b = m.train(hot_share=s.hot_share, warm_share=s.warm_share)
    m.save(b, s.model_dir)
    print(f"[OK] {b.algorithm}: ROC-AUC {b.metrics['roc_auc']}, top-20% lift x{b.metrics['top20_lift']}, "
          f"CV: {b.cv_scores}")
