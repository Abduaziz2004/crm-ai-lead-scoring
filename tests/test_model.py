"""Model sifati, toifalash va tushuntirishlar mantiqiyligi."""
import numpy as np
import pytest

from app import model
from app.data import DataError, generate, validate_training_frame
from tests.conftest import COLD, HOT, WARM


def test_quality_is_reported_honestly(bundle):
    m = bundle.metrics
    assert m["roc_auc"] > 0.68                    # tasodifiy taxmin = 0.5
    assert m["top20_lift"] > 1.5                  # eng yuqori 20% — o'rtachadan 1.5 baravar yaxshi
    convs = [r["conversion"] for r in m["lift_table"]]
    assert convs[0] > convs[-1]
    assert sum(r["captured"] for r in m["lift_table"]) == pytest.approx(1, abs=0.01)
    assert bundle.algorithm in bundle.cv_scores


def test_tiers_follow_configured_shares(bundle):
    p = bundle.predict_proba(generate(3000, seed=1))
    hot_share = np.mean(p >= bundle.thresholds["hot"])
    assert 0.15 < hot_share < 0.25               # ~20% hot
    assert bundle.tier(1.0) == "hot" and bundle.tier(0.0) == "cold"


def test_ordering(bundle):
    hot, warm, cold = (r["score"] for r in bundle.score([HOT, WARM, COLD]))
    assert hot > warm > cold


@pytest.mark.parametrize("feature, good, bad", [
    ("viewed_pricing", True, False),
    ("source", "referral", "cold_call"),
    ("response_time_hours", 0.5, 40),
])
def test_monotonic_business_logic(bundle, feature, good, bad):
    """Biznes mantiqi: narxlarni ko'rgan, tavsiya bilan kelgan, tez javob olgan lid — issiqroq."""
    assert bundle.predict_proba([{**WARM, feature: good}])[0] > bundle.predict_proba([{**WARM, feature: bad}])[0]


def test_explanation_signs(bundle):
    factors = {f["feature"]: f["impact"]
               for f in bundle.explain({**WARM, "viewed_pricing": True, "source": "cold_call"}, top=9)}
    assert factors["viewed_pricing"] > 0
    assert factors["source"] < 0


def test_save_and_load_roundtrip(tmp_path, bundle):
    model.save(bundle, tmp_path)
    loaded = model.load_or_train(tmp_path)
    assert loaded.version == bundle.version
    assert list(tmp_path.iterdir()) == [tmp_path / model.MODEL_FILE]   # vaqtinchalik fayl qolmagan


def test_validate_training_frame():
    df = generate(300)
    df["viewed_pricing"] = df["viewed_pricing"].map({True: "ha", False: "yo'q"})
    df["source"] = df["source"].str.upper() + " "
    clean = validate_training_frame(df)
    assert set(clean["viewed_pricing"]) <= {0, 1}
    assert clean["source"].str.islower().all()

    with pytest.raises(DataError, match="yetishmayapti"):
        validate_training_frame(df.drop(columns=["budget_mln"]))
    with pytest.raises(DataError, match="0 yoki 1"):
        validate_training_frame(df.assign(converted=5))
    with pytest.raises(DataError, match="Kamida"):
        validate_training_frame(df.head(50))
    with pytest.raises(DataError, match="Har bir sinf"):
        validate_training_frame(df.assign(converted=0))


def test_trains_on_custom_data():
    b = model.train(validate_training_frame(generate(1500, seed=3)), data_source="upload:test.csv")
    assert b.n_rows == 1500 and b.data_source == "upload:test.csv"


def test_clean_features_fills_gaps():
    from app.data import clean_features

    df = generate(5).drop(columns=["converted"])
    df.loc[0, "budget_mln"] = None
    df["pages_visited"] = df["pages_visited"].astype(object)
    df.loc[1, "pages_visited"] = "abc"
    out = clean_features(df)
    assert not out.isna().any().any()
    with pytest.raises(DataError, match="bo'sh"):
        clean_features(df.head(0))


def test_cli_saved_model_is_loadable_by_server(tmp_path):
    """`python -m app.model` saqlagan fayl server tomonidan o'qiladi (pickle __main__ muammosi)."""
    import os
    import subprocess
    import sys

    env = {**os.environ, "MODEL_DIR": str(tmp_path)}
    subprocess.run([sys.executable, "-m", "app.model"], check=True, env=env, capture_output=True)
    import joblib
    assert isinstance(joblib.load(tmp_path / model.MODEL_FILE), model.ModelBundle)


def test_corrupted_model_file_is_retrained(tmp_path):
    (tmp_path / model.MODEL_FILE).write_bytes(b"not a pickle")
    assert isinstance(model.load_or_train(tmp_path), model.ModelBundle)
