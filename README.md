<div align="center">

# 🧠 CRM AI Lead Scoring

**Har bir lidga 0–100 ball beradigan va bu ball _nima sababdan_ chiqqanini tushuntiradigan ML servis**

[![CI](https://github.com/Abduaziz2004/crm-ai-lead-scoring/actions/workflows/ci.yml/badge.svg)](https://github.com/Abduaziz2004/crm-ai-lead-scoring/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/tests-25%20passed-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-97%25-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

*Explainable lead-scoring microservice: model selection by cross-validation (Logistic Regression vs Gradient Boosting), honest hold-out metrics with a lift table, per-lead factor explanations, CSV in / CSV out, retraining on your own CRM history behind an API key with a quality gate, built-in demo UI.*

<img src="docs/ui-warm.png" alt="Demo sahifa" width="900">

</div>

---

## 📌 Qanday muammoni hal qiladi?

Savdo bo'limiga kuniga o'nlab lid keladi, menejerlar esa ularni kelish tartibida qo'ng'iroq qiladi. Natijada sotib olishga tayyor mijoz navbatda kutib, raqobatchiga ketib qoladi.

Servis CRM'dagi **o'tgan lidlar tarixidan** o'rganadi va har bir yangi lid uchun quyidagilarni beradi:
- **ball (0–100)** va toifa: 🔥 issiq, 🌤 iliq yoki ❄️ sovuq;
- **aniq tavsiya:** «1 soat ichida qo'ng'iroq qiling» yoki «email-rassilkaga qo'shing»;
- **sabablar:** «Narxlar sahifasini ko'rgan: +23», «Manba — sovuq qo'ng'iroq: −8». Menejer ballga ko'r-ko'rona ishonmaydi, uning sababini ko'radi.

| 🔥 Issiq lid | ❄️ Sovuq lid |
|---|---|
| <img src="docs/ui-hot.png" width="430"> | <img src="docs/ui-cold.png" width="430"> |

## 📊 Model sifati (halol baholash)

Model o'quv jarayonida ko'rmagan **test to'plamida** baholanadi. Raqamlar demo (sintetik) ma'lumot bo'yicha olingan, real CRM tarixida qayta hisoblanadi:

| Ko'rsatkich | Qiymat | Ma'nosi |
|---|---|---|
| ROC-AUC | **0.73** | 0.5 tasodifiy taxminga teng, 1.0 ideal |
| Top-20% lift | **×1.86** | eng yuqori ball olgan 20% lidda konversiya o'rtachadan 1.86 baravar yuqori |
| Bitimlar ulushi | **37%** | barcha bitimlarning 37% shu 20% lid ichidan chiqadi |

| Segment (ball bo'yicha) | Konversiya | Lift |
|---|---|---|
| 0–20% (eng issiq) | 65% | ×1.86 |
| 20–40% | 41% | ×1.18 |
| 40–60% | 34% | ×0.98 |
| 60–80% | 21% | ×0.61 |
| 80–100% (eng sovuq) | 13% | ×0.37 |

> **Amaliy xulosa:** menejer vaqti cheklangan bo'lsa, birinchi navbatda eng yuqori 20% lidga qo'ng'iroq qilsa, shu ish hajmida bitimlarning 37% ni qamraydi. Tasodifiy tartibda bu ko'rsatkich 20% bo'lardi.

## ✨ Imkoniyatlar

| Endpoint | Vazifasi |
|---|---|
| `POST /score` | bitta lidni baholash, omillar tushuntirishi bilan |
| `POST /score/batch` | 5000 tagacha lidni baholaydi, ball bo'yicha saralaydi va toifalar bo'yicha xulosa beradi |
| `POST /score/csv` | CRM'dan eksport qilingan CSV'ni yuklasangiz, `score`, `tier` va `recommendation` qo'shilgan CSV qaytadi (Excel'da ochiladi) |
| `GET /model` | algoritm, versiya, metrikalar, lift jadvali va toifa chegaralari |
| `GET /model/insights` | qaysi omillar konversiyaga eng ko'p ta'sir qiladi (marketing uchun) |
| `POST /model/train` 🔒 | o'z tarixiy ma'lumotingiz (CSV) bilan qayta o'qitish |
| `GET /` | demo veb-sahifa |
| `GET /docs` | Swagger hujjatlari |

## 🏗 Arxitektura

```mermaid
flowchart LR
    CRM[(CRM / amoCRM / Bitrix24)] -- yangi lid --> API[FastAPI]
    API --> B[ModelBundle<br/>pipeline + metama'lumot]
    B --> S[ball + toifa + sabablar]
    S -- webhook / javob --> CRM
    H[(Tarixiy lidlar CSV)] -- 🔒 /model/train --> T[O'qitish]
    T -- CV: LogReg vs GBM --> Q{ROC-AUC ≥ 0.6?}
    Q -- ha --> B
    Q -- yo'q --> X[eski model qoladi]
```

```
app/
 ├─ main.py      endpointlar, API-kalit himoyasi, CSV kiritish va chiqarish
 ├─ model.py     ⭐ o'qitish, model tanlash, metrikalar, tushuntirish, atomar saqlash
 ├─ data.py      ma'lumot sxemasi, CSV validatsiyasi, sintetik generator
 ├─ schemas.py   Pydantic modellari (422 bilan validatsiya)
 ├─ config.py    muhit o'zgaruvchilari
 └─ static/      demo veb-sahifa (vanilla JS, kutubxonalarsiz)
```

**Muhim yechimlar:**
- **Model tanlash.** Logistic Regression va Gradient Boosting 5-fold cross-validation bilan solishtiriladi va yaxshisi tanlanadi. Demo ma'lumotda sodda model yutadi (0.738 ga 0.722), chunki ma'lumot chiziqli qonuniyat bilan yaratilgan. Murakkab model har doim ham yaxshiroq emas.
- **Tushuntirish.** Har bir omil «o'rtacha lid» qiymatiga almashtirilganda ehtimollik qanchaga o'zgarishi hisoblanadi. Usul model turiga bog'liq emas va barcha variantlar bitta hisob-kitobda olinadi.
- **Toifa chegaralari** qat'iy 70/40 emas, ehtimollar taqsimotidan olinadi: eng yuqori 20% lid issiq, keyingi 30% iliq. Shunda issiq lidlar soni menejerlar quvvatiga mos keladi. Ulushlar `HOT_SHARE` va `WARM_SHARE` orqali sozlanadi.
- **Sifat filtri.** Qayta o'qitilgan model test to'plamida yomon natija bersa (ROC-AUC < 0.6), ishlab turgan model almashtirilmaydi. Natijalari aralashtirilgan ma'lumot bilan test qilingan.
- **Xavfsizlik.** `/model/train` faqat `X-API-Key` bilan ishlaydi (`compare_digest` bilan solishtiriladi). Kalit sozlanmagan bo'lsa, endpoint butunlay o'chiq turadi. Fayl hajmi 20 MB va batch hajmi cheklangan.
- **Atomar saqlash.** Model avval vaqtinchalik faylga yoziladi, so'ng eski fayl o'rniga qo'yiladi. Shu sababli yarim yozilgan model fayli hech qachon qolmaydi.

## 🚀 Ishga tushirish

```bash
git clone https://github.com/Abduaziz2004/crm-ai-lead-scoring.git
cd crm-ai-lead-scoring
```

**Docker** (model obraz yig'ilayotganda o'qitiladi):
```bash
API_KEY=$(python -c "import secrets;print(secrets.token_urlsafe(32))") docker compose up -d --build
# http://localhost:8000      — demo sahifa
# http://localhost:8000/docs — Swagger
```

**Lokal:**
```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m app.model              # o'qitish va metrikalar
uvicorn app.main:app --reload
```

## 📡 Namunalar

```bash
curl -X POST localhost:8000/score -H "Content-Type: application/json" -d '{
  "id": "crm-1042", "source": "website", "industry": "it", "company_size": "51-200",
  "pages_visited": 7, "time_on_site_min": 9, "viewed_pricing": true,
  "email_opens": 3, "response_time_hours": 2, "budget_mln": 25}'
```
```json
{
  "id": "crm-1042", "probability": 0.812, "score": 81, "tier": "hot",
  "recommendation": "🔥 1 soat ichida qo'ng'iroq qiling va tijoriy taklif yuboring",
  "factors": [
    {"feature": "viewed_pricing", "label": "Narxlar sahifasini ko'rgan", "value": true, "impact": 0.234},
    {"feature": "source", "label": "Lid manbasi", "value": "website", "impact": 0.066},
    {"feature": "pages_visited", "label": "Ko'rilgan sahifalar", "value": 7, "impact": 0.059}
  ]
}
```

**CSV fayl orqali** (CRM eksportidan to'g'ridan-to'g'ri foydalanish mumkin):
```bash
curl -F "file=@leads.csv" localhost:8000/score/csv -o scored_leads.csv
```

**O'z tarixiy ma'lumotingiz bilan qayta o'qitish** (CSV'da 9 ta belgi ustuni va `converted` = 0/1):
```bash
curl -H "X-API-Key: $API_KEY" -F "file=@history.csv" localhost:8000/model/train
# {"algorithm":"logistic_regression","version":"20261221-170512","n_rows":4810,"roc_auc":0.76,...}
```

<details><summary>Swagger hujjatlari</summary><img src="docs/swagger.png" width="800"></details>

## 🧪 Testlar

```bash
pip install -r requirements-dev.txt
pytest --cov    # 25 ta test, 97% qamrov
ruff check .
```

Testlar quyidagilarni tekshiradi:
- model sifati chegaralari va lift jadvalining to'g'riligi;
- toifalar ulushi;
- biznes mantig'i: narxlarni ko'rgan, tavsiya bilan kelgan va tez javob olgan lid issiqroq bo'lishi;
- tushuntirish belgilari;
- atomar saqlash;
- CSV validatsiyasi va kiritish/chiqarish;
- API kalit himoyasi;
- sifati past modelning o'rnatilmasligi.

CI har bir push'da Python 3.11, 3.12 va 3.13 da lint va testlarni ishlatadi, model hisobotini chiqaradi, Docker obrazini yig'adi va smoke test o'tkazadi.

## 💼 Buyurtmachilar uchun

Bu servisni sizning biznesingizga quyidagicha moslab beraman:
1. CRM'ingizdagi (amoCRM, Bitrix24 yoki o'zingizning bazangiz) **o'tgan 6–12 oylik lidlarni** eksport qilamiz.
2. Model sizning ma'lumotingizda o'qitiladi va lift jadvali bilan **real samarasi** ko'rsatiladi.
3. CRM'ga webhook orqali ulanadi: har bir yangi lid avtomatik baholanadi, ball va sabablar lid kartasiga yoziladi.
4. Model har oy yangi ma'lumot bilan qayta o'qitiladi. Sifat pasaysa, eski model ishlashda davom etadi.

Natijada menejerlar vaqtini eng istiqbolli mijozlarga sarflaydi, marketing esa qaysi kanal haqiqiy mijoz olib kelayotganini ko'radi.

📩 Bog'lanish: GitHub profilim orqali yoki issue qoldiring.

---

<div align="center">MIT License · © 2026 Abduaziz Tojiboyev</div>
