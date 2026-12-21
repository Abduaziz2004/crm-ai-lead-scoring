# 🧠 CRM AI Lead Scoring

**Sun'iy intellekt** yordamida har bir lidga 0–100 ball beradigan servis. Menejerlar "issiq" mijozlarga birinchi bo'lib qo'ng'iroq qiladi — natijada konversiya oshadi, vaqt tejaladi.

> Machine-learning lead scoring microservice: scikit-learn Gradient Boosting pipeline served via FastAPI, with explainable feature importance and batch scoring.

## ✨ Imkoniyatlar
- 🎯 **Bashorat** — lidning bitimga aylanish ehtimoli (%) va ball
- 🔥 **Toifalash** — `hot / warm / cold` + menejerga aniq tavsiya
- 📦 **Batch** — yuzlab lidlarni bitta so'rovda baholash
- 🔍 **Tushuntiriladigan AI** — qaysi omillar eng muhim (`/model/insights`)
- 🔁 **Qayta o'qitish** — `/model/retrain`
- 📖 Swagger hujjatlari, Pydantic validatsiya, pytest testlar

## 🧮 Model
| Bosqich | Usul |
|---|---|
| Kategorik belgilar | One-Hot Encoding |
| Sonli belgilar | StandardScaler |
| Algoritm | GradientBoostingClassifier |
| Baholash | ROC-AUC ≈ 0.71 (sintetik ma'lumotda; real CRM tarixida qayta o'qitiladi) |

Belgilar: lid manbasi, soha, kompaniya hajmi, saytdagi sahifalar soni va vaqt, narxlar sahifasini ko'rgani, email ochishlar, menejer javob vaqti, byudjet.

## 🚀 Ishga tushirish
```bash
pip install -r requirements.txt
python -m app.model              # modelni o'qitish
uvicorn app.main:app --reload    # http://127.0.0.1:8000/docs
pytest -q
```

## 📡 Namuna
```bash
curl -X POST localhost:8000/score -H "Content-Type: application/json" -d '{
  "source":"referral","industry":"it","company_size":"51-200","pages_visited":9,
  "time_on_site_min":14,"viewed_pricing":true,"email_opens":4,
  "response_time_hours":1,"budget_mln":30}'
```
```json
{"probability":0.81,"score":81,"tier":"hot","recommendation":"🔥 1 soat ichida qo'ng'iroq qiling va tijoriy taklif yuboring"}
```

## 💼 Buyurtmachi uchun
Sizning CRM'ingizdagi tarixiy ma'lumotlar asosida model qayta o'qitiladi va amoCRM/Bitrix24/maxsus CRM'ga webhook orqali ulanadi — har bir yangi lid avtomatik baholanadi.

MIT License
