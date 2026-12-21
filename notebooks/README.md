# Tahlil

Ma'lumotni tezkor tekshirish uchun:

```python
from app.data import generate
df = generate()
print(df.groupby("source")["converted"].mean().sort_values(ascending=False))
```

Demo (sintetik) ma'lumotdagi natija:

| Manba | Konversiya |
|---|---|
| referral (tavsiya) | 62% |
| website | 39% |
| telegram | 37% |
| instagram | 32% |
| ads (reklama) | 24% |
| cold_call | 15% |

Narxlar sahifasini ko'rganlar 50%, ko'rmaganlar 27% konvert bo'lgan.
Bu kabi tahlil marketing byudjetini qaysi kanalga yo'naltirishni hal qilishda yordam beradi.
