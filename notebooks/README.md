# Tahlil

Modelni tezkor tekshirish uchun:

```python
from app.data import generate
df = generate()
print(df.groupby("source")["converted"].mean().sort_values(ascending=False))
# referral    ~0.45
# website     ~0.30
# ...
# cold_call   ~0.10
```

Bu kabi tahlil marketing byudjetini qaysi kanalga yo'naltirishni hal qilishda yordam beradi.
