"""Generate a realistic Indian retail sales dataset with PLANTED anomalies.

Because we know exactly what we hid in the data, we can score whether the agent
finds it (see score_run.py). That turns a demo into an evaluation.

    python sample_data/make_sample.py      -> sample_data/sales.csv + planted.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
HERE = Path(__file__).parent

cities = {"Mumbai": 1.3, "Delhi": 1.2, "Bengaluru": 1.25, "Chennai": 1.0, "Kolkata": 0.9,
          "Hyderabad": 1.05, "Pune": 0.95, "Jaipur": 0.75}
categories = {"Electronics": 4200, "Groceries": 650, "Fashion": 1500, "Home": 2100, "Beauty": 800}
channels = ["Store", "App", "Website"]
dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")

rows = []
for d in dates:
    festive = 1.6 if (d.month == 10 or (d.month == 11 and d.day <= 15)) else 1.0  # Diwali season
    weekend = 1.15 if d.day_of_week >= 5 else 1.0
    for city, cmult in cities.items():
        for _ in range(rng.poisson(6)):
            cat = rng.choice(list(categories))
            ch = rng.choice(channels, p=[0.45, 0.35, 0.20])
            qty = int(rng.integers(1, 5))
            price = categories[cat] * rng.lognormal(0, 0.25)
            disc = float(rng.choice([0, 0.05, 0.1, 0.2], p=[0.5, 0.25, 0.15, 0.10]))
            revenue = qty * price * (1 - disc) * cmult * festive * weekend
            rows.append([d.date(), city, cat, ch, qty, round(price, 2), disc, round(revenue, 2),
                         round(float(np.clip(rng.normal(4.2, 0.6), 1, 5)), 1)])

df = pd.DataFrame(rows, columns=["date", "city", "category", "channel", "quantity",
                                 "unit_price", "discount", "revenue", "rating"])

planted = []
# 1) Pune App outage: almost no App orders 2025-06-10..2025-06-24
mask = (df.city == "Pune") & (df.channel == "App") & (pd.to_datetime(df.date).between("2025-06-10", "2025-06-24"))
df = df[~mask]
planted.append({"id": "pune_app_outage", "keywords": [["pune"], ["app"], ["june", "jun ", "2025-06", "-06-"],
                ["drop", "fell", "fall", "decreas", "declin", "vanish", "collaps", "outage", "no orders", "zero", "plunge",
                 "lower", "below", "fewer", "less", "dip", "lowest", "reduc", "gap", "missing"]],
                "wrong": [r"\b(increased?|rose|grew|surged?|higher)\b"],
                "desc": "Pune App orders vanish 10-24 June 2025"})
# 2) Pricing bug: 25 Electronics orders priced 100x in Jaipur
idx = df[(df.city == "Jaipur") & (df.category == "Electronics")].sample(25, random_state=1).index
df.loc[idx, "unit_price"] *= 100
df.loc[idx, "revenue"] *= 100
planted.append({"id": "jaipur_price_bug", "keywords": [["jaipur"], ["unit_price", "unit price", "price"], ["outlier", "extreme", "100x", "x100", "anomal", "error", "robust sd", "sds from", "sds above"]],
                "wrong": [r"\b(lower|cheaper|smaller)\b"],
                "desc": "25 Jaipur Electronics orders have unit_price x100"})
# 3) Heavy discounts hurt ratings in Fashion
f = df.category == "Fashion"
df.loc[f & (df.discount >= 0.2), "rating"] = (df.loc[f & (df.discount >= 0.2), "rating"] - 1.2).clip(1, 5)
planted.append({"id": "fashion_discount_rating", "keywords": [["fashion"], ["discount"], ["rating"],
                ["lower", "drop", "decreas", "reduc", "negative", "fall", "hurt", "worse", "declin",
                 "inverse", "-0.", "less", "below", "fewer"]],
                "wrong": [r"\bweaker\b", r"\bless negative\b", r"\bpositive\b", r"\bhigher ratings?\b",
                          r"\bratings? (is|are|were) higher\b"],
                "desc": "20% discounted Fashion orders have ~1.2 lower ratings"})
# 4) Missing ratings concentrated on the Website channel
w = df[df.channel == "Website"].sample(frac=0.3, random_state=2).index
df.loc[w, "rating"] = np.nan
planted.append({"id": "website_missing_ratings", "keywords": [["website"], ["missing", "null", "nan"], ["rating"]],
                "wrong": [r"\b(fewer|less|lower)\b.{0,30}\bmissing\b"],
                "desc": "30% of Website orders have missing rating"})

df = df.sample(frac=1, random_state=3).sort_values("date").reset_index(drop=True)
df.insert(0, "order_id", [f"ORD{100000 + i}" for i in range(len(df))])
df.to_csv(HERE / "sales.csv", index=False)
(HERE / "planted.json").write_text(json.dumps(planted, indent=2))
print(f"Wrote {len(df):,} rows to {HERE / 'sales.csv'} with {len(planted)} planted anomalies.")
