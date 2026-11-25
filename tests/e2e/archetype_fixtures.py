"""Synthetic fixtures for the 4 dataset archetypes (deterministic)."""
from __future__ import annotations

import numpy as np
import pandas as pd

COUNTRIES = ["United Kingdom", "Germany", "France", "EIRE", "Spain", "Netherlands", "Belgium", "Switzerland", "Portugal", "Australia",
             "Norway", "Italy", "Finland", "Iceland"]


def retail_returns(seed: int = 5) -> pd.DataFrame:
    """Archetype 1: transactional retail with cancellations/returns, mixed date formats, missing customer ids, partial trailing year."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2010-01-04", "2011-12-09", freq="D")
    rows = []
    inv = 10000
    probs = np.array([40, 10, 8, 6, 5, 4, 3, 2, 2, 2, 1, 1, 1, 1], dtype=float)
    probs /= probs.sum()
    for d in rng.choice(days, 1400):
        inv += 1
        n_lines = int(rng.integers(1, 4))
        cust = int(rng.integers(1000, 1120)) if rng.random() > 0.15 else None
        country = str(rng.choice(COUNTRIES, p=probs))
        for _ in range(n_lines):
            sku = f"S{int(rng.integers(1, 40)):03d}"
            rows.append((str(inv), sku, f"PRODUCT {sku}", int(rng.integers(1, 12)), pd.Timestamp(d) + pd.Timedelta(hours=int(rng.integers(8, 18)), minutes=int(rng.integers(0, 59))),
                         round(float(rng.uniform(0.8, 12.0)), 2), cust, country))
    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"])
    _first = ["Asha", "Rahul", "Meera", "Vikram", "Sana", "Arjun", "Divya", "Karthik", "Elena", "Tomas"]
    _last = ["Rao", "Iyer", "Shah", "Nair", "Khan", "Patel", "Reddy", "Menon", "Weber", "Novak"]
    # mega-order that is fully cancelled the next day (must NOT inflate Net Revenue)
    mega = [("900001", "MEGA1", "PAPER CRAFT , LITTLE BIRDIE", 80995, pd.Timestamp("2011-06-10 09:15"), 2.08, 16446, "United Kingdom"),
            ("C900002", "MEGA1", "PAPER CRAFT , LITTLE BIRDIE", -80995, pd.Timestamp("2011-06-10 09:27"), 2.08, 16446, "United Kingdom"),
            # partial return: 4 of 10 units
            ("900003", "P1", "PARTIAL ITEM", 10, pd.Timestamp("2011-03-02 11:00"), 5.0, 1500, "Germany"),
            ("C900004", "P1", "PARTIAL ITEM", -4, pd.Timestamp("2011-03-05 12:00"), 5.0, 1500, "Germany"),
            # credit note with no traceable original sale
            ("C900005", "Z9", "ORPHAN CREDIT", -3, pd.Timestamp("2011-04-01 10:00"), 9.0, 1600, "France"),
            # stock write-offs: zero price, negative quantity, no customer (not returns)
            ("900006", "DMG", "damaged", -5, pd.Timestamp("2011-04-02 10:00"), 0.0, None, "United Kingdom")]
    df = pd.concat([df, pd.DataFrame(mega, columns=df.columns)], ignore_index=True)

    def _person(cid):
        if cid is None or pd.isna(cid):
            return (None, None)
        i = int(cid)
        first, last = _first[i % 10], _last[(i // 10) % 10]
        return (f"{first} {last}", f"{first.lower()}.{last.lower()}{i}@example.com")
    people = df["Customer ID"].map(_person)
    df["Customer Name"] = people.map(lambda p: p[0])
    df["email_id"] = people.map(lambda p: p[1])
    # mixed date formats in ONE column: ISO, DD/MM/YYYY HH:MM (day > 12 so it is unambiguous), and US MM/DD/YYYY
    out = df["InvoiceDate"].copy().astype(object)
    sel = df.index[(df["InvoiceDate"].dt.day > 12)]
    third = len(sel) // 3
    for i in sel[:third]:
        out.at[i] = df.at[i, "InvoiceDate"].strftime("%d/%m/%Y %H:%M")
    for i in sel[third:2 * third]:
        out.at[i] = df.at[i, "InvoiceDate"].strftime("%m/%d/%Y %H:%M:%S")
    for i in df.index.difference(sel[: 2 * third]):
        out.at[i] = df.at[i, "InvoiceDate"].strftime("%Y-%m-%d %H:%M:%S")
    df["InvoiceDate"] = out
    return df


def churn_no_dates(seed: int = 11) -> pd.DataFrame:
    """Archetype 2: classification / churn dataset with NO date column, ids, categorical + numeric features, a few nulls."""
    rng = np.random.default_rng(seed)
    n = 900
    tenure = rng.integers(1, 72, n)
    monthly = np.round(rng.uniform(18, 118, n), 2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
    churn_p = 0.08 + 0.35 * (contract == "Month-to-month") - 0.002 * tenure
    churn = np.where(rng.random(n) < np.clip(churn_p, 0.02, 0.9), "Yes", "No")
    df = pd.DataFrame({
        "customerID": [f"C{100000 + i}" for i in range(n)], "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.integers(0, 2, n), "tenure": tenure, "Contract": contract,
        "PaymentMethod": rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n),
        "MonthlyCharges": monthly, "TotalCharges": np.round(monthly * tenure * rng.uniform(0.9, 1.1, n), 2), "Churn": churn,
    })
    df.loc[rng.choice(n, 12, replace=False), "TotalCharges"] = np.nan
    return df


def star_schema(seed: int = 21) -> dict[str, pd.DataFrame]:
    """Archetype 3: fact table + dimension tables linked by foreign keys."""
    rng = np.random.default_rng(seed)
    customers = pd.DataFrame({"customer_key": range(1, 61), "customer_segment": rng.choice(["Consumer", "Corporate", "Home Office"], 60),
                              "region": rng.choice(["North", "South", "East", "West"], 60)})
    products = pd.DataFrame({"product_key": range(1, 31), "product_name": [f"Product {i}" for i in range(1, 31)],
                             "category": rng.choice(["Furniture", "Technology", "Office Supplies"], 30), "unit_cost": np.round(rng.uniform(2, 60, 30), 2)})
    dates = pd.date_range("2023-01-01", "2024-06-30", freq="D")
    n = 1500
    fact = pd.DataFrame({
        "order_id": [f"ORD-{i:05d}" for i in range(n)], "order_date": rng.choice(dates, n).astype("datetime64[ns]"),
        "customer_key": rng.integers(1, 61, n), "product_key": rng.integers(1, 31, n), "quantity": rng.integers(1, 8, n),
        "unit_price": np.round(rng.uniform(5, 150, n), 2),
    })
    fact["sales_amount"] = np.round(fact["quantity"] * fact["unit_price"], 2)
    return {"fact_sales": fact, "dim_customer": customers, "dim_product": products}


def survey_crm_pii(seed: int = 31) -> pd.DataFrame:
    """Archetype 4: messy survey/CRM export - PII in several shapes, mixed date formats, junk headers, nulls."""
    rng = np.random.default_rng(seed)
    n = 400
    first = rng.choice(["Asha", "Rahul", "Meera", "Vikram", "Sana", "Arjun", "Divya", "Karthik"], n)
    last = rng.choice(["Rao", "Iyer", "Shah", "Nair", "Khan", "Patel", "Reddy", "Menon"], n)
    names = [f"{a} {b}" for a, b in zip(first, last)]
    emails = [f"{a.lower()}.{b.lower()}{i}@example.com" for i, (a, b) in enumerate(zip(first, last))]
    base = pd.Timestamp("2024-01-05")
    dates = []
    for i in range(n):
        d = base + pd.Timedelta(days=int(rng.integers(0, 300)))
        dates.append([d.strftime("%Y-%m-%d"), d.strftime("%d/%m/%Y"), d.strftime("%m/%d/%Y"), d.strftime("%d %b %Y")][i % 4] if d.day > 12 else d.strftime("%Y-%m-%d"))
    df = pd.DataFrame({
        "Customer Name": names, "email_id": emails, "Phone No": rng.integers(7000000000, 9999999999, n),
        "Survey Date": dates, "Satisfaction (1-10)": rng.integers(1, 11, n), "NPS Score": rng.integers(0, 11, n),
        "City": rng.choice(["Bengaluru", "Mumbai", "Delhi", "Chennai", "Pune"], n),
        "Comments": ["call me on 99999 88888 or mail " + e if i % 25 == 0 else "ok" for i, e in enumerate(emails)],
        "Annual Income": np.round(rng.uniform(250000, 2500000, n), 0),
    })
    df.loc[rng.choice(n, 25, replace=False), "Satisfaction (1-10)"] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "Annual Income"] = np.nan
    return df
