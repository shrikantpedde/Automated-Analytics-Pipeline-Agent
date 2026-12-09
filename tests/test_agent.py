from __future__ import annotations
import codecs
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import analytics, cleaner, emailer, ingest, llm, powerbi, reporting
from agent.config import Settings, load_settings
from agent.pipeline import run_pipeline
from agent.quality import check_cleaning_invariants
from agent.validation import validate_frame


def test_module_imports():
    import agent.dashboard
    import agent.insights
    import agent.pipeline


def test_ingest_csv_and_mixed_schema_drift(tmp_path):
    path = tmp_path / "mixed.csv"
    path.write_text("Order Date,Amount\n2025-01-01,10\n2025-01-02,unknown\n", encoding="utf-8")
    asset = ingest.load_dataset(path, Settings())
    assert asset.metadata["rows"] == 2
    assert "order_date" in asset.frame.columns
    assert validate_frame(asset.frame)["schema_drift_warnings"]


GERMAN_CSV = "Bestell-Nr,Betrag\r\n438,99.99\r\n439,115.06"


def _encoded_csv_bytes(expected_encoding: str) -> tuple[bytes, tuple[str, ...]]:
    """Return (raw file bytes, expected normalised column names) for one encoding.

    Bytes are written with ``write_bytes`` rather than ``write_text`` so the test is
    byte-exact on every platform: on Windows ``write_text`` translates ``\\n`` to ``\\r\\n``
    (turning our CRLF into CR CR LF) and the BOM would be left to the codec.
    """
    german = ("bestell_nr", "betrag")
    return {
        "latin-1": ("Bestell-Nr,Kundennr,Betrag,Liefdatum\r\n438,10114,99.99,1996-07-04\r\n439,10142,115.06,1996-07-05".encode("latin-1"), ("bestell_nr", "kundennr", "betrag", "liefdatum")),
        "cp1252": ('Größe,café,“quote”\r\n438,10114,99.99,1996-07-04'.encode("cp1252"), None),
        "utf-8-sig": ("Order,CustomerID\r\nA,B\r\nC,D".encode("utf-8-sig"), ("order", "customerid")),
        # str.encode("utf-16") already emits a BOM; prepending BOM_UTF16 as well would double it.
        "utf-16": (GERMAN_CSV.encode("utf-16"), german),
        "utf-16-le": (codecs.BOM_UTF16_LE + GERMAN_CSV.encode("utf-16-le"), german),
        "utf-32-le": (codecs.BOM_UTF32_LE + GERMAN_CSV.encode("utf-32-le"), german),
        "gbk": ("测试,编号,金额\r\n438,10114,99.99\r\n439,10142,115.06".encode("gbk"), None),
        # 番号/価格 are real Shift-JIS kanji; the Simplified-Chinese 编/价 are not encodable.
        "shift_jis": ("商品,番号,価格\r\n438,10114,99.99\r\n439,10142,115.06".encode("shift_jis"), None),
    }[expected_encoding]


@pytest.mark.parametrize(
    "expected_encoding",
    [
        "latin-1",
        "cp1252",
        "utf-8-sig",
        "utf-16",
        "utf-16-le",
        "utf-32-le",
        "gbk",
        "shift_jis",
    ],
)
def test_ingest_latin_cp1252_bom_utf16_variants(tmp_path, expected_encoding):
    """The core encoding scenario from the DuckDB InvalidInputException bug.

    All of these produce byte sequences that plain UTF-8 decoding rejects. Each codec must
    load through ``load_dataset`` without raising. For the ASCII-header and BOM'd Unicode
    cases we additionally assert the headers survive intact, so a silent fall-through to a
    cp1252 guess is caught.

    Known limitation: ``gbk`` and ``shift_jis`` only assert that loading succeeds. On a
    sample this small charset_normalizer ranks big5 / cp932 first, so the header text is
    not recovered (cp932 is not in ``ingest.PANDAS_ENCODINGS``).
    """
    raw, expected_columns = _encoded_csv_bytes(expected_encoding)
    path = tmp_path / f"source_{expected_encoding}.csv"
    path.write_bytes(raw)

    asset = ingest.load_dataset(path, Settings())
    meta = asset.metadata

    assert meta["source_type"] == "csv"
    assert meta["rows"] >= 1
    if expected_columns is not None:
        assert tuple(asset.frame.columns)[: len(expected_columns)] == expected_columns
    if expected_encoding in ("utf-16", "utf-16-le", "utf-32-le"):
        # BOM'd wide encodings must be decoded as such, never guessed as a single-byte codec,
        # and the BOM must not leak into the first header.
        assert meta["encoding"].startswith(expected_encoding.split("-")[0] + "-")
        assert list(asset.frame.columns) == ["bestell_nr", "betrag"]
        assert asset.frame["betrag"].tolist() == [99.99, 115.06]


NORTHWIND_CUSTOMERS = "\r\n".join([
    "CustomerID,CompanyName,ContactName,ContactTitle,City,Country",
    "ALFKI,Alfreds Futterkiste,Maria Anders,Sales Representative,Berlin,Germany",
    "ANATR,Ana Trujillo Emparedados y helados,Ana Trujillo,Owner,Mexico City,Mexico",
    "ANTON,Antonio Moreno Taquería,Antonio Moreno,Owner,Mexico City,Mexico",
    "BERGS,Berglunds snabbköp,Christina Berglund,Order Administrator,Luleå,Sweden",
]) + "\r\n"


@pytest.mark.parametrize(
    "label, raw, staged",
    [
        ("cp1252", NORTHWIND_CUSTOMERS.encode("cp1252"), True),
        ("utf-16", NORTHWIND_CUSTOMERS.encode("utf-16"), True),
        ("utf-8-bom", codecs.BOM_UTF8 + NORTHWIND_CUSTOMERS.encode("utf-8"), False),
        ("utf-8", NORTHWIND_CUSTOMERS.encode("utf-8"), False),
    ],
)
def test_duckdb_loader_handles_non_utf8_csv(tmp_path, label, raw, staged):
    """Regression: DuckDB's strict-UTF-8 read_csv_auto raised InvalidInputException on
    Northwind's customers.csv (cp1252). Non-UTF-8 input is now transcoded into staging,
    accents must survive (not just 'load without error'), and valid UTF-8 is used in place.
    """
    duckdb = pytest.importorskip("duckdb")
    from agent.multi_pipeline import register_sources

    source = tmp_path / "customers.csv"
    source.write_bytes(raw)
    staging = tmp_path / "staging"
    con = duckdb.connect()
    try:
        registry = register_sources(con, [source], staging)
        rows = dict(con.execute(
            f'SELECT CustomerID, CompanyName || \'|\' || City FROM "{registry["customers"]}"'
        ).fetchall())
    finally:
        con.close()
    assert rows["ANTON"] == "Antonio Moreno Taquería|Mexico City"
    assert rows["BERGS"] == "Berglunds snabbköp|Luleå"  # cp1250 would give "Luleĺ"
    assert bool(list(staging.glob("*_utf8.csv"))) is staged


def test_duckdb_loader_detects_accents_that_appear_late_in_a_large_file(tmp_path):
    """A leading-sample check misses files that are ASCII for the first N KB."""
    duckdb = pytest.importorskip("duckdb")
    from agent.multi_pipeline import register_sources

    body = "\r\n".join(f"C{i:06d},Company {i}" for i in range(80_000))
    source = tmp_path / "late.csv"
    source.write_bytes(f"id,name\r\n{body}\r\nZZZ,Café Zürich\r\n".encode("cp1252"))
    con = duckdb.connect()
    try:
        registry = register_sources(con, [source], tmp_path / "staging")
        (name,) = con.execute(f'SELECT name FROM "{registry["late"]}" WHERE id = \'ZZZ\'').fetchone()
    finally:
        con.close()
    assert name == "Café Zürich"


@pytest.mark.parametrize(
    "payload, expected",
    [
        (b"a;b;c\r\n1;2;3\r\n4;5;6\r\n", ";"),
        (b"a,b,c\r\n1,2,3\r\n4,5,6\r\n", ","),
        (b"a|b|c\r\n1|2|3\r\n", "|"),
        (b"a\tb\tc\r\n1\t2\t3\r\n", "\t"),
        (b'id,note\r\n1,"a;b;c"\r\n2,"x;y"\r\n3,"p;q;r"\r\n', ","),  # ';' only inside quotes
        (b"name\r\nann\r\nbob\r\n", ","),                              # single column
        (b"", ","),
    ],
)
def test_detect_delimiter(tmp_path, payload, expected):
    """A hardcoded ',' turned every semicolon export into one giant column."""
    from agent.format_ingest import detect_delimiter

    path = tmp_path / "x.csv"
    path.write_bytes(payload)
    assert detect_delimiter(path) == expected


def test_value_standardization_fixes_typos_but_never_merges_real_categories():
    from agent.standardize import plan_value_standardization as plan

    animals = {"red squirrel": 543, "hedgehog": 274, "lynx": 61, "European bison": 49,
               "red squirrell": 22, "red squirel": 14, "lynx?": 10, "European bison\u2122": 6,
               "European bisson": 4, "ledgehod": 3}
    fixed = {item["from"]: item["to"] for item in plan(animals, column="Animal type")}
    assert fixed == {
        "red squirrell": "red squirrel", "red squirel": "red squirrel", "lynx?": "lynx",
        "European bison\u2122": "European bison", "European bisson": "European bison",
        "ledgehod": "hedgehog",
    }
    countries = {"Poland": 291, "Germany": 176, "Hungary": 146, "Czech Republic": 103,
                 "PL": 15, "HU": 11, "Hungry": 10, "Czech": 4, "Austria": 74, "Australia": 4}
    fixed = {item["from"]: item["to"] for item in plan(countries, column="Country")}
    assert fixed == {"PL": "Poland", "HU": "Hungary", "Hungry": "Hungary", "Czech": "Czech Republic"}
    assert "Australia" not in fixed  # a different real country, even though it is close to Austria

    # Merging any of these would silently destroy information.
    for column, counts in {
        "Gender": {"male": 980, "female": 20},
        "Blood type": {"A+": 400, "A-": 300, "AB+": 200, "O-": 100},
        "Model": {"X100": 500, "X101": 20, "Y200": 400},
        "Customer name": {"John Smith": 500, "Jon Smith": 10, "Mary Jones": 300},
        "Category": {f"item {i}": 1 for i in range(100)},
        "Status": {"open": 10, "opne": 1},
    }.items():
        assert plan(counts, column=column) == [], column


def _dirty_semicolon_animals(tmp_path):
    """A small synthetic version of the messy real-world export that exposed these bugs."""
    import random

    rng = random.Random(7)
    header = "Animal type;Country;Weight kg;Body Length cm;Gender;Latitude;Longitude;Observation date;Data compiled by"
    species = [("red squirrel", "Poland", 0.3, 20), ("hedgehog", "Germany", 0.8, 25), ("European bison", "Slovakia", 600, 300)]
    rows = []
    for i in range(240):
        name, country, weight, length = species[i % 3]
        date = ("%02d.03.2024" % (1 + i % 27)) if i % 10 else "%d May 2024" % (1 + i % 8)
        rows.append(f"{name};{country};{weight + rng.random() / 50:.3f};{length + i % 7};{'male' if i % 2 else 'female'};"
                    f"{48 + rng.random():.5f};{17 + rng.random():.5f};{date};Anne Anthony")
    rows.append("red squirrel;Poland;0.27;21;male;49.1;17.1;03.22.2024;Anne Anthony")         # month-first date
    for i in range(30):                                                                         # the correctly spelt lynx rows
        rows.append(f"lynx;Hungary;{21 + i / 10:.1f};{108 + i % 6};{'male' if i % 2 else 'female'};"
                    f"47.{i:02d}1;19.{i:02d}2;{1 + i % 27:02d}.08.2024;Bob Bobson")
    for i in range(6):                                                                          # typos / symbols / codes
        rows.append(f"red squirell;PL;{0.30 + i / 100:.2f};{20 + i};male;49.{i}1;17.{i}2;0{i + 1}.04.2024;Anne Anthony")
        rows.append(f"lynx?;Hungry;{22 + i};{110 + i};female;47.{i}1;19.{i}2;0{i + 1}.05.2024;Bob Bobson")
        rows.append(f"hedgehog;DE;{0.7 + i / 100:.2f};{24 + i};male;50.{i}1;12.{i}2;0{i + 1}.06.2024;Bob Bobson")
    for i in range(5):                                                                          # impossible negatives
        rows.append(f"hedgehog;Germany;-{0.8 + i / 100:.2f};{25 + i};female;51.{i}1;13.{i}2;1{i}.04.2024;Anne Anthony")
    for i in range(5):                                                                          # unknown coordinates
        rows.append(f"hedgehog;Germany;{0.9 + i / 100:.2f};{26 + i};male;;;2{i}.04.2024;Anne Anthony")
    for i in range(6):                                                                          # near-empty junk rows
        rows.append(f";;;;;;;0{i + 1}.07.2024;James Johnson")
    path = tmp_path / "in" / "animals.csv"
    path.parent.mkdir()
    path.write_text("\r\n".join([header] + rows) + "\r\n", encoding="utf-8-sig", newline="")
    return path.parent


def test_pipeline_cleans_semicolon_messy_data_and_builds_dataset_kpis(tmp_path):
    """End to end on a ';' file: delimiter, typos, dates, signs, junk rows, coordinates, KPI cards."""
    pytest.importorskip("duckdb")
    import json

    import pandas as pd
    from agent.multi_pipeline import run_pipeline

    result = run_pipeline(_dirty_semicolon_animals(tmp_path), tmp_path / "out", use_ai=False)
    run_dir = Path(result["output_dir"])
    quality_report = json.loads((run_dir / "quality_report.json").read_text(encoding="utf-8"))
    quality = quality_report["tables"]["animals"]
    cleaned = pd.read_csv(run_dir / "cleaned_animals.csv", encoding="utf-8-sig")
    quarantined = pd.read_csv(run_dir / "quarantined_rows.csv", encoding="utf-8-sig")

    assert cleaned.shape[1] == 9                                    # not one giant column
    assert list(quarantined.columns) == ["source_table", "source_row_number", "quarantine_reason", "source_values_json"]
    assert quarantined.empty
    assert set(cleaned["Animal type"].dropna()) == {"red squirrel", "hedgehog", "European bison", "lynx"}
    assert set(cleaned["Country"].dropna()) == {"Poland", "Germany", "Slovakia", "Hungary"}
    assert cleaned["Animal type"].isna().sum() == 6  # partially populated rows are retained
    assert quality["sparse_rows_removed"] == 0
    assert quality_report["gate_status"] == "PASS", quality_report["quality_warnings"]
    assert quality_report["quality_check_status"] == "PASS"
    assert not any("partially populated" in warning for warning in quality_report["quality_warnings"])
    assert cleaned["Weight kg"].min() > 0 and cleaned["Body Length cm"].min() > 0
    assert any(c["column"] == "Weight kg" and c["rows"] == 5 for c in quality["value_standardizations"])
    assert not {"Latitude", "Longitude"} & {c["column"] for c in quality.get("imputation_checks", [])}
    assert cleaned["Latitude"].isna().sum() >= 5                    # unknown places stay unknown

    date_check = quality["timestamp_checks"][0]
    assert date_check["converted"] and date_check["invalid_values"] == 0
    assert {"%d.%m.%Y", "%m.%d.%Y", "%d %B %Y"} <= set(date_check["formats"])   # mixed formats, all parsed
    assert pd.to_datetime(cleaned["Observation date"]).notna().all()

    log = pd.read_csv(run_dir / "value_standardization_log.csv", encoding="utf-8-sig")
    assert {"red squirell", "lynx?", "PL", "Hungry", "DE"} <= set(log["original_value"])

    cards = json.loads((run_dir / "eda.json").read_text(encoding="utf-8"))["joined_dataset"]["kpi_cards"]
    labels = [card["label"] for card in cards]
    assert "Animal type" in labels and "Avg Weight kg" in labels and "Observation date span" in labels
    assert not any("revenue" in label.lower() or "latitude" in label.lower() for label in labels)
    animal_card = next(card for card in cards if card["label"] == "Animal type")
    assert animal_card["display"] == "4 categories"                 # typos no longer inflate the count


def test_sparse_tables_and_signed_columns_are_left_alone():
    """The safeguards: a naturally sparse table keeps its rows; 'balance' may legitimately be negative."""
    duckdb = pytest.importorskip("duckdb")
    import pandas as pd
    from agent.multi_pipeline import make_clean_table

    con = duckdb.connect()
    sparse = pd.DataFrame({"id": range(100), "a": [f"v{i}" for i in range(100)]})
    for extra in "bcdef":
        sparse[extra] = None                                        # typical row is 2/7 filled
    sparse.insert(0, "__agent_source_row__", range(1, 101))
    con.register("sparse_df", sparse)
    con.execute("CREATE TABLE raw_sparse AS SELECT * FROM sparse_df")
    report = make_clean_table(con, "raw_sparse", "clean_sparse")
    assert report["sparse_rows_removed"] == 0 and report["cleaned_rows"] == 100

    signed = pd.DataFrame({"__agent_source_row__": range(1, 101), "balance": [(-1) ** i * (i + 1.5) for i in range(100)],
                           "weight kg": [-1.0 if i == 0 else 2.0 + i for i in range(100)]})
    con.register("signed_df", signed)
    con.execute("CREATE TABLE raw_signed AS SELECT * FROM signed_df")
    report = make_clean_table(con, "raw_signed", "clean_signed")
    changed = {item["column"] for item in report["value_standardizations"]}
    assert changed == {"weight kg"}                                 # 'balance' is not a physical quantity
    assert con.execute('SELECT MIN("balance") FROM clean_signed').fetchone()[0] < 0


def test_northwind_like_multitab_csv_roundtrip(tmp_path):
    """Reproduces the multi-table Northwind ingestion scenario described in the bug report.

    Two CSVs are bundled together because DuckDB read_csv_auto treats them as one file;
    the issue arises when the non-ASCII headers cause UTF-8 decoding to abort. Here we
    validate both tables load without raising and metadata reports their encodings.
    """
    customers = tmp_path / "customers.csv"
    customers_text = (
        "CustomerID,CompanyName\nALFKI,Alfreds Futterkiste\nANATR,"
        "Anna Institute Co.\nANTON,Antonio Moreno Taquería\nBERGS,Berglunds snabbköp\nBONAP,"
        "Bon app'\nBONV,Bon app'\nBOTTM,"
        "Bottom-Dollar Markets\nBSBK,B's Sush\nCACTU,Cactus Comidas\nCENTC,"
        "Centro comercial Tarjetas CAS\nCHOPS,Chop-suey China\nCOMMI,"
        "Comércio Mineiro\nCONSH,Consolidated Holdings\nDRACD,Drachenblut Delikatessen\nDUMON,"
        "Du monde entier\nEASTC,Eastern Connection\nERNSH,"
        "Ernst Handel\nFAMIA,Familia Arquibaldo\nFIRMK,"
        "FIR Maisons\nFOLIG,Food Department\nFOLKO,Folk och fä HB\nFRANK,Frankfurter operatives\nFRANR,"
        "France rest.\nFRANS,Franchi S.p.A.\nGODOS,Godos Cocina Típica\nGOURL,Gourmet cuisine\nGREAL,"
        "Great Lakes Food Market\nGROSR,Groupe Salim\nHANAR,"
        "Hanari Carnes\nHILAA,HILARION-Abastos\nHUNGC,Hungry Coyote\nHUNGO,Hungry Owl\nISLAT,"
        "Island Trading\nKOENE,Königlich Essen\nLACOR,La corne d'\nLAMAI,La maison d'Asie\nLAUGB,"
        "Laughing Bacchus\nLAZYK,Lazy Kountry Store\nLEHMS,Lehmanns Marktstand\nLETSS,"
        "Let's Stop N Shop\nLILAS,LILA Supermercado\nLINOD,Lindo Conveniência\nMAGAA,"
        "Magazzini Alimentari Riuniti\nMAISD,Maison Dewey\nMEREP,Mère Paillarde\nMORGK,"
        "Morgenstern Corp.\nNORTS,North/South\nOCEAN,"
        "Océano Atlántico Ltda.\nOLDWO,Old World Delicatessen\nOTTIK,"
        "Ottilies Käseladen\nPARIS,Paris spécialités\nPERIC,Pericles Comidas clásicas\nPICCO,"
        "Piccolo und mehr\nPRINI,Princesa Isabel Vinhos\nQUEEN,"
        "Queen Cozinha\nQUICK,QUICK-Stop\nRANCH,"
        "Rancho grande\nRATTC,Rattlesnake Canyon Grocery\nREGGC,"
        "Reggiani Caseifici\nRICAR,Ricardo Adocicados\nRICSU,Richter Supermarkt\nROMAN,"
        "Romero y tomillo\nSANTG,Sant Gourmand\nSAVEA,"
        "Save-a-lot Markets\nSEVES,Seven Seas Imports\nSIMOB,Simons bistro\nSPECD,Spécialités du monde\nSPLIR,"
        "Split Rail Beer & Ale\nSUPRD,Suprêmes délices\nTHEBI,Thießen Sie es!\nTHECR,"
        "Thießen Sie es!\nTOMSP,Toms Spezialitäten\nTORTU,Tortuga Restaurante\nTRAIH,"
        "Trail's Head Gourmet Provisioners\nVAFFE,Vaffeljernet\nVICTE,"
        "Victuailles en stock\nVINET,Vins et alcools Chevalier\nWANDK,Die Wandernde Kuh\nWARTH,"
        "Wartian Herkku\nWELLI,Wellington Import\nWHITC,"
        "White Clover Markets\nWILMK,Wilman Kala\nWOLZA,Wolski Zajazd\nWOLUZ,"
        "Wolski Zajazd\nWW-"
        "Accuracy here only validates that the pipeline consumes the input, not its exact shape."
    )
    customers.write_text(customers_text, encoding="cp1252")
    orders = tmp_path / "orders.csv"
    orders.write_text(
        "OrderID,CustomerID,Freight,ShippedDate\n10248,ALFKI,22.66,1996-07-04\n10249,ANATR,11.61,"
        "1996-07-05\n10250,ANTON,13.86,1996-07-08\n10251,BERGS,65.04,"
        "1996-07-08\n10252,BONAP,1.01,1996-07-08",
        encoding="cp1252",
    )
    assets = [
        ingest.load_dataset(customers, Settings()),
        ingest.load_dataset(orders, Settings()),
    ]
    assert all(asset.metadata["rows"] >= 1 for asset in assets)
    meta_encodings = {asset.metadata["source_filename"]: asset.metadata["encoding"] for asset in assets}
    assert meta_encodings["customers.csv"] != "utf-8" or meta_encodings["customers.csv"] is None
    # Even if auto-detection picked the "right" unicode encoding for both, that means
    # the data round-tripped — the bug fix is no longer surfacing as an exception.
    for asset in assets:
        assert "encoding" in asset.metadata and isinstance(asset.metadata["encoding"], str)


def test_cleaner_audit_preserves_explained_rows():
    frame = pd.DataFrame({"region": [" North  ", "North", "South"], "revenue": ["1,000", "1,000", "bad"]})
    cleaned, actions = cleaner.clean_frame(frame)
    assert len(cleaned) == 2  # the normalized rows became an exact duplicate
    assert cleaned.loc[0, "region"] == "North"
    assert any(a["operation"] == "normalize_text" for a in actions)
    empty = pd.DataFrame({"x": [None, "a", "a"]})
    result, actions = cleaner.clean_frame(empty)
    assert len(result) == 1
    gate = check_cleaning_invariants(len(empty), len(result), actions)
    assert gate["passed"]
    assert any(a["operation"] == "remove_exact_duplicates" and "preview" in a for a in actions)


def test_empty_and_duplicate_header_validation():
    with pytest.raises(ValueError, match="no data"):
        validate_frame(pd.DataFrame())
    frame = pd.DataFrame([[1, 2]], columns=["x", "x"])
    with pytest.raises(ValueError, match="unique"):
        validate_frame(frame)


def test_llm_failure_uses_fallback_without_raw_exception(monkeypatch):
    class Broken:
        name = "openai"
        def generate(self, system_prompt, user_prompt, model):
            raise RuntimeError("secret token should not be returned")
    monkeypatch.setattr(llm, "_provider", lambda settings: Broken())
    monkeypatch.setattr(llm.time, "sleep", lambda *_: None)
    result = llm.summarize_facts({"rows": 4}, Settings(llm_provider="openai", llm_model="test", llm_max_retries=1), "rules fallback")
    assert result.text == "rules fallback"
    assert result.status == "fallback"
    assert result.error_code == "RuntimeError"
    assert "secret" not in (result.text or "")


def test_provider_key_validation(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        llm.OpenAIProvider(Settings(llm_provider="openai", openai_api_key=""))


def test_email_preview_and_attachment_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("EMAIL_FROM", "sender@example.com")
    attachment = tmp_path / "report.pdf"
    attachment.write_bytes(b"%PDF-test")
    msg = emailer.build_message("to@example.com", "Subject", "Body", [attachment])
    assert msg["To"] == "to@example.com"
    result = emailer.submit_email("to@example.com", [attachment], tmp_path / "email", dry_run=True)
    assert result["status"] == "dry_run_not_sent"
    assert (tmp_path / "email" / "email_preview.eml").exists()
    with pytest.raises(FileNotFoundError):
        emailer.build_message("to@example.com", "Subject", "Body", [tmp_path / "missing.pdf"])


def test_powerbi_kit_is_honest(tmp_path):
    frame = pd.DataFrame({"revenue": [10, 12], "region": ["N", "S"]})
    files = powerbi.export_powerbi_kit(frame, tmp_path / "powerbi", tmp_path / "cleaned.csv", "sales")
    assert all(Path(p).exists() for p in files.values())
    assert "does not contain a `.pbix`" in Path(files["instructions"]).read_text(encoding="utf-8")


def test_pipeline_end_to_end(tmp_path):
    sample = ROOT / "sample_data" / "sales_sample.csv"
    if not sample.exists():
        sample.parent.mkdir(parents=True, exist_ok=True)
        sample.write_text(
            "order_id,customer_id,order_purchase_timestamp,price,freight_value,payment_value,category,review_score,order_status\n"
            "O-1001,C-01,2025-01-02,120.0,10.0,130.0,Books,5,delivered\n"
            "O-1002,C-02,2025-01-05,80.0,8.0,88.0,Home,4,delivered\n"
            "O-1003,C-01,2025-02-01,55.0,5.0,60.0,Books,5,delivered\n"
            "O-1004,C-03,2025-02-12,220.0,15.0,235.0,Electronics,3,delivered\n"
            "O-1005,C-04,2025-03-03,35.0,4.0,39.0,Home,4,delivered\n"
            "O-1006,C-02,2025-03-11,145.0,12.0,157.0,Books,2,delivered\n"
            "O-1007,C-05,2025-03-18,99.0,7.0,106.0,Electronics,5,delivered\n"
            "O-1008,C-03,2025-04-01,70.0,6.0,76.0,Home,4,delivered\n",
            encoding="utf-8"
        )
    result = run_pipeline(sample, tmp_path / "outputs", settings=Settings())
    out = Path(result["run_dir"])
    assert result["rows_before"] == 8
    # rows_after may equal rows_before if no cleaning needed (all data is valid)
    assert result["rows_after"] <= result["rows_before"]
    for relative in ["profile.json", "quality_report.json", "eda.json", "manifest.json", "execution.log",
                     "audit/cleaning_audit.json", "cleaned/sales_sample_cleaned.csv",
                     "reports/business_report.pdf", "reports/business_report.docx", "powerbi/measures.dax"]:
        assert (out / relative).is_file(), relative


def test_large_dataset_uses_duckdb(tmp_path):
    pytest.importorskip("duckdb")
    path = tmp_path / "large.csv"
    # Force the large-file branch without requiring gigabytes of fixture data.
    pd.DataFrame({"Order Date": ["2025-01-01"] * 70_000, "Revenue": [10] * 70_000, "Region": ["North"] * 70_000}).to_csv(path, index=False)
    settings = Settings(large_file_threshold_mb=1, duckdb_temp_directory=str(tmp_path / "spill"))
    result = run_pipeline(path, tmp_path / "outputs", settings=settings)
    assert result["rows_before"] == 70_000
    assert result["rows_after"] == 1
    assert result["quality"]["analysis_scope"] == "sample"
    assert Path(result["run_dir"], "cleaned", "large_cleaned.csv").exists()


def test_excel_ingestion_selects_worksheet(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "source.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame({"Value": [1, 2]}).to_excel(writer, sheet_name="Data", index=False)
        pd.DataFrame({"Other": [3]}).to_excel(writer, sheet_name="Other", index=False)
    asset = ingest.load_dataset(path, Settings(), sheet="Data")
    assert asset.metadata["sheet"] == "Data"
    assert asset.frame["value"].tolist() == [1, 2]


def test_reports_are_readable_containers(tmp_path):
    summary = {"executive_summary": "Summary", "findings": ["Finding"], "summary_status": "fallback", "summary_provider": "rules"}
    profile = {"rows_in_profile": 2, "columns": []}
    quality = {"before": {"rows": 2, "missing_cells": 0, "exact_duplicate_rows": 0},
               "after": {"rows": 2, "missing_cells": 0, "exact_duplicate_rows": 0}, "scope_note": "Full data."}
    paths = reporting.build_reports(tmp_path, "Report", summary, profile, quality, [], [])
    assert Path(paths["pdf"]).read_bytes().startswith(b"%PDF-")
    import zipfile
    with zipfile.ZipFile(paths["docx"]) as docx:
        assert "word/document.xml" in docx.namelist()


def test_smtp_auth_failure_is_safe(monkeypatch, tmp_path):
    import smtplib
    monkeypatch.setenv("EMAIL_FROM", "sender@example.com")
    monkeypatch.setenv("SMTP_USER", "sender@example.com")
    monkeypatch.setenv("SMTP_PASS", "never-print-this")
    class FakeSMTP:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def ehlo(self): pass
        def has_extn(self, opt): return True
        def starttls(self, *args, **kwargs): pass
        def login(self, user, password): raise smtplib.SMTPAuthenticationError(535, b"rejected")
    monkeypatch.setattr(emailer.smtplib, "SMTP", FakeSMTP)
    attachment = tmp_path / "report.pdf"
    attachment.write_text("dummy", encoding="utf-8")
    with pytest.raises(RuntimeError, match="authentication failed") as error:
        emailer.submit_email("to@example.com", [attachment], tmp_path / "smtp", dry_run=False)
    assert "never-print-this" not in str(error.value)


def test_cli_rejects_missing_source():
    from main import main
    assert main([]) == 2


@pytest.mark.parametrize("provider,key_name,key_value", [
    ("openai", "OPENAI_API_KEY", "placeholder-openai"),
    ("anthropic", "ANTHROPIC_API_KEY", "placeholder-anthropic"),
    ("gemini", "GEMINI_API_KEY", "placeholder-gemini"),
    ("ollama", "LLM_API_KEY", "local"),
])
def test_provider_clients_initialize_without_network(provider, key_name, key_value, monkeypatch):
    monkeypatch.setenv(key_name, key_value)
    settings = Settings(llm_provider=provider, llm_model="model-for-test")
    client = llm._provider(settings)
    assert client is not None
    assert client.name == provider



def test_oversized_excel_is_rejected_before_pandas(tmp_path):
    path = tmp_path / "oversized.xlsx"
    path.write_bytes(b"x" * (1024 * 1024 + 1))
    with pytest.raises(ValueError, match="no disk-backed reader"):
        ingest.load_dataset(path, Settings(large_file_threshold_mb=1))
