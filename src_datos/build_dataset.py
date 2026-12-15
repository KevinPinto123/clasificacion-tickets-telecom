"""
build_dataset.py
Pipeline for IEEE paper -- Telecom Ticket Dataset (CM / PM / PLM)

Inputs  : Data/*.json
Outputs : output/dataset_clean.csv
          output/train.csv
          output/test.csv
          output/dataset_report.txt

Requirements:
    pandas>=1.3, scikit-learn>=1.0, imbalanced-learn>=0.9
    Python 3.9+
"""

import json
import re
import math
import hashlib
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from imblearn.over_sampling import SMOTE

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_DIR   = Path("Data")
OUTPUT_DIR = Path("output")
RANDOM_SEED = 42
MIN_RECORDS_WARN = 500

SITE_PRIORITY_MAP = {"A": "Critical", "B": "High", "C": "Medium", "D": "Low"}

# ---------------------------------------------------------------------------
# Category consolidation rules
# ---------------------------------------------------------------------------

# Rows whose category matches any of these are deleted (test/artifact data)
CATEGORY_DROP = {"Test PM Category", "prueba", "Test PLM Category"}

# Direct renames: exact source value --> canonical target
CATEGORY_MAP = {
    "PROACTIVO_PIM"            : "PROACTIVO",
    "Proactivo"                : "PROACTIVO",
    "POST SWAP"                : "Otros",
    "Complemento preventivo"   : "Complemento correctivo",
    "SISTEMA RADIANTE"         : "RADIO",
    "Mantenimientos especiales": "Otros",
}

# Priority normalization: non-standard CM values --> canonical four-level scale
PRIORITY_NORM = {
    "Major"        : "High",
    "Minor"        : "Medium",
    "Warning"      : "Low",
    "Clear"        : "Low",
    "Indeterminate": "Medium",
}

# Partial-match rule: categories whose stripped value equals "Abastecimiento"
# (standalone, without the sub-type suffix) are merged into the dominant variant
# containing "Abastecimiento" + "Operaciones". Resolved at runtime from the data.
_ABAST_STANDALONE = "Abastecimiento"

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _is_null(val) -> bool:
    """Return True for None, NaN, empty string."""
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    return False


def safe_get(record: dict, *keys, default=None):
    """Return first non-null value found among the given keys."""
    for k in keys:
        v = record.get(k)
        if not _is_null(v):
            return v
    return default


def map_site_priority(raw) -> str | None:
    """A_x --> Critical, B_x --> High, C_x --> Medium, D_x --> Low."""
    if _is_null(raw):
        return None
    letter = str(raw).strip()[0].upper()
    return SITE_PRIORITY_MAP.get(letter)


def anonymize_site_id(site_id) -> str | None:
    """MD5 first 6 hex chars -- removes operator-identifiable codes."""
    if _is_null(site_id):
        return None
    return hashlib.md5(str(site_id).encode("utf-8")).hexdigest()[:6]


def parse_dt(val) -> pd.Timestamp | None:
    if _is_null(val):
        return None
    try:
        return pd.to_datetime(str(val))
    except Exception:
        return None


def compute_mtat(created_at, accept_time, updated_at) -> float | None:
    """MTAT in hours. Falls back to updated_at when accept_time is null."""
    if created_at is None:
        return None
    ref = accept_time if accept_time is not None else updated_at
    if ref is None:
        return None
    return (ref - created_at).total_seconds() / 3600.0


# ---------------------------------------------------------------------------
# NLP text cleaning
# ---------------------------------------------------------------------------

# Compiled once -- avoids problematic literal mojibake strings in source code
_RE_MOJIBAKE   = re.compile(r"[\x80-\xff]+")
_RE_HASH_TAG   = re.compile(r"#\w+#")
_RE_PIPE       = re.compile(r"\|+")
_RE_TIMESTAMP1 = re.compile(r"\d{1,2}/\d{1,2}/\d{4}\s+\d{2}:\d{2}(?::\d{2})?")
_RE_TIMESTAMP2 = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?")
_RE_PURE_NUM   = re.compile(r"\b\d{5,}\b")
_RE_WHITESPACE = re.compile(r"[\n\r\t\x00-\x1f]+")
_RE_MULTI_SPC  = re.compile(r" {2,}")


def _fix_mojibake(m: re.Match) -> str:
    """Re-encode Latin-1 bytes back to UTF-8 to recover Spanish characters.

    The data was originally UTF-8 but got misread as Latin-1, turning e.g.
    'ó' (0xC3 0xB3) into 'Ã³'.  Encoding the match as Latin-1 and decoding
    as UTF-8 reverses that transformation.
    """
    seq = m.group(0)
    try:
        return seq.encode("latin-1").decode("utf-8")
    except (UnicodeDecodeError, UnicodeEncodeError):
        return seq


def clean_text(text) -> str:
    if _is_null(text):
        return ""
    t = str(text)
    t = _RE_MOJIBAKE.sub(_fix_mojibake, t)   # fix Ã³-->ó, Ã­-->í, etc.
    t = _RE_HASH_TAG.sub(" ", t)
    t = _RE_PIPE.sub(" ", t)
    t = _RE_TIMESTAMP1.sub(" ", t)
    t = _RE_TIMESTAMP2.sub(" ", t)
    t = _RE_PURE_NUM.sub(" ", t)
    t = _RE_WHITESPACE.sub(" ", t)
    t = _RE_MULTI_SPC.sub(" ", t)
    return t.lower().strip()


# ---------------------------------------------------------------------------
# Per-type field extractors
# ---------------------------------------------------------------------------

def _base_times(record: dict) -> dict:
    created_at  = parse_dt(safe_get(record, "Created At"))
    closed_at   = parse_dt(safe_get(record, "Closure Time"))
    updated_at  = parse_dt(safe_get(record, "Updated At"))
    accept_time = parse_dt(safe_get(record, "accept_time"))
    arrive_time = parse_dt(safe_get(record, "arrive_time"))
    return {
        "created_at" : created_at,
        "closed_at"  : closed_at,
        "updated_at" : updated_at,
        "accept_time": accept_time,
        "arrive_time": arrive_time,
        "mtat_hours" : compute_mtat(created_at, accept_time, updated_at),
    }


def extract_cm(record: dict) -> dict:
    title       = safe_get(record, "Title", default="")
    description = safe_get(record, "Description(create)", default="")
    row = {
        "ticket_id"       : safe_get(record, "Ticket ID"),
        "title"           : title,
        "description"     : str(description),
        "text_for_nlp"    : clean_text(f"{title} {description}"),
        "category"        : safe_get(record, "Task Category(create)"),
        "subcategory"     : safe_get(record, "Task Subcategory(create)"),
        "priority"        : safe_get(record, "Fault Level(create)"),
        "assignment_group": safe_get(record, "fm_office"),
        "ticket_type"     : "CM",
        "region"          : safe_get(record, "Region(create)", "departament", "departamento"),
        "site_id"         : anonymize_site_id(safe_get(record, "Site ID(create)", "Site ID")),
        "sla_status"      : safe_get(record, "SLA Status"),
        "fault_type"      : safe_get(record, "Fault Type"),
    }
    row.update(_base_times(record))
    return row


def extract_pm(record: dict) -> dict:
    title       = safe_get(record, "Title", default="")
    description = safe_get(record, "Description(create)", default="")
    region      = safe_get(record, "Region(create_region)", "Region(create)")
    row = {
        "ticket_id"       : safe_get(record, "Ticket ID"),
        "title"           : title,
        "description"     : str(description),
        "text_for_nlp"    : clean_text(f"{title} {description}"),
        "category"        : safe_get(record, "Task Category(create)"),
        "subcategory"     : safe_get(record, "Task Subcategory(create)"),
        "priority"        : map_site_priority(safe_get(record, "Site Priority")),
        "assignment_group": region,
        "ticket_type"     : "PM",
        "region"          : region,
        "site_id"         : anonymize_site_id(
                                safe_get(record,
                                         "Site ID(create_site_id_name)",
                                         "Site ID(create)",
                                         "Site ID")),
        "sla_status"      : safe_get(record, "SLA Status"),
        "fault_type"      : None,
    }
    row.update(_base_times(record))
    return row


def extract_plm(record: dict) -> dict:
    title       = safe_get(record, "Title", default="")
    description = safe_get(record, "PlannedMaintenance.Description(dispatch)", default="")
    region      = safe_get(record,
                           "PlannedMaintenance.Region(dispatch)",
                           "PlannedMaintenance.Region(manual schedule)")
    # The SiteID key has a leading tab in the source JSON
    site_id_raw = safe_get(record,
                           "\t PlannedMaintenance.SiteID(dispatch)",
                           "PlannedMaintenance.SiteID(dispatch)",
                           "Site ID")
    row = {
        "ticket_id"       : safe_get(record, "Ticket ID"),
        "title"           : title,
        "description"     : str(description),
        "text_for_nlp"    : clean_text(f"{title} {description}"),
        "category"        : safe_get(record, "PlannedMaintenance.TaskCategory(dispatch)"),
        "subcategory"     : safe_get(record, "PlannedMaintenance.TaskSubcategory(dispatch)"),
        "priority"        : map_site_priority(safe_get(record, "Site Priority")),
        "assignment_group": region,
        "ticket_type"     : "PLM",
        "region"          : region,
        "site_id"         : anonymize_site_id(site_id_raw),
        "sla_status"      : safe_get(record, "SLA Status"),
        "fault_type"      : None,
    }
    row.update(_base_times(record))
    return row


# ---------------------------------------------------------------------------
# Type detection
# ---------------------------------------------------------------------------

def detect_type(record: dict) -> str | None:
    tid = record.get("Ticket ID", "")
    if isinstance(tid, str):
        if tid.startswith("CM-"):
            return "CM"
        if tid.startswith("PM-"):
            return "PM"
        if tid.startswith("PLM-"):
            return "PLM"
    proj = record.get("Project", "")
    if isinstance(proj, str):
        mapping = {
            "CorrectiveMaintenance" : "CM",
            "PreventiveMaintenance" : "PM",
            "PlannedMaintenance"    : "PLM",
        }
        return mapping.get(proj)
    return None


_EXTRACTOR = {"CM": extract_cm, "PM": extract_pm, "PLM": extract_plm}


# ---------------------------------------------------------------------------
# Category consolidation
# ---------------------------------------------------------------------------

def apply_category_rules(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop artifact categories and fuse rare ones into semantic parents.

    Returns the cleaned DataFrame and a log of actions for the report.
    """
    log = []
    original_len = len(df)

    # 1. Drop test/artifact rows
    mask_drop = df["category"].isin(CATEGORY_DROP)
    n_drop = int(mask_drop.sum())
    if n_drop:
        df = df[~mask_drop].copy()
        for cat in CATEGORY_DROP:
            log.append(f"  DROPPED  '{cat}' ({n_drop} rows total for this set)")
    log.append(f"  Rows removed by DROP: {n_drop}")

    # 2. Apply direct renames from CATEGORY_MAP
    for src, tgt in CATEGORY_MAP.items():
        mask = df["category"] == src
        n = int(mask.sum())
        if n:
            df.loc[mask, "category"] = tgt
            log.append(f"  MERGED   '{src}' ({n}) --> '{tgt}'")

    # 3. Merge standalone "Abastecimiento" into the dominant "Abastecimiento * Operaciones" variant
    mask_standalone = df["category"].str.strip() == _ABAST_STANDALONE
    if mask_standalone.any():
        # Find the most frequent category that starts with "Abastecimiento" and
        # contains "Operaciones" (handles em-dash, en-dash, hyphen variants)
        operaciones_cats = df.loc[
            df["category"].str.contains("Operaciones", na=False) &
            df["category"].str.startswith("Abastecimiento"),
            "category"
        ].value_counts()
        if not operaciones_cats.empty:
            target = operaciones_cats.index[0]
            n = int(mask_standalone.sum())
            df.loc[mask_standalone, "category"] = target
            log.append(f"  MERGED   '{_ABAST_STANDALONE}' ({n}) --> '{target}'")
        else:
            log.append(f"  WARNING  '{_ABAST_STANDALONE}' found but no 'Operaciones' variant to merge into")

    log.append(f"  Rows after consolidation: {len(df)}  (removed {original_len - len(df)} total)")
    return df.reset_index(drop=True), log


def apply_priority_normalization(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Map non-standard priority values to the canonical Critical/High/Medium/Low scale."""
    log = []
    for src, tgt in PRIORITY_NORM.items():
        mask = df["priority"] == src
        n = int(mask.sum())
        if n:
            df.loc[mask, "priority"] = tgt
            log.append(f"  PRIORITY '{src}' ({n}) --> '{tgt}'")
    if not log:
        log.append("  No non-standard priority values found.")
    return df, log


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_json_safe(filepath: Path) -> list:
    """Read JSON file, replacing bare NaN (pandas artifact) with null."""
    raw = filepath.read_text(encoding="utf-8")
    raw = re.sub(r"(?<![\"'\w])NaN(?![\"'\w])", "null", raw)
    return json.loads(raw)


def load_all_data(data_dir: Path) -> pd.DataFrame:
    rows = []
    skipped = 0
    for fp in sorted(data_dir.glob("*.json")):
        print(f"  Reading {fp.name} ...", end=" ")
        data = _load_json_safe(fp)
        print(f"{len(data)} records")
        for rec in data:
            ttype = detect_type(rec)
            if ttype is None:
                skipped += 1
                continue
            rows.append(_EXTRACTOR[ttype](rec))
    if skipped:
        warnings.warn(f"{skipped} records skipped (could not detect type)")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def generate_report(df: pd.DataFrame,
                    train_df: pd.DataFrame,
                    test_df: pd.DataFrame,
                    fusion_log: list[str],
                    priority_log: list[str],
                    output_path: Path) -> None:
    sep  = "=" * 68
    dash = "-" * 68

    lines = [
        sep,
        "DATASET REPORT -- IEEE PAPER",
        f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Source    : {DATA_DIR.resolve()}",
        sep,
        "",
        "TABLE 1 -- DATASET SUMMARY",
        dash,
        f"  {'Split':<10} {'Records':>8}  {'Pct':>7}",
        dash,
        f"  {'Total':<10} {len(df):>8}  {'100.0%':>7}",
        f"  {'Train':<10} {len(train_df):>8}  {len(train_df)/len(df)*100:>6.1f}%",
        f"  {'Test':<10} {len(test_df):>8}  {len(test_df)/len(df)*100:>6.1f}%",
        dash,
        "",
        "TABLE 2 -- DISTRIBUTION BY TICKET TYPE, PRIORITY AND CATEGORY",
        "",
        "  [A] By ticket_type",
        f"  {'Type':<8} {'Count':>7}  {'Pct':>7}",
    ]
    for t, c in df["ticket_type"].value_counts().items():
        lines.append(f"  {str(t):<8} {c:>7}  {c/len(df)*100:>6.1f}%")

    lines += ["", "  [B] By priority",
              f"  {'Priority':<12} {'Count':>7}  {'Pct':>7}"]
    for p, c in df["priority"].value_counts(dropna=False).items():
        pname = str(p) if not _is_null(p) else "(null)"
        lines.append(f"  {pname:<12} {c:>7}  {c/len(df)*100:>6.1f}%")

    lines += ["", "  [C] By category (all values, after consolidation)",
              f"  {'Category':<40} {'Train':>7}  {'Test':>7}  {'Total':>7}  {'Pct':>6}"]
    train_cat = train_df["category"].value_counts()
    test_cat  = test_df["category"].value_counts()
    for cat, c in df["category"].value_counts(dropna=False).items():
        cname  = str(cat)[:39] if not _is_null(cat) else "(null)"
        n_tr   = train_cat.get(cat, 0)
        n_te   = test_cat.get(cat, 0)
        lines.append(f"  {cname:<40} {n_tr:>7}  {n_te:>7}  {c:>7}  {c/len(df)*100:>5.1f}%")

    lines += ["", "  [D] Null rates -- key fields",
              f"  {'Field':<20} {'Null %':>8}"]
    for col in ["category", "subcategory", "priority",
                "text_for_nlp", "region", "assignment_group", "fault_type"]:
        pct = df[col].isna().sum() / len(df) * 100
        lines.append(f"  {col:<20} {pct:>7.1f}%")

    lines += ["",
              "TABLE 3 -- CATEGORY CONSOLIDATION LOG",
              dash]
    lines += fusion_log

    lines += ["",
              "TABLE 4 -- PRIORITY NORMALIZATION LOG",
              dash]
    lines += priority_log

    lines += ["", sep]
    output_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    bar = "=" * 60
    print(bar)
    print("BUILD DATASET PIPELINE")
    print(bar)

    OUTPUT_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # STEP 1 -- Load
    # ------------------------------------------------------------------
    print("\n[1/6] Loading JSON files from", DATA_DIR, "...")
    df = load_all_data(DATA_DIR)
    print(f"  Total loaded : {len(df)} records")

    for ttype in ("CM", "PM", "PLM"):
        n = int((df["ticket_type"] == ttype).sum())
        tag = f"  {ttype}: {n} records"
        if n < MIN_RECORDS_WARN:
            tag += f"  *** WARNING: < {MIN_RECORDS_WARN} ***"
            warnings.warn(f"{ttype} has only {n} valid records (< {MIN_RECORDS_WARN} threshold)")
        print(tag)

    # ------------------------------------------------------------------
    # STEP 2 -- Basic filtering
    # ------------------------------------------------------------------
    print("\n[2/6] Filtering ...")
    before = len(df)
    df = df[df["text_for_nlp"].str.strip() != ""].copy()
    df = df[df["category"].notna()].copy()
    df = df.reset_index(drop=True)
    print(f"  Kept {len(df)} / {before} records (dropped {before - len(df)} with empty text or null category)")

    # ------------------------------------------------------------------
    # STEP 3 -- Category consolidation (fusions + drops)
    # ------------------------------------------------------------------
    print("\n[3/6] Applying category consolidation rules ...")
    df, fusion_log = apply_category_rules(df)
    for line in fusion_log:
        print(line)
    print(f"  Unique categories after consolidation: {df['category'].nunique()}")

    # ------------------------------------------------------------------
    # STEP 3b -- Priority normalization
    # ------------------------------------------------------------------
    print("\n  Normalizing priority values ...")
    df, priority_log = apply_priority_normalization(df)
    for line in priority_log:
        print(line)

    # ------------------------------------------------------------------
    # STEP 4 -- Save clean dataset
    # ------------------------------------------------------------------
    print("\n[4/6] Saving dataset_clean.csv ...")
    clean_path = OUTPUT_DIR / "dataset_clean.csv"
    df.to_csv(clean_path, index=False, encoding="utf-8-sig")
    print(f"  --> {clean_path}")

    # ------------------------------------------------------------------
    # STEP 5 -- Train / Test split (stratified by category)
    # ------------------------------------------------------------------
    print("\n[5/6] Train/test split (80/20 stratified by category, seed=42) ...")
    cat_counts = df["category"].value_counts()
    # Stratification needs >= 2 samples per class
    stratifiable_cats = cat_counts[cat_counts >= 2].index
    df_ok    = df[df["category"].isin(stratifiable_cats)].copy()
    df_small = df[~df["category"].isin(stratifiable_cats)].copy()

    train_df, test_df = train_test_split(
        df_ok,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=df_ok["category"],
    )

    # Single-sample categories go entirely to train to avoid data leakage
    if len(df_small) > 0:
        print(f"  {len(df_small)} records with singleton categories --> added to train only")
        train_df = pd.concat([train_df, df_small], ignore_index=True)

    print(f"  Train : {len(train_df)}   Test : {len(test_df)}")

    train_path = OUTPUT_DIR / "train.csv"
    test_path  = OUTPUT_DIR / "test.csv"
    train_df.to_csv(train_path, index=False, encoding="utf-8-sig")
    test_df.to_csv(test_path,   index=False, encoding="utf-8-sig")
    print(f"  --> {train_path}")
    print(f"  --> {test_path}")

    # ------------------------------------------------------------------
    # STEP 6 -- TF-IDF + SMOTE on train only
    # ------------------------------------------------------------------
    print("\n[6/6] TF-IDF + SMOTE on train set ...")
    tfidf = TfidfVectorizer(
        max_features=5_000,
        min_df=2,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train_tfidf = tfidf.fit_transform(train_df["text_for_nlp"])
    y_train       = train_df["category"].values

    label_counts = pd.Series(y_train).value_counts()
    min_count    = int(label_counts.min())
    k_neighbors  = min(5, min_count - 1)

    if k_neighbors < 1:
        print("  SMOTE skipped -- one or more categories have only 1 sample in train.")
        X_resampled, y_resampled = X_train_tfidf, y_train
    else:
        smote = SMOTE(random_state=RANDOM_SEED, k_neighbors=k_neighbors)
        X_resampled, y_resampled = smote.fit_resample(X_train_tfidf, y_train)
        print(f"  SMOTE k_neighbors={k_neighbors}")
        print(f"  Train samples before SMOTE : {X_train_tfidf.shape[0]}")
        print(f"  Train samples after  SMOTE : {X_resampled.shape[0]}")
        print(f"  TF-IDF features            : {len(tfidf.vocabulary_)}")
        # Per-class distribution after SMOTE
        unique, counts = np.unique(y_resampled, return_counts=True)
        print(f"  Balanced class size        : {counts.min()} - {counts.max()} samples/class")

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    report_path = OUTPUT_DIR / "dataset_report.txt"
    generate_report(df, train_df, test_df, fusion_log, priority_log, report_path)
    print(f"\n  --> {report_path}")

    print("\n" + bar)
    print("DONE")
    print(f"  Clean dataset : {len(df)} records")
    print(f"  Train / Test  : {len(train_df)} / {len(test_df)}")
    print(f"  Categories    : {df['category'].nunique()}")
    print(f"  Output dir    : {OUTPUT_DIR.resolve()}")
    print(bar)


if __name__ == "__main__":
    main()
