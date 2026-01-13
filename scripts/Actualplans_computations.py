# compute_penalties_from_actuals.py
import pandas as pd
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

# ------------------------ CONFIG ------------------------
# Adjust these paths or pass via CLI if you prefer
COURSE_JSON = Path("course_dep_1_actual.json")  # has course difficulties, etc.
GOAL_JSON   = Path("goal_1_actual.json")        # has "semesters": [{"term": "...", "courses": [...]}, ...]

# Input CSVs (wide format with one row per student; multiple "Term ..." columns)
INPUTS = [
    ("on_track_students.csv",
     "on_track_per_term_metrics.csv",
     "on_track_student_summary.csv"),

    ("delayed_students.csv",
     "delayed_per_term_metrics.csv",
     "delayed_student_summary.csv"),
]

# If your Student ID column is named differently, change here:
STUDENT_ID_COL = "studentid"

# -------------------------------------------------------

TERM_COL_PATTERN = re.compile(r'(?i)^term[_\s]*([0-9]+(?:\.[0-9]+)?)$')  # matches "Term 1", "term_2.5", etc.


def load_catalog_and_goal(course_path: Path, goal_path: Path):
    with open(course_path, "r") as f:
        catalog = json.load(f)
    with open(goal_path, "r") as f:
        goal = json.load(f)

    # Reference term index for similarity (1-based order of appearance in goal)
    ref_term: Dict[str, int] = {}
    goal_courses: List[str] = []
    t_idx = 1
    for sem in goal.get("semesters", []):
        for c in sem.get("courses", []):
            goal_courses.append(c)
            # first mention defines ref term
            ref_term[c] = ref_term.get(c, t_idx)
        t_idx += 1

    return catalog, goal, ref_term, set(goal_courses)


def is_summer_term(ord_idx: float, tol: float = 1e-6) -> bool:
    """
    Treat any non-integer TermIndex >= 1 (e.g., 2.5, 4.5) as a Summer term.
    Integer indices (1, 2, 3, 4, 5, ...) are regular Fall/Spring terms.
    Terms with ord_idx < 1 are pre-terms and handled separately.
    """
    if ord_idx < 1.0:
        return False
    frac = ord_idx - int(ord_idx)
    return abs(frac) > tol  # non-zero fractional part -> Summer


def detect_term_columns(df: pd.DataFrame) -> List[Tuple[str, float]]:
    """
    Return a list of (column_name, numeric_order) sorted by numeric_order.
    Accepts Term 0, Term 1, Term 2.5, etc.
    """
    cols = []
    for c in df.columns:
        m = TERM_COL_PATTERN.match(str(c).strip())
        if m:
            cols.append((c, float(m.group(1))))
    cols.sort(key=lambda x: x[1])
    return cols


def parse_courses(cell: object) -> List[Tuple[str, str]]:
    """
    Robustly parse a term cell into [(course_code, grade), ...].
    Accepts forms like:
      "{MAC2311(P), General_1(F)}"
      "MAC2311; ENC1101(P) , COP2510"
      "CSElective_2, General_3"
      "{COP3514}"
    Grade is optional; returned as "" if absent. Course codes are stripped of spaces/braces.
    """
    if pd.isna(cell):
        return []

    text = str(cell)
    # remove surrounding braces if present
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        text = text[1:-1]

    # split by comma or semicolon
    raw_parts = re.split(r"[;,]", text)
    items: List[Tuple[str, str]] = []
    for raw in raw_parts:
        s = raw.strip()
        if not s:
            continue
        # detect trailing "(X)" as grade
        m = re.match(r"^(.+?)\s*\(([^)]+)\)\s*$", s)
        if m:
            code = m.group(1).strip()
            grade = m.group(2).strip()
        else:
            code = s
            grade = ""
        # strip any leftover braces or spaces in code
        code = code.replace("{", "").replace("}", "").strip()
        if code:
            items.append((code, grade))
    return items


def course_difficulty(catalog: Dict, code: str, default: float = 1.0) -> float:
    info = catalog.get(code, {})
    # fallbacks: some catalogs might store difficulty under different keys; adjust if needed
    return float(info.get("difficulty", default))


def compute_penalties_for_row(row: pd.Series,
                              ord_terms: List[Tuple[str, float]],
                              ref_term: Dict[str, int],
                              goal_set: set,
                              catalog: Dict,
                              student_id_col: str) -> Tuple[pd.DataFrame, Dict]:
    """
    Returns:
      per_term_df (columns: StudentID, TermLabel, TermIndex, L_t, SIMPenalty_t, BALDev_t)
      summary_dict (keys: StudentID, T_used, SIMPenalty_total, BALPenalty_total, GradTermIndex)

    Conventions:
      - Every course occurrence (including retakes) is counted for SIM and difficulty.
      - L_t = sum of difficulty of all (course attempts) in term t.
      - SIMPenalty_t = sum over attempts in t of |ord_idx - ref_term(course)| if course in goal_set,
        zeroed out for pre-terms (ord_idx < 1).
      - SIMPenalty_total = sum over USED terms with TermIndex >= 1 (including Summer).
      - BALPenalty_total = sum over used NON-SUMMER terms of |L_t - mu|,
        where mu = (sum_t L_t over used NON-SUMMER terms) / (# used NON-SUMMER terms).
      - T_used = number of used NON-SUMMER terms (same set used for BAL).
      - GradTermIndex = last used NON-SUMMER term index (Summer does not extend grad index).
    """
    sid = row.get(student_id_col)
    if pd.isna(sid):
        sid = None

    # 1) Collect all attempts per term (we keep ALL occurrences)
    per_term_attempts: Dict[str, List[Tuple[str, str, float]]] = {c: [] for c, _ in ord_terms}
    for col, ord_idx in ord_terms:
        for code, grade in parse_courses(row.get(col, "")):
            per_term_attempts[col].append((code, grade, ord_idx))

    # 2) Compute per-term difficulty loads and per-term SIM penalties
    per_term_L: Dict[str, float] = {}
    per_term_SIM: Dict[str, float] = {}
    used_flags: Dict[str, int] = {}  # 1 if term has any listed attempt, else 0

    for col, ord_idx in ord_terms:
        attempts = per_term_attempts[col]
        used_flags[col] = 1 if len(attempts) > 0 else 0

        L_t = 0.0
        SIM_t = 0.0
        for code, grade, idx in attempts:
            # difficulty contributes for EVERY attempt
            L_t += course_difficulty(catalog, code, default=1.0)

            # similarity distance for EVERY attempt if the course is in goal set
            if code in goal_set:
                rt = ref_term.get(code, idx)  # fallback to its own index if not in goal mapping
                SIM_t += abs(idx - rt)

        # If this is a pre-term (TermIndex < 1), zero-out its SIM contribution
        if ord_idx < 1.0:
            SIM_t = 0.0

        per_term_L[col] = L_t
        per_term_SIM[col] = SIM_t

    # 3) BAL: compute mu = average load over USED NON-SUMMER terms
    # Only terms with TermIndex >= 1 and NOT summer count toward μ and BAL
    eligible_cols = [
        col
        for col, ord_idx in ord_terms
        if ord_idx >= 1.0 and not is_summer_term(ord_idx)
    ]
    used_eligible = [col for col in eligible_cols if used_flags[col] == 1]

    T_used = len(used_eligible)
    total_load = sum(per_term_L[c] for c in used_eligible)
    mu = (total_load / T_used) if T_used > 0 else 0.0
    # print(used_eligible)

    per_term_BALdev: Dict[str, float] = {}
    for col, ord_idx in ord_terms:
        # No BAL contribution from:
        #  - pre-terms (ord_idx < 1.0)
        #  - unused terms
        #  - Summer terms (detected by fractional index)
        if (
            ord_idx < 1.0
            or used_flags[col] == 0
            or is_summer_term(ord_idx)
        ):
            per_term_BALdev[col] = 0.0
        else:
            per_term_BALdev[col] = abs(per_term_L[col] - mu)

    # 4) Totals and graduation term index

    # SIM total: over ALL used terms with TermIndex >= 1 (including Summer)
    sim_used_cols = [
        col
        for col, ord_idx in ord_terms
        if ord_idx >= 1.0 and used_flags[col] == 1
    ]
    SIM_total = sum(per_term_SIM[c] for c in sim_used_cols)

    # BAL total: over NON-SUMMER used terms (same as used_eligible)
    BAL_total = sum(per_term_BALdev[c] for c in used_eligible)

    # GradTermIndex: last used NON-SUMMER term (Summer does NOT extend it)
    grad_term_idx = 0.0
    for col, ord_idx in ord_terms:
        if (
            ord_idx >= 1.0
            and used_flags[col] == 1
            and not is_summer_term(ord_idx)
        ):
            grad_term_idx = max(grad_term_idx, ord_idx)

    # 5) Build per-term dataframe rows
    rows = []
    for col, ord_idx in ord_terms:
        rows.append({
            student_id_col: sid,
            "TermLabel": col,
            "TermIndex": ord_idx,
            "L_t": per_term_L[col],
            "SIMPenalty_t": per_term_SIM[col],
            "BALDev_t": per_term_BALdev[col],
            "Used": used_flags[col],
            "mu": mu,
        })
    per_term_df = pd.DataFrame(rows)

    summary = {
        student_id_col: sid,
        "T_used": T_used,                 # number of used NON-SUMMER terms
        "SIMPenalty_total": SIM_total,    # SIM over all used terms (>=1), including Summer
        "BALPenalty_total": BAL_total,    # BAL over non-summer only
        "GradTermIndex": grad_term_idx,   # last used NON-SUMMER term index
    }
    return per_term_df, summary


def process_file(in_csv: Path, out_per_term_csv: Path, out_summary_csv: Path,
                 catalog: Dict, ref_term: Dict[str, int], goal_set: set,
                 student_id_col: str = STUDENT_ID_COL):
    df = pd.read_csv(in_csv)
    ord_terms = detect_term_columns(df)
    if not ord_terms:
        raise ValueError(f"No 'Term ...' columns detected in {in_csv}.")

    all_per_term = []
    all_summary = []

    for _, row in df.iterrows():
        per_term_df, summary = compute_penalties_for_row(
            row, ord_terms, ref_term, goal_set, catalog, student_id_col
        )
        all_per_term.append(per_term_df)
        all_summary.append(summary)

    pd.concat(all_per_term, ignore_index=True).to_csv(out_per_term_csv, index=False)
    pd.DataFrame(all_summary).to_csv(out_summary_csv, index=False)
    print(f"✅ Wrote per-term metrics: {out_per_term_csv}")
    print(f"✅ Wrote student summary:  {out_summary_csv}")


def main():
    catalog, goal, ref_term, goal_set = load_catalog_and_goal(COURSE_JSON, GOAL_JSON)
    for in_name, out_term, out_sum in INPUTS:
        process_file(
            in_csv=Path(in_name),
            out_per_term_csv=Path(out_term),
            out_summary_csv=Path(out_sum),
            catalog=catalog,
            ref_term=ref_term,
            goal_set=goal_set,
            student_id_col=STUDENT_ID_COL,
        )


if __name__ == "__main__":
    main()
