import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple, Iterable, Set
import pandas as pd

import chebyshev  # must provide run_chebyshev_only(taken, goal, course, ...)

# ------------------------ INPUT PATHS ------------------------
COURSE_JSON = Path("course_dep_1_actual.json")
GOAL_JSON   = Path("goal_1_actual.json")

# Delayed cohort
# TAKEN_DELAYED_CSV  = Path("taken_courses_delayed_students.csv")
# FAILED_DELAYED_CSV = Path("failed_courses_delayed_students.csv")

# On-track cohort (optional; if present, we'll process)
TAKEN_ONTRACK_CSV  = Path("taken_courses_on_track_students.csv")
FAILED_ONTRACK_CSV = Path("failed_courses_on_track_students.csv")

# ------------------------ OUTPUT PATHS ------------------------
# OUT_DELAYED_PERTERM = Path("cheb_per_term_metrics_delayed.csv")
# OUT_DELAYED_SUMMARY = Path("cheb_student_summary_delayed.csv")
OUT_ONTRACK_PERTERM = Path("cheb_per_term_metrics_on_track.csv")
OUT_ONTRACK_SUMMARY = Path("cheb_student_summary_on_track.csv")

STUDENT_ID_COL = "studentid"

# Chebyshev params
TIME_FOR_BOUNDS = 200
TIME_FOR_CHEB   = 120
AGGRESSIVE      = True

# ------------------------ Load base catalog & goal ------------------------
def load_catalog_and_goal(course_path: Path, goal_path: Path):
    with open(course_path, "r") as f:
        base_catalog = json.load(f)
    with open(goal_path, "r") as f:
        goal = json.load(f)

    # Reference term index (1-based) for similarity
    ref_term: Dict[str, int] = {}
    goal_courses: List[str] = []
    t_idx = 1
    for sem in goal.get("semesters", []):
        for c in sem.get("courses", []):
            goal_courses.append(c)
            if c not in ref_term:
                ref_term[c] = t_idx
        t_idx += 1
    return base_catalog, goal, ref_term, set(goal_courses)

# ------------------------ CSV readers (robust to formats) ------------------------
def _maybe_list_cell_to_list(x: object) -> List[str]:
    if pd.isna(x):
        return []
    s = str(x).strip()
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    parts = re.split(r"[;,]", s)
    return [p.strip() for p in parts if p.strip()]

def read_taken_csv(path: Path, student_id_col: str = STUDENT_ID_COL) -> Dict[str, Set[str]]:
    """
    Accepts:
      (a) Long: [StudentID, Course]
      (b) List-in-cell: [StudentID, Taken] (or Courses/Course_List)
      (c) Wide-list: any non-ID columns contain lists -> unioned
    Returns: StudentID -> set(courses)
    """
    df = pd.read_csv(path)
    taken_map: Dict[str, Set[str]] = {}
    cols = {c.lower(): c for c in df.columns}

    if "course" in cols:  # long
        for sid, g in df.groupby(student_id_col):
            taken_map[str(sid)] = set(g[cols["course"]].dropna().astype(str).str.strip().tolist())
        return taken_map

    list_col = None
    for cand in ["taken", "courses", "course_list"]:
        if cand in cols:
            list_col = cols[cand]
            break

    if list_col:
        for _, row in df.iterrows():
            sid = str(row[student_id_col])
            bag = set(_maybe_list_cell_to_list(row[list_col]))
            taken_map[sid] = {x for x in bag if x}
    else:
        # fallback: union across all non-ID columns as lists
        for _, row in df.iterrows():
            sid = str(row[student_id_col])
            bag: Set[str] = set()
            for c in df.columns:
                if c == student_id_col:
                    continue
                bag.update(_maybe_list_cell_to_list(row[c]))
            taken_map[sid] = {x for x in bag if x}

    return taken_map

# def read_fail_csv(path: Path, student_id_col: str = STUDENT_ID_COL) -> Dict[str, Dict[str, int]]:
#     """
#     Accepts any of:
#       (b) [StudentID, Course, Result] where Result == 'F' rows are failures (count occurrences)
#       (others commented out for your dataset)
#     Returns: StudentID -> { course: total_fail_count }
#     """
#     df = pd.read_csv(path)
#     fail_map: Dict[str, Dict[str, int]] = {}
#     cols = {c.lower(): c for c in df.columns}

#     # (b) with Result column
#     if "course" in cols and "result" in cols:
#         dfF = df[df[cols["result"]].astype(str).upper().str.strip() == "F"]
#         for sid, g in dfF.groupby(student_id_col):
#             cnts: Dict[str, int] = {}
#             for c in g[cols["course"]].dropna().astype(str).str.strip().tolist():
#                 if c:
#                     cnts[c] = cnts.get(c, 0) + 1
#             fail_map[str(sid)] = cnts
#         return fail_map

#     # default: no failures
#     for sid in df[student_id_col].astype(str).tolist():
#         fail_map[str(sid)] = {}
#     return fail_map
def read_fail_csv(path: Path, student_id_col: str = STUDENT_ID_COL) -> Dict[str, Dict[str, int]]:
    """
    Returns: { student_id: {course_code: fail_count, ...}, ... }
    Supports these shapes:
      1) Long with grade/result: [studentid, course, result]  (counts rows where result indicates failure)
      2) Long without grade:     [studentid, course]          (each row counts as one failure)
      3) List-in-cell:           [studentid, failed]          (comma/semicolon/braces list; each entry = one failure)

    'Result' detection is case/whitespace tolerant; treats values starting with 'F' as fail (e.g., 'F', 'f', 'Fail', 'FAILED').
    """
    df = pd.read_csv(path)
    if df.empty:
        return {}

    # normalize lookup
    cols = {c.lower(): c for c in df.columns}
    sidcol = cols.get(student_id_col.lower(), student_id_col)

    fail_map: Dict[str, Dict[str, int]] = {}

    def add_fail(sid: str, course: str):
        if not course:
            return
        sid = str(sid)
        course = str(course).strip()
        if not course:
            return
        fail_map.setdefault(sid, {})
        fail_map[sid][course] = fail_map[sid].get(course, 0) + 1

    # (1) Long with grade/result column
    grade_col = cols.get("result") or cols.get("grade") or cols.get("outcome")
    course_col = cols.get("course")

    if course_col is not None and grade_col is not None:
        # ✅ FIX: use .str.upper() (not .upper())
        ser = df[grade_col].astype(str).str.upper().str.strip()
        # treat anything that starts with 'F' as failure (F, FAIL, FAILED, etc.)
        dfF = df[ser.str.startswith("F", na=False)]
        for _, row in dfF.iterrows():
            add_fail(row[sidcol], row[course_col])
        return fail_map

    # (2) Long without grade: every row is a failure instance
    if course_col is not None:
        for _, row in df.iterrows():
            add_fail(row[sidcol], row[course_col])
        return fail_map

    # (3) List-in-cell shape (e.g., a column named 'failed' with "{MAC2311; ENC1102}" etc.)
    list_col = None
    for cand in ["failed", "failures", "courses"]:
        if cand in cols:
            list_col = cols[cand]
            break

    if list_col is not None:
        for _, row in df.iterrows():
            sid = row[sidcol]
            cell = row[list_col]
            if pd.isna(cell):
                continue
            s = str(cell).strip()
            if s.startswith("{") and s.endswith("}"):
                s = s[1:-1]
            for token in re.split(r"[;,]", s):
                add_fail(sid, token.strip())
        return fail_map

    # Default: nothing recognized → no failures
    for sid in df[sidcol].astype(str).tolist():
        fail_map.setdefault(sid, {})
    return fail_map

# ------------------------ Clone catalog with repeat courses ------------------------
_CLONE_RE = re.compile(r"^(.*)_([0-9]+)$")

def add_repeat_courses_to_catalog(base_catalog: Dict, fail_counts: Dict[str, int]) -> Dict:
    """
    For each failed course C with count k:
      1) Create clones C_2..C_{k+1} with identical attributes
      2) Give every clone the *same prerequisites* as C
         (i.e., for every prereq P where C ∈ catalog[P]['dependents'], add each clone to P['dependents'])
      3) Chain attempts: C -> C_2 -> C_3 -> ... (enforce A before its retakes)
      4) Redirect downstream dependents of C to the *last* clone only (to mean “pass the final attempt”)
    """
    catalog = deepcopy(base_catalog)

    def dependents_of(node: str) -> List[str]:
        return list(catalog.get(node, {}).get("dependents", []))

    def prereq_sources_of(target: str) -> List[str]:
        """All nodes P such that target ∈ catalog[P]['dependents']"""
        out = []
        for p, info in catalog.items():
            if target in info.get("dependents", []):
                out.append(p)
        return out

    for c, k in fail_counts.items():
        if c not in catalog or k <= 0:
            continue

        base_info = catalog[c]
        base_downstream = dependents_of(c)            # courses that require C
        base_prereq_sources = prereq_sources_of(c)    # prereqs P where P -> C

        # Create clones C_2..C_{k+1}
        clones: List[str] = []
        for idx in range(2, k + 2):
            new_code = f"{c}_{idx}"
            if new_code in catalog:
                clones.append(new_code)
                continue
            new_info = {k2: deepcopy(v2) for k2, v2 in base_info.items()}
            # We'll set dependents shortly (don’t carry old ones yet)
            new_info["dependents"] = []
            catalog[new_code] = new_info
            clones.append(new_code)

        # (2) Give each clone the same prerequisites as C:
        #     For every prereq P: add clone to P['dependents'] (so P -> C_i)
        for p in base_prereq_sources:
            dep_list = set(catalog[p].get("dependents", []))
            for ci in clones:
                if ci not in dep_list:
                    dep_list.add(ci)
            catalog[p]["dependents"] = list(dep_list)

        # (3) Chain attempts: C -> C_2 -> C_3 -> ...
        prev = c
        for nxt in clones:
            deps = set(catalog[prev].get("dependents", []))
            if nxt not in deps:
                deps.add(nxt)
                catalog[prev]["dependents"] = list(deps)
            prev = nxt
        last = clones[-1] if clones else c

        # (4) Redirect downstream dependents to depend *only* on LAST clone
        #     Remove (base_downstream) from dependents of C and all clones
        for node in [c] + clones:
            deps = set(catalog[node].get("dependents", []))
            deps.difference_update(base_downstream)
            catalog[node]["dependents"] = list(deps)

        #     Add them to dependents of last
        deps_last = set(catalog[last].get("dependents", []))
        deps_last.update(base_downstream)
        catalog[last]["dependents"] = list(deps_last)

    return catalog

def extend_ref_term_and_goalset_for_clones(ref_term: Dict[str, int], goal_set: Set[str], catalog: Dict) -> Tuple[Dict[str, int], Set[str]]:
    """
    For any node like A_2, A_3, ... set ref_term[A_i] = ref_term[A] when A exists.
    Also include clones in goal_set so their attempts contribute to SIM penalties.
    """
    rt = dict(ref_term)
    gs = set(goal_set)
    for code in catalog.keys():
        m = _CLONE_RE.match(code)
        if not m:
            continue
        base = m.group(1)
        if base in rt:
            rt[code] = rt[base]
            gs.add(code)
    return rt, gs

# ------------------------ Metrics from Chebyshev plan ------------------------
def compute_metrics_from_cheb_schedule(
    sid: str,
    schedule_by_term: Dict[int, List[str]],
    difficulty_by_term: Dict[int, float],
    ref_term: Dict[str, int],
    goal_set: Set[str]
) -> Tuple[pd.DataFrame, Dict]:
    """
    Build per-term rows and totals using the local term indices returned by chebyshev.
    """
    used_terms = sorted([t for t, cs in schedule_by_term.items() if cs])
    T_used = len(used_terms)
    total_load = sum(difficulty_by_term.get(t, 0.0) for t in used_terms)
    mu = (total_load / T_used) if T_used > 0 else 0.0

    per_term_rows = []
    SIM_total = 0.0
    BAL_total = 0.0

    for t in sorted(schedule_by_term.keys()):
        courses = schedule_by_term[t]
        L_t = difficulty_by_term.get(t, 0.0)
        SIM_t = 0.0
        for c in courses:
            if c in goal_set:
                rt = ref_term.get(c, t)
                SIM_t += abs(t - rt)
        BAL_dev_t = abs(L_t - mu) if courses else 0.0

        if courses:
            SIM_total += SIM_t
            BAL_total += BAL_dev_t

        per_term_rows.append({
            STUDENT_ID_COL: sid,
            "TermLabel": f"Term {t}",
            "TermIndex": float(t),
            "L_t": L_t,
            "SIMPenalty_t": SIM_t,
            "BALDev_t": BAL_dev_t,
            "Used": 1 if courses else 0,
            "mu": mu
        })

    grad_term_idx = float(max(used_terms)) if used_terms else 0.0
    per_term_df = pd.DataFrame(per_term_rows)
    summary = {
        STUDENT_ID_COL: sid,
        "T_used": T_used,
        "SIMPenalty_total": SIM_total,
        "BALPenalty_total": BAL_total,
        "GradTermIndex": grad_term_idx
    }
    return per_term_df, summary

# ------------------------ Run a cohort ------------------------
def run_cohort(
    name: str,
    taken_csv: Path,
    failed_csv: Path,
    out_perterm_csv: Path,
    out_summary_csv: Path,
    base_catalog: Dict,
    goal: Dict,
    ref_term: Dict[str, int],
    goal_set: Set[str],
):
    taken_map  = read_taken_csv(taken_csv, student_id_col=STUDENT_ID_COL)
    failed_map = read_fail_csv(failed_csv, student_id_col=STUDENT_ID_COL)

    all_per_term = []
    all_summary  = []

    sids = sorted(set(taken_map.keys()) | set(failed_map.keys()))
    for sid in sids:
        print(sid)
        taken_set   = set(taken_map.get(sid, set()))
        fail_counts = dict(failed_map.get(sid, {}))

        # Build per-student catalog with repeat courses (with prereqs + chain + redirect)
        catalog_for_student = add_repeat_courses_to_catalog(base_catalog, fail_counts)

        # Extend ref_term / goal_set so clones are seen with the same ref-term as base
        ref_term_ext, goal_set_ext = extend_ref_term_and_goalset_for_clones(ref_term, goal_set, catalog_for_student)

        # Run Chebyshev ONCE
        res = chebyshev.run_chebyshev_only(
            taken=taken_set,
            goal=goal,
            course=catalog_for_student,
            bounds=None,
            time_for_bounds=TIME_FOR_BOUNDS,
            time_for_cheb=TIME_FOR_CHEB,
            aggressive=AGGRESSIVE,
        )

        schedule_by_term = res.get("schedule_by_term", {})
        difficulty_by_term = res.get("difficulty_by_term", {})

        per_term_df, summary = compute_metrics_from_cheb_schedule(
            sid=sid,
            schedule_by_term=schedule_by_term,
            difficulty_by_term=difficulty_by_term,
            ref_term=ref_term_ext,
            goal_set=goal_set_ext
        )

        all_per_term.append(per_term_df)
        all_summary.append(summary)

    per_term_out = pd.concat(all_per_term, ignore_index=True) if all_per_term else pd.DataFrame()
    summary_out  = pd.DataFrame(all_summary)

    per_term_out.to_csv(out_perterm_csv, index=False)
    summary_out.to_csv(out_summary_csv, index=False)
    print(f"✅ [{name}] per-term → {out_perterm_csv}")
    print(f"✅ [{name}] summary  → {out_summary_csv}")

# ------------------------ main ------------------------
def main():
    base_catalog, goal, ref_term, goal_set = load_catalog_and_goal(COURSE_JSON, GOAL_JSON)

    # Delayed cohort
    # run_cohort(
    #     name="delayed",
    #     taken_csv=TAKEN_DELAYED_CSV,
    #     failed_csv=FAILED_DELAYED_CSV,
    #     out_perterm_csv=OUT_DELAYED_PERTERM,
    #     out_summary_csv=OUT_DELAYED_SUMMARY,
    #     base_catalog=base_catalog,
    #     goal=goal,
    #     ref_term=ref_term,
    #     goal_set=goal_set,
    # )

    # On-track cohort (only if both files exist)
    if TAKEN_ONTRACK_CSV.exists() and FAILED_ONTRACK_CSV.exists():
        run_cohort(
            name="on_track",
            taken_csv=TAKEN_ONTRACK_CSV,
            failed_csv=FAILED_ONTRACK_CSV,
            out_perterm_csv=OUT_ONTRACK_PERTERM,
            out_summary_csv=OUT_ONTRACK_SUMMARY,
            base_catalog=base_catalog,
            goal=goal,
            ref_term=ref_term,
            goal_set=goal_set,
        )

if __name__ == "__main__":
    main()
