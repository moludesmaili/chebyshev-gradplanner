import json
from collections import defaultdict
from pyscipopt import Model, quicksum
import copy, time
import re

_CLONE_RE = re.compile(r"^(.*)_([0-9]+)$")

# -------------------- small helpers --------------------
def no_summer_idx(t: int) -> int:
    return t if t < 5 else (t - 1)

def clamp_eq(model, lhs_expr, target_val, name_prefix, eps=1e-6):
    ge = model.addCons(lhs_expr >= target_val - eps, name=f"{name_prefix}_ge")
    le = model.addCons(lhs_expr <= target_val + eps, name=f"{name_prefix}_le")
    return ge, le

def add_chebyshev_maxmin(model,
                         sim_raw, BAL_raw,
                         SIM_MIN, SIM_MAX, BAL_MIN, BAL_MAX,
                         prefix="CHEB", w_sim=1.0, w_bal=1.0, eps=1e-9):
    """
    Max–min Chebyshev (fairness) in utility space (linear).
    sim_raw, BAL_raw are MINIMIZED losses. Utilities: u = (max - f)/(max - min).
    Maximize t s.t. w_i * u_i >= t.
    """
    u_sim = model.addVar(lb=0.0, ub=1.0, name=f"{prefix}_u_sim")
    u_bal = model.addVar(lb=0.0, ub=1.0, name=f"{prefix}_u_bal")
    t     = model.addVar(lb=0.0, ub=1.0, name=f"{prefix}_t")

    d_sim = max(SIM_MAX - SIM_MIN, eps)
    d_bal = max(BAL_MAX - BAL_MIN, eps)

    link_sim = model.addCons(d_sim * u_sim + sim_raw == SIM_MAX, name=f"{prefix}_link_sim")
    link_bal = model.addCons(d_bal * u_bal + BAL_raw == BAL_MAX, name=f"{prefix}_link_bal")

    fair_sim = model.addCons(w_sim * u_sim >= t, name=f"{prefix}_fair_sim")
    fair_bal = model.addCons(w_bal * u_bal >= t, name=f"{prefix}_fair_bal")
    rho = 1e-6
    model.setObjective((t + rho*(u_sim + u_bal)), "maximize")

    return {"u_sim": u_sim, "u_bal": u_bal, "t": t,
            "cons": [link_sim, link_bal, fair_sim, fair_bal]}

# -------------------- Chebyshev-only driver --------------------
def run_chebyshev_only(taken, goal, course, bounds=None,
                       time_for_bounds=200, time_for_cheb=120,
                       aggressive=True, term_offset: int = 0):
    """
    Solve ONLY the max–min Chebyshev objective.
    If bounds is None, compute SIM1,SIM2,BAL1,BAL2 via lexicographic solves.
      bounds = {"SIM1":.., "SIM2":.., "BAL1":.., "BAL2":..}
    Returns:
      dict with (T_star, cheb_t, cheb_sim, cheb_bal, schedule_by_term, status, ranges)
    """
    EPS = 1e-9
    taken = set(taken)
    catalog = copy.deepcopy(course)
    goal    = copy.deepcopy(goal)

    # prereqs (dependents -> prereq)
    prereq = defaultdict(list)
    for u, info in catalog.items():
        for v in info.get("dependents", []):
            if v in catalog:
                prereq[v].append(u)

    # drop taken from catalog + prereq lists
    for c in list(catalog.keys()):
        if c in taken:
            catalog.pop(c, None)
            for d in prereq:
                if c in prereq[d]:
                    prereq[d].remove(c)

    # reference timeline & indices
    ref_term = {}
    timeline = []
    t_idx = 1
    for sem in goal["semesters"]:
        term_type = sem.get("term")
        courses_in_sem = sem.get("courses", [])
        for c in courses_in_sem:
            if c not in ref_term:
                ref_term[c] = t_idx
        timeline.append((t_idx, term_type, courses_in_sem, sem.get("credits", None)))
        t_idx += 1

    # >>> NEW: give clones same ref-term as their base if base is in ref_term
    for code in list(catalog.keys()):
        m = _CLONE_RE.match(code)
        if not m:
            continue
        base = m.group(1)
        if base in ref_term and code not in ref_term:
            ref_term[code] = ref_term[base]

    summer_slots = [i for (i,typ,_,_) in timeline if typ == "Summer"]
    assert len(summer_slots) <= 1, "Only one Summer allowed."

    num_terms   = len(timeline)
    courses_list = list(catalog.keys())

    model = Model("Course_Scheduling_ChebyshevOnly")
    model.hideOutput()
    # model.setParam("limits/time", 25)
    # model.setParam("limits/solutions", 100)
    # model.setParam("separating/maxroundsroot", 10)
    if aggressive:
        model.setHeuristics(2)
        model.setSeparating(2)

    # variables
    x = {}
    used = {}
    term_index_var = {}
    difficulty_load = {}

    for t in range(1, num_terms+1):
        used[t] = model.addVar(f"used_{t}", vtype="B")
        difficulty_load[t] = model.addVar(f"L_{t}", vtype="C", lb=0.0)

    for c in courses_list:
        term_index_var[c] = model.addVar(f"term_index_{c}", vtype="I", lb=1, ub=num_terms)
        for t in range(1, num_terms+1):
            term_type = "Summer" if t == 5 else ("Spring" if t % 2 == 0 else "Fall")
            if term_type in catalog[c].get("availability", ["Fall","Spring","Summer"]):
                x[c, t] = model.addVar(f"x_{c}_{t}", vtype="B")

    # constraints
    for c in courses_list:
        model.addCons(quicksum(x.get((c,t), 0) for t in range(1, num_terms+1)) == 1, name=f"assign_{c}")

    for t in range(1, num_terms+1):
        model.addCons(quicksum(x.get((c,t),0) for c in courses_list) >= used[t], name=f"used_lb_{t}")
        model.addCons(quicksum(x.get((c,t),0) for c in courses_list) <= len(courses_list) * used[t], name=f"used_ub_{t}")

    for dep, prereqs in prereq.items():
        if dep not in courses_list: 
            continue
        for pre in prereqs:
            if pre not in courses_list:
                continue
            model.addCons(term_index_var[dep] >= term_index_var[pre] + 1, name=f"pr_{pre}_before_{dep}")

    for c in courses_list:
        model.addCons(term_index_var[c] == quicksum(t * x.get((c,t), 0) for t in range(1, num_terms+1)),
                      name=f"term_index_link_{c}")

    for t in range(1, num_terms+1):
        credit_expr = quicksum(catalog[c]["credits"] * x.get((c,t),0) for c in courses_list)
        if t == 5:
            model.addCons(credit_expr == 9 * used[t], name=f"credit_summer_{t}")
        else:
            model.addCons(credit_expr <= 15 * used[t], name=f"credit_cap_{t}")
            # model.addCons(credit_expr >= 12 * used[t], name=f"credit_min_{t}")

    non_summer_terms = [t for t in range(1, num_terms+1) if t != 5]
    for prev_t, next_t in zip(non_summer_terms, non_summer_terms[1:]):
        model.addCons(used[next_t] <= used[prev_t], name=f"contiguity_{prev_t}_{next_t}")

    for t in range(1, num_terms+1):
        model.addCons(difficulty_load[t] == quicksum(catalog[c]["difficulty"] * x.get((c,t),0) for c in courses_list),
                      name=f"diff_load_{t}")

    # ---------- Stage 0: minimize underload count then severity ----------
    total_start = time.perf_counter()
    counted_terms = [t for t in range(1, num_terms+1) if t != 5]
    s_under, z_under = {}, {}
    Mshort = 12.0

    for t in counted_terms:
        s_under[t] = model.addVar(f"s_under[{t}]", vtype="C", lb=0.0)
        z_under[t] = model.addVar(f"z_under[{t}]", vtype="B")
        credit_expr = quicksum(catalog[c]["credits"] * x.get((c,t), 0) for c in courses_list)
        model.addCons(credit_expr >= 12 * used[t] - s_under[t], name=f"mincred_ge_{t}")
        model.addCons(s_under[t] <= Mshort * z_under[t], name=f"link_sz_{t}")
        model.addCons(s_under[t] <= Mshort * used[t],   name=f"link_su_{t}")

    model.setParam("limits/time", time_for_bounds)
    model.setObjective(quicksum(z_under[t] for t in counted_terms), "minimize")
    model.optimize()
    status0 = model.getStatus()
    if model.getNSols() == 0:
        return {"status": status0, "message": "No feasible solution in Stage-0 (underload count)."}

    Zmin = float(model.getObjVal())

    model.freeTransform()
    lhs = quicksum(z_under[t] for t in counted_terms)
    model.addCons(lhs >= Zmin - 1e-6, name="fix_under_ct_ge")
    model.addCons(lhs <= Zmin + 1e-6, name="fix_under_ct_le")

    eps = model.addVar("eps", vtype="C", lb=0.0)
    for t in counted_terms:
        model.addCons(s_under[t] <= eps, name=f"cap_eps_{t}")
    model.setObjective(eps, "minimize")
    model.optimize()

    eps_star = float(model.getObjVal())
    model.freeTransform()
    model.addCons(eps <= eps_star + 1e-6, name="fix_eps_star")

    # ---------- Stage 1: makespan ----------
    M_span = model.addVar("makespan", vtype="I", lb=1, ub=num_terms)
    for t in range(1, num_terms+1):
        model.addCons(M_span >= no_summer_idx(t) * used[t], name=f"mkspan_link_{t}")
    model.setObjective(M_span, "minimize")
    model.optimize()
    if model.getNSols() == 0:
        return {"status": model.getStatus(), "message": "No feasible makespan solution."}
    T_star = int(model.getObjVal())

    model.freeTransform()
    model.addCons(M_span <= T_star, name="fix_makespan_le")
    model.addCons(M_span >= T_star, name="fix_makespan_ge")

    # ---------- Build SIM raw & BAL raw ----------
    d = {}
    for c in courses_list:
        rc = ref_term.get(c, None)  # goal ref-term (1,2,3,...)
        if rc is None:
            for t in range(1, num_terms+1):
                d[(c, t)] = 0
        else:
            for t in range(1, num_terms+1):
                t_abs = term_offset + t
                d[(c, t)] = abs(t_abs - rc)

    sim_raw = quicksum(d[(c,t)] * x.get((c,t), 0) for c in courses_list for t in range(1, num_terms+1))

    W_total = sum(catalog[c]["difficulty"] for c in courses_list)
    mu_const = float(W_total) / T_star if T_star > 0 else 0.0
    U = 20

    dev_pos, dev_neg = {}, {}
    for t in counted_terms:
        dev_pos[t] = model.addVar(vtype="C", lb=0.0, name=f"dev_pos[{t}]")
        dev_neg[t] = model.addVar(vtype="C", lb=0.0, name=f"dev_neg[{t}]")
        model.addCons(dev_pos[t] - dev_neg[t] - (difficulty_load[t] - mu_const) <= U*(1 - used[t]), name=f"abslink_le_{t}")
        model.addCons(dev_pos[t] - dev_neg[t] - (difficulty_load[t] - mu_const) >= -U*(1 - used[t]), name=f"abslink_ge_{t}")
        model.addCons(dev_pos[t] <= U * used[t], name=f"devpos_le_{t}")
        model.addCons(dev_neg[t] <= U * used[t], name=f"devneg_le_{t}")

    BAL_raw = quicksum(dev_pos[t] + dev_neg[t] for t in counted_terms)

    # ---------- Bounds for SIM/BAL (lexicographic) unless provided ----------
    if bounds is None:
        model.setParam("limits/time", time_for_bounds)
        model.setObjective(BAL_raw, "minimize")
        model.optimize()
        BAL1 = float(model.getObjVal())

        model.freeTransform()
        ge_bal, le_bal = clamp_eq(model, BAL_raw, BAL1, name_prefix="fix_BAL_to_BAL1")
        model.setObjective(sim_raw, "minimize")
        model.optimize()
        SIM2 = float(model.getObjVal())

        model.freeTransform()
        model.delCons(ge_bal); model.delCons(le_bal)
        model.setObjective(sim_raw, "minimize")
        model.optimize()
        SIM1 = float(model.getObjVal())

        model.freeTransform()
        ge_sim, le_sim = clamp_eq(model, sim_raw, SIM1, name_prefix="fix_SIM_to_SIM1")
        model.setObjective(BAL_raw, "minimize")
        model.optimize()
        BAL2 = float(model.getObjVal())

        model.freeTransform()
        model.delCons(ge_sim); model.delCons(le_sim)
    else:
        SIM1, SIM2 = bounds["SIM1"], bounds["SIM2"]
        BAL1, BAL2 = bounds["BAL1"], bounds["BAL2"]

    # Normalize ranges
    SIM2_safe = max(SIM2, SIM1)
    BAL2_safe = max(BAL2, BAL1)
    SIM1_safe = min(SIM1, SIM2)
    BAL1_safe = min(BAL1, BAL2)

    # ---------- Chebyshev solve ----------
    model.setParam("limits/time", time_for_cheb)
    cheb = add_chebyshev_maxmin(model,
                                sim_raw=sim_raw, BAL_raw=BAL_raw,
                                SIM_MIN=SIM1_safe, SIM_MAX=SIM2_safe,
                                BAL_MIN=BAL1_safe, BAL_MAX=BAL2_safe,
                                prefix="CHEB", w_sim=1.0, w_bal=1.0, eps=1e-9)
    model.optimize()
    total_wall = time.perf_counter() - total_start
    status = model.getStatus()
    sol = model.getBestSol()
    if sol is None:
        return {"status": status, "message": "No feasible Chebyshev solution"}

    cheb_t   = float(model.getSolVal(sol, cheb["t"]))
    cheb_sim = float(model.getSolVal(sol, sim_raw))
    cheb_bal = float(model.getSolVal(sol, BAL_raw))

    # assemble schedule by term
    schedule = {t: [] for t in range(1, num_terms+1)}
    for (c,t), var in x.items():
        if model.getSolVal(sol, var) > 0.5:
            schedule[t].append(c)

    diff_by_term = {t: float(model.getSolVal(sol, difficulty_load[t])) for t in range(1, num_terms+1)}
        # (optional) pretty summary print
    print("[Chebyshev-only] Difficulty loads by term:")
    for t in range(1, num_terms+1):
        if schedule[t]:  # show only used terms
            print(f"  Term {t}: {diff_by_term[t]:.2f}")
    print(schedule)


    # print("[Chebyshev-only] t      :", f"{res['cheb_t']:.4f}")
    print("[Chebyshev-only] SIM    :", f"{cheb_sim:.4f}")
    print("[Chebyshev-only] BAL    :", f"{cheb_bal:.4f}")

    return {
        "status": status,
        "T_star": T_star,
        "cheb_t": cheb_t,
        "cheb_sim": cheb_sim,
        "cheb_bal": cheb_bal,
        "schedule_by_term": schedule,
        "difficulty_by_term": diff_by_term,
        "ranges": {"SIM1": SIM1_safe, "SIM2": SIM2_safe, "BAL1": BAL1_safe, "BAL2": BAL2_safe}
    }
