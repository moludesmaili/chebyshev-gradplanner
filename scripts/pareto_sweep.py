import json
from collections import defaultdict
from pyscipopt import Model, quicksum
from eval_utils import evaluate_and_report
import copy

def collect_plan_from_sol(model, sol, x, num_terms, course):
    assignments = {t: [] for t in range(1, num_terms+1)}
    for (c, t), var in x.items():
        if model.getSolVal(sol, var) > 0.5:
            assignments[t].append(c)
    total_credits = sum(catalog[c]["credits"]
                        for (c, t), var in x.items()
                        if model.getSolVal(sol, var) > 0.5)
    return {t: sorted(cs) for t, cs in assignments.items() if cs}, total_credits

def pareto_sweep_SIM_first(model, sim_raw, BAL_raw, x, num_terms, course,
                                delta_bal, max_pts, verbose=True):
    """
    SIM-first ε-constraint sweep with lexicographic tie-break:
      1) minimize SIM -> s*
      2) fix SIM == s* ; minimize BAL -> b*
      3) record (s*, b*), add BAL <= b* - delta_bal, repeat
    Returns: (points, added_cap_constraints)
    """
    pts = []
    caps = []

    while True:
        # inside the SIM-first loop
        model.setObjective(sim_raw, "minimize")
        model.optimize()
        if model.getNSols() == 0:
            break
        s = float(model.getSolVal(model.getBestSol(), sim_raw))

        # tie-break: minimize BAL at fixed SIM = s
        model.freeTransform()
        ge_sim, le_sim = clamp_eq(model, sim_raw, s, name_prefix="fixSIM")
        model.setObjective(BAL_raw, "minimize")
        model.optimize()
        if model.getNSols() == 0:
            model.delCons(ge_sim); model.delCons(le_sim)
            break
        sol2 = model.getBestSol()
        b = float(model.getSolVal(sol2, BAL_raw))

        # record ONLY this (s, b)
        # (include plan + credits so you can inspect/plot later)
        assignments_by_term = {t: [] for t in range(1, num_terms + 1)}
        for (c, t), var in x.items():
            if model.getSolVal(sol2, var) > 0.5:
                assignments_by_term[t].append(c)
        assignments_by_term = {t: sorted(cs) for t, cs in assignments_by_term.items() if cs}

        total_credits = sum(
            course[c]["credits"]
            for (c, t), var in x.items()
            if model.getSolVal(sol2, var) > 0.5
        )

        pts.append({
            "SIM": s,
            "BAL": b,
            # "assignments_by_term": assignments_by_term,
            # "total_credits": total_credits,
            # "dir": "SIM→BAL",
        })
        if verbose:
            print(f"[Pareto SIM-first] [{len(pts):02d}] SIM={s:.6f}  BAL={b:.6f}")

        # prep next iteration
        model.freeTransform()
        model.delCons(ge_sim); model.delCons(le_sim)
        cap = model.addCons(BAL_raw <= b - delta_bal, name=f"pareto_BALcap_{len(pts)}")
        caps.append(cap)


        if len(pts) >= max_pts:
            break

    return pts, caps

def pareto_sweep_BAL_first(model, sim_raw, BAL_raw, x, num_terms, course,
                                delta_sim, max_pts, verbose=True):
    """
    SIM-first ε-constraint sweep with lexicographic tie-break:
      1) minimize SIM -> s*
      2) fix SIM == s* ; minimize BAL -> b*
      3) record (s*, b*), add BAL <= b* - delta_bal, repeat
    Returns: (points, added_cap_constraints)
    """
    pts = []
    caps = []

    while True:
        # inside the SIM-first loop
        model.setObjective(BAL_raw, "minimize")
        model.optimize()
        if model.getNSols() == 0:
            break
        b = float(model.getSolVal(model.getBestSol(), BAL_raw))

        # tie-break: minimize SIM at fixed BAL = b
        model.freeTransform()
        ge_bal, le_bal = clamp_eq(model, BAL_raw, b, name_prefix="fixBAL")
        model.setObjective(sim_raw, "minimize")
        model.optimize()
        if model.getNSols() == 0:
            model.delCons(ge_bal); model.delCons(le_bal)
            break
        sol2 = model.getBestSol()
        s = float(model.getSolVal(sol2, sim_raw))

        # record ONLY this (s, b)
        # (include plan + credits so you can inspect/plot later)
        # Collect the plan (assignments and credits) from sol2
        assignments_by_term = {t: [] for t in range(1, num_terms + 1)}
        for (c, t), var in x.items():
            if model.getSolVal(sol2, var) > 0.5:
                assignments_by_term[t].append(c)
        assignments_by_term = {t: sorted(cs) for t, cs in assignments_by_term.items() if cs}

        total_credits = sum(
            course[c]["credits"]
            for (c, t), var in x.items()
            if model.getSolVal(sol2, var) > 0.5
        )

        pts.append({
            "SIM": s,
            "BAL": b,
            "assignments_by_term": assignments_by_term,
            "total_credits": total_credits,
            "dir": "BAL→SIM",
        })
        if verbose:
            print(f"[Pareto BAL-first] [{len(pts):02d}] SIM={s:.6f}  BAL={b:.6f}")

        # Step 3: prepare next iteration — remove BAL clamp; add strict SIM cap
        model.freeTransform()
        model.delCons(ge_bal); model.delCons(le_bal)
        cap = model.addCons(sim_raw <= s - delta_sim, name=f"{verbose}_{len(pts)}")
        caps.append(cap)
        

        if len(pts) >= max_pts:
            if verbose:
                print(f"[Pareto BAL-first] Reached max_pts={max_pts}.")
            break

    return pts, caps



# def nondominated(points, eps=1e-9):
#     """
#     Keep only nondominated points (minimize both SIM and BAL).
#     A dominates B if SIM_A <= SIM_B+eps and BAL_A <= BAL_B+eps and at least one strict by >eps.
#     Also removes near-duplicates (within eps in both coords).
#     """
#     # dedupe by rounded tuples to shrink work
#     uniq = {}
#     for p in points:
#         key = (round(p["SIM"], 9), round(p["BAL"], 9))
#         if key not in uniq or p["BAL"] + p["SIM"] < uniq[key]["BAL"] + uniq[key]["SIM"]:
#             uniq[key] = p
#     pts = list(uniq.values())
#     pts.sort(key=lambda z: (z["SIM"], z["BAL"]))  # ascending both

#     out = []
#     for p in pts:
#         dominated = False
#         for q in out:
#             if (q["SIM"] <= p["SIM"] + eps and q["BAL"] <= p["BAL"] + eps and
#                (q["SIM"] < p["SIM"] - eps or q["BAL"] < p["BAL"] - eps)):
#                 dominated = True
#                 break
#         if not dominated:
#             out.append(p)
#     return out

# import json
# from collections import defaultdict
# from pyscipopt import Model, quicksum
# from eval_utils import evaluate_and_report
# import copy


# THE CODE FOR OPTION 1 FORMULA
# -------------------- Helpers --------------------
def val(v):
    try:
        return float(model.getSolVal(sol, v))
    except Exception:
        try:
            return float(model.getVal(v))
        except Exception:
            return float(v)

def no_summer_idx(t: int) -> int:
    """Map calendar term index to a contiguous non-summer index used for makespan (Summer=5 ignored)."""
    return t if t < 5 else (t - 1)

def build_kappa(counted_terms):
    """Return kappa(t): T -> 1..K mapping, clamping out-of-set terms to K."""
    K = len(counted_terms)
    pos = {t:i+1 for i,t in enumerate(counted_terms)}
    def kappa(t):
        return pos.get(t, max(1, K))
    return kappa, K

def clamp_eq(model, lhs_expr, target_val, name_prefix, eps=1e-6):
    """
    Add two linear constraints to emulate equality with a small tolerance:
      lhs >= target - eps ; lhs <= target + eps
    """
    ge = model.addCons(lhs_expr >= target_val - eps, name=f"{name_prefix}_ge")
    le = model.addCons(lhs_expr <= target_val + eps, name=f"{name_prefix}_le")
    return ge, le

# def build_nogood_expr(model, x, sol):
#     """
#     Build the linear 'no-good' expression from solution 'sol':
#       sum_{x=1} (1 - x) + sum_{x=0} x  >= 1
#     Return the expr; do NOT add the constraint here.
#     """
#     ones, zeros = [], []
#     for (c,t), var in x.items():
#         if model.getSolVal(sol, var) > 0.5:
#             ones.append(var)
#         else:
#             zeros.append(var)
#     expr = quicksum(1 - v for v in ones) + quicksum(v for v in zeros)
#     return expr


# -------------------- Load data --------------------

with open("course_dep_1.json") as f:
    course = json.load(f)             # credits, difficulty, availability, dependents
with open("goal_1.json") as f:
    goal = json.load(f)               # reference schedule (order is canonical)
#taken = set()
#taken = set({"ENC1101", "ENC1102","GeneralElec1","GeneralElec2","GeneralElec3","GeneralElec4","GeneralElec5","GenEdHumanities1", "GenEdHumanities2","GenEdSocialScience1","GenEdSocialScience2"})  # e.g. {"MAC2311", "ENC1101"}
#taken = set({"ENC1101", "ENC1102"})
taken = set({"MAC2311", "CIS4250"})

def run_pareto(taken, goal, course):
    # Invert dependents -> prerequisites
    EPS = 1e-9
    taken = set(taken)                 # don’t mutate caller’s set
    print(taken)
    catalog     = copy.deepcopy(course) # you WILL delete/modify inside
    goal  = copy.deepcopy(goal)   # safe for ref-term mapping, etc.

    prereq = defaultdict(list)
    for u, info in catalog.items():
        for v in info.get("dependents", []):
            if v in catalog:
                prereq[v].append(u)

    total_credits = 0
    # Add credits of taken courses
    total_credits += sum(catalog[course]["credits"] for course in taken if course in catalog)

    # Reference term indices (calendar 1..num_terms, Summer kept where it appears)
    ref_term = {}
    timeline = []
    t_idx = 1
    for sem in goal["semesters"]:
        term_type = sem.get("term")  # "Fall" | "Spring" | "Summer"
        courses_in_sem = sem.get("courses", [])
        # map every listed course to its reference index
        for c in courses_in_sem:
            ref_term[c] = t_idx
        timeline.append((t_idx, term_type, courses_in_sem, sem.get("credits", None)))
        t_idx += 1

    # 4) Helper: check that the Summer in the goal is the single Summer slot
    summer_slots = [i for (i,typ,_,_) in timeline if typ=="Summer"]
    assert len(summer_slots) <= 1, "Only one Summer is allowed by your model."

    # -------------------- Build base model (Stage 1 scaffolding) --------------------

    for c in list(catalog.keys()):
        if c in taken:
            # drop from scheduling set
            catalog.pop(c, None)
            # drop as prerequisite of others
            for d in prereq:
                if c in prereq[d]:
                    prereq[d].remove(c)


    num_terms = len(timeline)  # expect 9

    courses_list = list(catalog.keys())

    model = Model("Course_Scheduling")
    model.hideOutput()
    model.setParam("limits/time", 20) 
    # Decision vars
    x = {}         # x[c,t] ∈ {0,1}
    used = {}      # used[t] ∈ {0,1}
    term_index_var = {}  # integer term index of course c
    difficulty_load = {} # L_t

    # Create variables
    for t in range(1, num_terms+1):
        used[t] = model.addVar(f"used_{t}", vtype="B")
        difficulty_load[t] = model.addVar(f"L_{t}", vtype="C", lb=0.0)

    for c in courses_list:
        term_index_var[c] = model.addVar(f"term_index_{c}", vtype="I", lb=1, ub=num_terms)
        for t in range(1, num_terms+1):
            term_type = "Summer" if t == 5 else ("Spring" if t % 2 == 0 else "Fall")
            if term_type in catalog[c]["availability"]:
                x[c, t] = model.addVar(f"x_{c}_{t}", vtype="B")

    # 1) Single assignment per course
    for c in courses_list:
        model.addCons(quicksum(x.get((c,t), 0) for t in range(1, num_terms+1)) == 1, name=f"assign_{c}")

    # 2) Term usage links
    for t in range(1, num_terms+1):
        model.addCons(quicksum(x.get((c,t),0) for c in courses_list) >= used[t], name=f"used_lb_{t}")
        model.addCons(quicksum(x.get((c,t),0) for c in courses_list) <= len(courses_list) * used[t], name=f"used_ub_{t}")

    # 3) Prerequisites: term_index(dep) >= term_index(prereq) + 1
    for dep, prereqs in prereq.items():
        if dep not in courses_list: 
            continue
        for pre in prereqs:
            if pre not in courses_list:
                continue
            model.addCons(term_index_var[dep] >= term_index_var[pre] + 1, name=f"pr_{pre}_before_{dep}")

    # 4) Link term_index_var to x
    for c in courses_list:
        model.addCons(term_index_var[c] == quicksum(t * x.get((c,t), 0) for t in range(1, num_terms+1)),
                    name=f"term_index_link_{c}")

    # 5) Credit constraints
    for t in range(1, num_terms+1):
        credit_expr = quicksum(catalog[c]["credits"] * x.get((c,t),0) for c in courses_list)
        if t == 5:  # Summer: exact 9 credits if used, else 0
            model.addCons(credit_expr == 9 * used[t], name=f"credit_summer_{t}")
        else:
            model.addCons(credit_expr <= 15 * used[t], name=f"credit_cap_{t}")
            #model.addCons(credit_expr >= 12 * used[t], name=f"credit_cap_2{t}")

    # 6) No empty non-summer gaps: used[next] ≤ used[prev] for adjacent non-summer terms
    non_summer_terms = [t for t in range(1, num_terms+1) if t != 5]
    for prev_t, next_t in zip(non_summer_terms, non_summer_terms[1:]):
        model.addCons(used[next_t] <= used[prev_t], name=f"contiguity_{prev_t}_{next_t}")

    # 7) Difficulty loads
    for t in range(1, num_terms+1):
        model.addCons(difficulty_load[t] == quicksum(catalog[c]["difficulty"] * x.get((c,t),0) for c in courses_list),
                    name=f"diff_load_{t}")

    # ----------------Stage 0: minimize the worst underload epsilon -----------------------------
    # Comparison timeline (non-summer)
    counted_terms = [t for t in range(1, num_terms+1) if t != 5]
    # Slack & indicator variables
    s_under = {}
    z_under = {}
    Mshort = 12.0  # max possible shortfall relative to the 12-credit floor

    for t in counted_terms:
        s_under[t] = model.addVar(f"s_under[{t}]", vtype="C", lb=0.0)
        z_under[t] = model.addVar(f"z_under[{t}]", vtype="B")
        credit_expr = quicksum(catalog[c]["credits"] * x.get((c,t), 0) for c in courses_list)
        
        # min-credits with slack
        #model.addCons(credit_expr + s_under[t] >= 12 * used[t], name=f"mincred_ge_{t}")
        model.addCons(credit_expr >= 12 * used[t] - s_under[t], name=f"mincred_ge_{t}")
        # Link slack to indicator and usage (small big-M)
        model.addCons(s_under[t] <= Mshort * z_under[t], name=f"link_sz_{t}")
        model.addCons(s_under[t] <= Mshort * used[t],   name=f"link_su_{t}")
    # ----- Stage 0a: minimize the number of underloaded terms
    model.setObjective(quicksum(z_under[t] for t in counted_terms), "minimize")
    model.optimize()
    if model.getNSols() == 0:
        print("Stage 0a infeasible");  # bail / debug
    Zmin = float(model.getObjVal())

    # Fix the minimal count with a tight band (lexicographic)
    model.freeTransform()
    lhs = quicksum(z_under[t] for t in counted_terms)
    model.addCons(lhs >= Zmin - 1e-6, name="fix_under_ct_ge")
    model.addCons(lhs <= Zmin + 1e-6, name="fix_under_ct_le")

    
    # ----- Stage 0b: minimize severity given minimal count

    # Option 2 (worst shortfall): uncomment this block instead of Option 1
    eps = model.addVar("eps", vtype="C", lb=0.0)
    for t in counted_terms:
        # tie slacks to the global epsilon
        model.addCons(s_under[t] <= eps, name=f"cap_eps_{t}")
    model.setObjective(eps, "minimize")

    model.optimize()
    status0 = model.getStatus()
    print("status0 is ", status0)
    if model.getNSols() == 0:
        print("Stage 0b infeasible");  # bail / debug

    
    # Objective 0: minimize eps (L∞ slack)
    # model.setObjective(eps, "minimize")
    # model.optimize()
    # status0 = model.getStatus()
    # print("status0 is ", status0)
    # if model.getNSols() == 0:
    #     print("Stage 0 infeasible (even with slack)");  # bail or debug
    eps_star = float(model.getObjVal())
    # Fix epsilon for subsequent stages (tolerance is important)---------------------
    model.freeTransform()
    model.addCons(eps <= eps_star + 1e-6, name="fix_eps_star")
    # ----------------Stage 1: makespan----------------------------------------------
    M_span = model.addVar("makespan", vtype="I", lb=1, ub=num_terms)
    for t in range(1, num_terms+1):
        model.addCons(M_span >= no_summer_idx(t) * used[t], name=f"mkspan_link_{t}")

    model.setObjective(M_span, "minimize")

    # Solve Stage 1
    model.optimize()
    T_star = int(model.getObjVal())

    # Fix makespan for Stage 2 runs
    model.freeTransform()

    model.addCons(M_span <= T_star, name="fix_makespan_le")
    model.addCons(M_span >= T_star, name="fix_makespan_ge")

    # -------------------- Build Stage-2 ingredients (SIM raw, BAL raw) --------------------
    #kappa, K = build_kappa(counted_terms)
    # Reference index on same timeline (clamp Summer to K)
    # r_non = {}
    # for c in courses_list:
    #     if c in ref_term:
    #         r_non[c] = kappa(ref_term[c])
    # C* (comparable courses) (non taken courses in the generate dschedule)
    #Cstar = [c for c in courses_list if c in r_non and 1 <= r_non[c] <= K]

    # Constant distances d[(c,t)] = |kappa(t) - r_non[c]|
    d = {}
    for c in courses_list:
        #rc = r_non[c]
        for t in range(1, num_terms+1):
            d[(c,t)] = abs(t - ref_term[c])
            


    # SIM raw
    sim_raw = quicksum(d[(c,t)] * x.get((c,t), 0) for c in courses_list for t in range(1, num_terms+1))


    # BAL raw (MAD around constant mean mu = W/K): linearized via dev_pos/neg
    W_total = sum(catalog[c]["difficulty"] for c in courses_list)
    mu_const = float(W_total) / T_star if T_star > 0 else 0.0


    Mbig = W_total  # safe

    dev_pos, dev_neg = {}, {}
    for t in counted_terms:
        dev_pos[t] = model.addVar(vtype="C", lb=0.0, name=f"dev_pos[{t}]")
        dev_neg[t] = model.addVar(vtype="C", lb=0.0, name=f"dev_neg[{t}]")
        # Gate with used[t] so empty terms don't count
        # model.addCons(dev_pos[t] >=  difficulty_load[t] - mu_const - Mbig*(1 - used[t]), name=f"devpos_ge_{t}")
        # model.addCons(dev_neg[t] >=  mu_const - difficulty_load[t] - Mbig*(1 - used[t]), name=f"devneg_ge_{t}")
        model.addCons(dev_pos[t] - dev_neg[t] - (difficulty_load[t] - mu_const) <= Mbig*(1 - used[t]), name=f"abslink_le_{t}")
        model.addCons(dev_pos[t] - dev_neg[t] - (difficulty_load[t] - mu_const) >= -Mbig*(1 - used[t]), name=f"abslink_ge_{t}")

        model.addCons(dev_pos[t] <=  Mbig * used[t], name=f"devpos_le_{t}")
        model.addCons(dev_neg[t] <=  Mbig * used[t], name=f"devneg_le_{t}")

    BAL_raw = quicksum(dev_pos[t] + dev_neg[t] for t in counted_terms)

    # -------------------- Step 2.1: BAL-first lexicographic --------------------
    # First minimize BAL to get BAL1
    model.setObjective(BAL_raw, "minimize")
    model.optimize()
    #sol = model.getBestSol()
    BAL1 = float(model.getObjVal())
    print("BAL1:", BAL1)

    # Now minimize SIM subject to BAL == BAL1 to get SIM2 (worst SIM on Pareto frontier)
    model.freeTransform()
    ge_bal, le_bal = clamp_eq(model, BAL_raw, BAL1, name_prefix="fix_BAL_to_BAL1")
    model.setObjective(sim_raw, "minimize")
    model.optimize()
    #sol = model.getBestSol()
    SIM2 = float(model.getObjVal())
    print("SIM2:", SIM2)
    

    # -------------------- Step 2.2: SIM-first lexicographic --------------------
    # First minimize SIM to get SIM1
    model.freeTransform()

    model.delCons(ge_bal)
    model.delCons(le_bal)

    model.setObjective(sim_raw, "minimize")
    model.optimize()
    #sol = model.getBestSol()
    SIM1 = float(model.getObjVal())
    print("SIM1:", SIM1)

    # Now minimize BAL subject to SIM == SIM1 to get BAL2 (worst BAL on SIM-optimal frontier)
    model.freeTransform()
    ge_sim, le_sim = clamp_eq(model, sim_raw, SIM1, name_prefix="fix_SIM_to_SIM1")
    model.setObjective(BAL_raw, "minimize")
    model.optimize()
    sol = model.getBestSol()
    BAL2 = float(model.getObjVal())
    print("BAL2:", BAL2)

    # -------------------- Step 3: Main objective minimize SIM/SIM2 + BAL/BAL2 --------------------
    # SIM2_safe = SIM2 if SIM2 > 1e-9 else 1.0
    # BAL2_safe = BAL2 if BAL2 > 1e-9 else 1.0
    # SIM1_safe = SIM1 if SIM1 > 1e-9 else 1.0
    # BAL1_safe = BAL1 if BAL1 > 1e-9 else 1.0
    EPS = 1e-9
    SIM2_safe = max(SIM2, EPS)
    BAL2_safe = max(BAL2, EPS)
    SIM1_safe = max(SIM1, EPS)
    BAL1_safe = max(BAL1, EPS)

    # print(SIM1_safe, SIM1)
    # print(BAL1_safe, BAL1)
    # exit()

    model.freeTransform()

    model.delCons(ge_sim)
    model.delCons(le_sim)

        # ===== Pareto frontier enumeration (ε-constraint) =====
    # Make sure any temporary equality clamps are removed before starting.
    # (At this point you have T* fixed and eps_star fixed; keep those.)

    # SIM-first sweep (tighten BAL)
    pareto1, caps1 = pareto_sweep_SIM_first(model, sim_raw, BAL_raw, x, num_terms, course,
                                            delta_bal=0.1, max_pts=10, verbose="pareto_BALcap")
                            

    # Clean up caps from the sweep
    model.freeTransform()
    for cons in caps1:
        model.delCons(cons)

    # # # BAL-first sweep (tighten SIM)
    # pareto2, caps2 = pareto_sweep_BAL_first(model, sim_raw, BAL_raw, x, num_terms, course,
    #                                         delta_sim=0.1, max_pts=10, verbose="pareto_SIMcap")
    # # # Clean up caps from the sweep
    # model.freeTransform()
    # for cons in caps2:
    #     model.delCons(cons)

    # Merge and filter nondominated
    # pareto_all = nondominated(pareto1 + pareto2, eps=1e-9)

    # (Optional) Print the frontier
    print("\n==== Pareto frontier 1(SIM, BAL) ====")
    # for i, p in enumerate(pareto_all, 1):
    #     print(f"[{i:02d}] SIM={p['SIM']:.6f}  BAL={p['BAL']:.6f}  ({p['dir']})")

    for i, p in enumerate(pareto1, 1):
        # print(f"[{i:02d}] SIM={p['SIM']:.6f}  BAL={p['BAL']:.6f}  ({p['dir']})")
        print(f"[{i:02d}] SIM={p['SIM']:.6f}  BAL={p['BAL']:.6f}")

    # print("\n==== Pareto frontier 2(SIM, BAL) ====")
    # for i, p in enumerate(pareto2, 1):
    #     print(f"[{i:02d}] SIM={p['SIM']:.6f}  BAL={p['BAL']:.6f}  ({p['dir']})")

    # # Group assignments by term
    # assignments = {t: [] for t in range(1, num_terms + 1)}
    # for (c, t), var in x.items():
    #     if model.getSolVal(sol, var) > 0.5:
    #         assignments[t].append(c)
    # # Pretty print: "semester i: c1, c2, ..."
    # for t in range(1, num_terms + 1):
    #     # choose whether to skip empty semesters; comment out the if-line to show all
    #     if model.getSolVal(sol, used[t]) <= 0.5:
    #         continue
    #     courses_str = ", ".join(sorted(assignments[t])) if assignments[t] else "—"
    #     # optional: show term type too
    #     print(f"Semester {t} : {courses_str}, {val(difficulty_load[t]):.3f}")

    # return T_star, pareto_all
    return pareto1

# run_pareto(taken, goal, course)