import os
import time
import csv
import copy
import json
from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['font.family'] = 'Times New Roman'
rcParams['mathtext.fontset'] = 'stix'  # optional: aligns math with Times-like look
rcParams.update({
    # 'axes.labelsize': 21,   # x/y label size
    # # 'axes.titlesize': 18,   # title size
    # 'xtick.labelsize': 18,  # x tick labels
    # 'ytick.labelsize': 18,  # y tick labels
    # 'legend.fontsize': 18   # legend text
    'axes.labelsize': 17,
    'xtick.labelsize': 17,
    'ytick.labelsize': 17,
    'legend.fontsize': 17,
    'axes.titlesize': 17,   # <- title size same as tick labels
})

# Core solver deps (not directly used here, but kept to match user's import expectations)
from pyscipopt import Model, quicksum
from eval_utils import evaluate_and_report

# Import Top-K runners (avoid symbol collisions by importing only what we need)
from test2_1_topk import run_topk_f1
from test2_2_topk import run_topk_f2
from chebyshev import add_chebyshev_maxmin, run_chebyshev_only
from NashSocialWelfare import add_nsw_objective, run_nsw
from NashSocialWelfare3 import add_nsw_objective3, run_nsw3
# Pareto sweep runner
from pareto_sweep import run_pareto


def to_xy(solutions):
    """Normalize list of solution dicts/tuples into list of (SIM, BAL) floats."""
    pts = []
    for it in solutions or []:
        if isinstance(it, dict):
            s = it.get("SIM_raw") or it.get("SIM")
            b = it.get("BAL_raw") or it.get("BAL")
            if s is not None and b is not None:
                pts.append((float(s), float(b)))
        elif isinstance(it, (tuple, list)) and len(it) >= 2:
            pts.append((float(it[0]), float(it[1])))
    return pts

def set_axes_fixed(xmax=65, ymax=9, xtick_step=5, ytick_step=1):
    plt.xlim(0, xmax)
    plt.ylim(0, ymax)
    plt.xticks(range(0, xmax + 1, xtick_step))
    plt.yticks(range(0, ymax + 1, ytick_step))

def set_axes_zero_to_max(point_sets, extra_points=None, pad_frac=0.05):
    all_pts = [p for s in (point_sets or []) for p in (s or [])]
    if extra_points:
        all_pts.extend([(float(x), float(y)) for (x, y) in extra_points if x is not None and y is not None])
    if not all_pts:
        return
    xs = [x for x, _ in all_pts]
    ys = [y for _, y in all_pts]
    maxx = max(xs)
    maxy = max(ys)
    plt.xlim(0, maxx + max(1e-6, pad_frac * (maxx or 1.0)))
    plt.ylim(0, maxy + max(1e-6, pad_frac * (maxy or 1.0)))



def main():
    # ---- Load inputs (as requested) ----
    with open("course_dep_1.json") as f:
        course = json.load(f)  # credits, difficulty, availability, dependents
    with open("goal_1.json") as f:
        goal = json.load(f)    # reference schedule (order is canonical)
    # Read input scenarios from CSV (each row is a list of taken courses)
    with open("input_sample2.csv", newline='') as f:
        reader = csv.reader(f)
        input_cases = [ [course.strip().strip('"') for course in row if course] for row in reader ]
    for idx, courses in enumerate(input_cases, start=1):
        taken = set(courses)
        #taken = set()
        taken_length =len(taken)
        # taken = set({"ENC1101", "ENC1102","GeneralElec1","GeneralElec2","GeneralElec3","GeneralElec4","GeneralElec5","GenEdHumanities1", "GenEdHumanities2","GenEdSocialScience1","GenEdSocialScience2"})
        # taken = set({"ENC1101", "ENC1102"})
        #taken = set({"MAC2311", "CIS4250"})

        # ---- Compute Top-10 for both formulas ----
        # best_sim_f1, best_bal_f1, f1_list = run_topk_f1(taken, goal, course)
        # best_sim_f2, best_bal_f2, f2_list = run_topk_f2(taken, goal, course)

        # pts_f1 = to_xy(f1_list)
        # pts_f2 = to_xy(f2_list)

        # ---- Pareto frontier points ----
        pareto_raw = run_pareto(taken, goal, course)  # returns list of dicts with SIM/BAL
        frontier = sorted(to_xy(pareto_raw), key=lambda p: (p[0], p[1]))

        # ---- Chebyshev points ----
        cheb_sim, cheb_bal, status, total_wall, SIM2_safe, BAL2_safe = run_chebyshev_only(taken, goal, course, bounds=None,
                       time_for_bounds=120, time_for_cheb=60,
                       aggressive=True)

        # nsw_sim, nsw_bal, status, total_wall = run_nsw(taken, goal, course)
        # nsw3_sim, nsw3_bal, status, total_wall = run_nsw3(taken, goal, course)
        
        # ---- Output paths ----
        # taken_tag = "none" if not taken else "+".join(sorted(taken))
        out_dir = "chebyshev graphs"
        os.makedirs(out_dir, exist_ok=True)
        png_path = os.path.join(out_dir, f"sim_bal_compare_{idx}.png")
        csv_path = os.path.join(out_dir, f"sim_bal_points_{idx}.csv")

        # ---- Plot (lower-left is better) ----
        plt.figure(figsize=(7.5, 5.5))

        # set_axes_zero_to_max([frontier])
        set_axes_fixed(xmax=65, ymax=9, xtick_step=5, ytick_step=1)
        # extra_points=[(best_sim_f1, best_bal_f1), (best_sim_f2, best_bal_f2)])

        # if pts_f1:
        #     xs, ys = zip(*pts_f1)
        #     plt.scatter(xs, ys, label="Top-10 (Formula 1)", marker=">", s=90, alpha=0.9, color="#87d4fa")

        # if pts_f2:
        #     xs, ys = zip(*pts_f2)n
        #     plt.scatter(xs, ys, label="Top-10 (Formula 2)", marker="<", s=90, alpha=0.9, color="#f7c26d")

        if frontier:
            fx, fy = zip(*frontier)
            plt.plot(fx, fy, linewidth=1.2, linestyle='--', color="#4F71BE")
            plt.scatter(fx, fy, label="Pareto frontier", marker="o", s=40, color="#4F71BE")

        # Highlight best solutions from each method
        def highlight(sim, bal, label, size= 90, face="white", edge="black", color="#d62728", marker="<"):
            if sim is None or bal is None:
                return
            plt.scatter([float(sim)], [float(bal)], marker=marker, s=size, linewidths=0.8,
                        facecolors=face, edgecolors=edge, color=color, zorder=10, label=label)

        
        # highlight(nsw3_sim, nsw3_bal, "Best of NSW3", size= 200, face="#ffffff", marker="o")
        # highlight(nsw_sim, nsw_bal, "Best of NSW", size= 180, face="#ed260c", marker="x")
        # highlight(best_sim_f1, best_bal_f1, "Best of Formula 1", size= 110, face="#23b2fa", marker=">")
        # highlight(best_sim_f2, best_bal_f2, "Best of Formula 2", size=110, face="#fca417", marker="<")
        highlight(cheb_sim, cheb_bal, "Best of chebyshev", size= 175, edge="#4F71BE", face="#fcba03", marker="*")
        highlight(SIM2_safe, BAL2_safe, "Nadir point", size= 40, edge="#4F71BE", face="#DCE3F2", marker="o")
        # DCE3F2
#fcba03
        plt.xlabel("SimPenalty")
        plt.ylabel("BalPenalty")
        # plt.title("Top-10 Solutions and Pareto Frontier, |C^taken|={taken_length}")
        # plt.title(rf"$|C^{{\text{{taken}}}}|={taken_length}$")
        plt.grid(True, alpha=0.5)
        plt.legend(loc="best", frameon=True)
        plt.tight_layout()
        plt.savefig(png_path, dpi=300)
        #plt.show()
        print(f"[OK] Saved figure → {png_path}")

        # ---- CSV export (reproducibility) ----
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Set", "k_index", "Objective", "SIM_raw", "BAL_raw"])
            # for d in f1_list:
            #     w.writerow(["Formula1", d.get("k_index"), d.get("objective"), d.get("SIM_raw"), d.get("BAL_raw")])
            # for d in f2_list:
            #     w.writerow(["Formula2", d.get("k_index"), d.get("objective"), d.get("SIM_raw"), d.get("BAL_raw")])
            for i, (s, b) in enumerate(frontier, 1):
                w.writerow(["Frontier", i, "", s, b])
        print(f"[OK] Saved points → {csv_path}")


if __name__ == "__main__":
    main()


