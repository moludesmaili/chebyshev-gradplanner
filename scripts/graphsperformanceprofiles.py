import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ------------------ Matplotlib style (same as your previous graphs) ------------------
rcParams['font.family'] = 'Times New Roman'
rcParams['mathtext.fontset'] = 'stix'
rcParams.update({
    'axes.labelsize': 15,
    'xtick.labelsize': 15,
    'ytick.labelsize': 15,
    'legend.fontsize': 15,
    'axes.titlesize': 15,   # <- title size same as tick labels
})

# Colors consistent with your SIM/BAL graphs
COLOR_CHEB   = "#4F71BE"  # blue
COLOR_ACTUAL = "#fcba03"  # yellow/orange

EXCEL_PATH = "PerformanceProfiles.xlsx"  # make sure this is the filled file
OUT_DIR    = "performance_profiles_plots2"


def plot_profile(df: pd.DataFrame,
                 title: str,
                 out_path: str,
                 tau_col: str = "Tau",
                 cheb_col: str = "Cheb_Fraction",
                 actual_col: str = "Actual_Fraction",
                 custom_xticks=None,
                 custom_xlim=None):
    """
    Plot a standard performance profile:
      x-axis: Tau
      y-axis: fraction of students
      curves: Chebyshev vs Actual
    """

    # Keep only rows where Tau and both fractions are present
    df_plot = df[[tau_col, cheb_col, actual_col]].dropna(subset=[tau_col, cheb_col, actual_col]).copy()

    if df_plot.empty:
        print(f"[WARN] No valid data to plot for: {title}")
        return

    # Force numeric (handles any accidental string cells)
    df_plot[tau_col]    = pd.to_numeric(df_plot[tau_col],    errors="coerce")
    df_plot[cheb_col]   = pd.to_numeric(df_plot[cheb_col],   errors="coerce")
    df_plot[actual_col] = pd.to_numeric(df_plot[actual_col], errors="coerce")

    df_plot = df_plot.dropna(subset=[tau_col, cheb_col, actual_col])

    if df_plot.empty:
        print(f"[WARN] Data became empty after numeric conversion for: {title}")
        return

    # Sort by Tau
    df_plot = df_plot.sort_values(by=tau_col)

    tau    = df_plot[tau_col].values
    cheb   = df_plot[cheb_col].values
    actual = df_plot[actual_col].values

    plt.figure(figsize=(7.5, 5.5))

    # Step-style performance profile (standard Dolan–Moré look)
    plt.step(
        tau, cheb,
        where="post",
        label="GradPlanner",
        color=COLOR_CHEB,
        linewidth=2.5,
        linestyle="--",
    )

    plt.step(
        tau, actual,
        where="post",
        label="Actual plans",
        color=COLOR_ACTUAL,
        linewidth=2.0,
    )

    # Axes ranges
    if custom_xlim is not None:
        plt.xlim(custom_xlim[0], custom_xlim[1])
    else:
        plt.xlim(tau.min(), tau.max())

    plt.ylim(0.0, 1.1)

    # X-ticks
    if custom_xticks is not None:
        plt.xticks(custom_xticks)
    else:
        unique_tau = sorted(df_plot[tau_col].unique())
        plt.xticks(unique_tau)

    # y-ticks from 0 to 1
    plt.yticks([i / 10.0 for i in range(0, 11)])

    plt.xlabel(r"$\tau$")
    plt.ylabel("Fraction of students")
    plt.title(title)
    # plt.grid(True, alpha=0.5)
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Saved: {out_path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    xls = pd.ExcelFile(EXCEL_PATH)

    # Common SIM ticks you requested
    sim_xticks = [1, 5, 10, 15, 20, 25, 30]
    # sim_xlim   = (0, 30)

    # --------------- SIM penalty ---------------
    # Class 1 (Delayed)
    df_sim_c1 = pd.read_excel(xls, sheet_name="SIM_Class1")
    plot_profile(
        df_sim_c1,
        title="Performance profile of similarity penalty (Delayed students cohort)",
        out_path=os.path.join(OUT_DIR, "SIM_Class1_profile.png"),
        custom_xticks=sim_xticks,
        # custom_xlim=sim_xlim,
    )

    # Class 2 (On-track)
    df_sim_c2 = pd.read_excel(xls, sheet_name="SIM_cClass2")
    plot_profile(
        df_sim_c2,
        title="Performance profile of similarity penalty (On-track students cohort)",
        out_path=os.path.join(OUT_DIR, "SIM_Class2_profile.png"),
        custom_xticks=sim_xticks,
        # custom_xlim=sim_xlim,
    )

    # --------------- BAL penalty ---------------
    # Class 1
    df_bal_c1 = pd.read_excel(xls, sheet_name="BAL_class1")
    plot_profile(
        df_bal_c1,
        title="Performance profile of difficulty balance penalty (Delayed students cohort)",
        out_path=os.path.join(OUT_DIR, "BAL_Class1_profile.png"),
    )

    # Class 2
    df_bal_c2 = pd.read_excel(xls, sheet_name="BAL_class2")
    plot_profile(
        df_bal_c2,
        title="Performance profile of difficulty balance penalty (On-track students cohort)",
        out_path=os.path.join(OUT_DIR, "BAL_Class2_profile.png"),
    )

    # --------------- T (graduation term) ---------------
    # Class 1
    df_t_c1 = pd.read_excel(xls, sheet_name="T_class1")
    plot_profile(
        df_t_c1,
        title="Performance profile of graduation semester (Delayed students cohort)",
        out_path=os.path.join(OUT_DIR, "T_Class1_profile.png"),
    )

    # Class 2
    df_t_c2 = pd.read_excel(xls, sheet_name="T_Class2")
    plot_profile(
        df_t_c2,
        title="Performance profile of graduation semester (On-track students cohort)",
        out_path=os.path.join(OUT_DIR, "T_Class2_profile.png"),
    )


if __name__ == "__main__":
    main()
