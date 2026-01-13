import time
import csv
import copy
import json
from collections import defaultdict
from pyscipopt import Model, quicksum
from eval_utils import evaluate_and_report
from chebyshev2 import add_chebyshev_maxmin, run_chebyshev_only
#from scheduler import (load_json, create_high_priority_courses, create_failed_courses, get_dependents, can_take_course, is_prereq, find_nearest_available_course, remove_trailing_empty_semesters, restore_summer_courses_to_goal, manage_credit_limit, find_semester_by_name, calculate_similarity_score, calculate_difficulty_score, run_heuristic)

#compare the speed of F1 and F2 MILP

with open("course_dep_1.json") as f:
    course_data = json.load(f)             # credits, difficulty, availability, dependents


with open("goal_1.json") as f:
    goal_data = json.load(f)               # reference schedule (order is canonical)


# Read input scenarios from CSV (each row is a list of taken courses)
with open("input_sample3.csv", newline='') as f:
    reader = csv.reader(f)
    input_cases = [ [course.strip().strip('"') for course in row if course] for row in reader ]


with open("chebyshev_report_final2.csv", "w", newline='') as f_out:
    EPS = 1e-9
    writer = csv.writer(f_out)
    # Write header row
    writer.writerow([

        "Input No.", "Status (Chebyshev)", "Taken courses Count", 
        "gap 0.a", "Time 0.a", "gap 0.b", "Time 0.b", "gap 1", "Time 1", "gap 2.a", "Time 2.a","gap 2.b", "Time 2.b","gap 2.c", "Time 2.c","gap 2.d", "Time 2.d",
        "gap chebyshev", "Time Chebyshev","Total Time (ms)"
    ])
    # Iterate over each input case
    for idx, courses in enumerate(input_cases, start=1):
        taken = set(courses)
        # Run MILP1
        print(idx)
        taken_length =len(taken)
        # start1 = time.perf_counter()
        # milp_makespan1, milp_sim1, milp_bal1, milp_status1, milp_total_credits1, SIM1_1, SIM2_1, BAL1_1, BAL2_1, total_time1 = run_milp1(taken, goal_data, course_data)
        # total_time1 = total_time1* 1000.0
        # milp_time_ms1 = (time.perf_counter() - start1) * 1000.0

        # Run MILP2
        # start2 = time.perf_counter()
        # milp_makespan2, milp_sim2, milp_bal2, milp_status2, milp_total_credits2, SIM1_2, SIM2_2, BAL1_2, BAL2_2, total_time2 = run_milp2(taken, goal_data, course_data)
        # total_time2 = total_time2 * 1000.0
        # milp_time_ms2 = (time.perf_counter() - start2) * 1000.0

        start3 = time.perf_counter()
        chev_sim, chev_bal, chebyshev_status, total_time, gap1, gap2, gap3, gap4, gap5, gap6, gap7, final_gap , time1, time2, time3, time4, time5, time6, time7, finaltime= run_chebyshev_only(taken, goal_data, course_data, bounds=None,time_for_bounds=10, time_for_cheb=10,aggressive=True)
        total_time = total_time *1000.0
        # milp_time_ms = (time.perf_counter() - start1) * 1000.0
        

        # writer.writerow([
        #     idx,
        #     str(milp_status1), str(milp_status2),
        #     f"{milp_time_ms1:.2f}", f"{milp_time_ms2:.2f}", f"{milp_time_ms3:.2f}", f"{taken_length:.2f}"
        # ])
        writer.writerow([
            idx,
            str(chebyshev_status), f"{taken_length:.2f}",  f"{gap1:.4f}",  f"{time1:.4f}",  f"{gap2:.4f}",  f"{time2:.4f}",  f"{gap3:.4f}",  f"{time3:.4f}", 
            f"{gap4:.4f}", f"{time4:.4f}", f"{gap5:.4f}", f"{time5:.4f}", f"{gap6:.4f}", f"{time6:.4f}", f"{gap7:.4f}", f"{time7:.4f}", 
             f"{final_gap:.4f}", f"{finaltime:.4f}", f"{total_time:.4f}"
        ])
        