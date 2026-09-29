"""Write the classical benchmark tables from hard-coded values.

This is NOT a reproduction. The numbers below are transcribed from a recorded
20-repeat run; nothing is computed here. The script exists only so that the
repository is self-consistent for a reader who has not yet run anything.

To actually reproduce these tables, run experiments_classical.py, or run
check_reproduction.py, which re-runs the pipeline and compares its output
against the stored files. Only that comparison is evidence of reproduction.
"""
import os

import pandas as pd

from pathlib import Path

OUT = str(Path(__file__).resolve().parent)
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- calibration
cal = pd.DataFrame([
    ("COCOMO81",   80.0, 75.312, 13.972,  3.034,  3.034, 0.590, 0.0, 3171.109, 536.659, 18.125, 20, 69.189,  81.436, -4.688),
    ("COCOMO81",   90.0, 93.125, 11.088,  6.763,  6.763, 3.707, 0.0, 3006.725, 536.659, 18.125, 20, 88.265,  97.985,  3.125),
    ("COCOMO81",   95.0,100.000,  0.000,    None,   None,  None, None,   None, 536.659, 18.125, 20,100.000, 100.000,  5.000),
    ("China",      80.0, 81.120,  5.062,  3.236,  3.236, 0.270, 0.0,12514.692,2536.304, 24.240, 20, 78.901,  83.339,  1.120),
    ("China",      90.0, 90.240,  3.667,  4.469,  4.469, 0.495, 0.0,16646.600,2536.304, 24.240, 20, 88.633,  91.847,  0.240),
    ("China",      95.0, 95.080,  3.514,  6.602,  6.602, 1.229, 0.0,23273.956,2536.304, 24.240, 20, 93.540,  96.620,  0.080),
    ("Desharnais", 80.0, 81.190, 10.645,  2.059,  2.059, 0.263, 0.0, 9362.006,2022.763, 39.286, 20, 76.525,  85.856,  1.190),
    ("Desharnais", 90.0, 91.190,  8.912,  2.794,  2.794, 0.721, 0.0,12441.221,2022.763, 39.286, 20, 87.285,  95.096,  1.190),
    ("Desharnais", 95.0, 93.571,  8.069,  3.423,  3.423, 1.089, 0.0,15892.123,2022.763, 39.286, 20, 90.035,  97.108, -1.429),
    ("Maxwell",    80.0, 83.438, 10.783,  2.287,  2.287, 0.310, 0.0,15303.441,3491.084, 25.625, 20, 78.712,  88.163,  3.438),
    ("Maxwell",    90.0, 95.938,  7.661,  3.403,  3.403, 0.875, 0.0,22399.310,3491.084, 25.625, 20, 92.580,  99.295,  5.938),
    ("Maxwell",    95.0,100.000,  0.000,    None,   None,  None, None,   None,3491.084, 25.625, 20,100.000, 100.000,  5.000),
], columns=["dataset","nominal","coverage","coverage_sd","k_gmean","k_median","k_sd",
            "k_iqr","interval_score","MAE","Pred25","n_rep","cov_lo95","cov_hi95","deviation"])
cal.to_csv(f"{OUT}/calibration_summary.csv", index=False)

# ------------------------------------------------------------------- learners
lrn = pd.DataFrame([
    ("COCOMO81","GradBoost",   93.750, 8.111,  6.969,  6.969, 5.103,0.0, 3408.683, 500.547,19.375,20,90.195,97.305),
    ("COCOMO81","RandomForest",93.125,11.088,  6.763,  6.763, 3.707,0.0, 3006.725, 536.659,18.125,20,88.265,97.985),
    ("COCOMO81","SVR-RBF",     92.500, 8.507, 25.525, 25.525,18.832,0.0, 6347.451, 631.074,12.812,20,88.772,96.228),
    ("COCOMO81","XGBoost",     95.000, 6.602,  7.440,  7.440, 3.335,0.0, 3163.042, 534.308,18.750,20,92.107,97.893),
    ("China","GradBoost",      90.520, 4.073,  4.897,  4.897, 0.590,0.0,19028.091,2605.580,22.560,20,88.735,92.305),
    ("China","RandomForest",   90.240, 3.667,  4.469,  4.469, 0.495,0.0,16646.600,2536.304,24.240,20,88.633,91.847),
    ("China","SVR-RBF",        89.600, 3.779,  4.712,  4.712, 0.614,0.0,18856.390,2728.413,21.880,20,87.944,91.256),
    ("China","XGBoost",        90.240, 4.386,  5.028,  5.028, 0.635,0.0,20275.938,2670.178,22.360,20,88.318,92.162),
    ("Desharnais","GradBoost", 91.429, 8.406,  2.873,  2.873, 0.818,0.0,13659.349,2169.875,36.905,20,87.745,95.112),
    ("Desharnais","RandomForest",91.190,8.912, 2.794,  2.794, 0.721,0.0,12441.221,2022.763,39.286,20,87.285,95.096),
    ("Desharnais","SVR-RBF",   90.476, 7.409,  2.978,  2.978, 0.952,0.0,18782.323,2336.210,33.810,20,87.229,93.724),
    ("Desharnais","XGBoost",   91.429, 9.088,  2.947,  2.947, 0.897,0.0,14198.954,2154.842,36.905,20,87.446,95.411),
    ("Maxwell","GradBoost",    97.188, 6.242,  3.692,  3.692, 1.104,0.0,27040.641,3405.661,31.250,20,94.452,99.923),
    ("Maxwell","RandomForest", 95.938, 7.661,  3.403,  3.403, 0.875,0.0,22399.310,3491.084,25.625,20,92.580,99.295),
    ("Maxwell","SVR-RBF",      95.938, 6.809,  6.046,  6.046, 2.573,0.0,33121.368,3987.400,26.562,20,92.953,98.922),
    ("Maxwell","XGBoost",      97.188, 3.780,  3.606,  3.606, 0.899,0.0,26324.455,3741.430,26.875,20,95.531,98.844),
], columns=["dataset","learner","coverage","coverage_sd","k_gmean","k_median","k_sd",
            "k_iqr","interval_score","MAE","Pred25","n_rep","cov_lo95","cov_hi95"])
lrn.to_csv(f"{OUT}/learners_summary.csv", index=False)

# learners_statistics.csv and methods_statistics.csv are NOT regenerated
# here. They carry the exact sign-test columns computed from the per-dataset
# differences, and an earlier version of this script overwrote them with a
# superseded bootstrap p-value. Run the notebook to regenerate them properly.

# -------------------------------------------------------------------- methods
mth = pd.DataFrame([
    ("COCOMO81","CQR",            93.125, 7.283,25.110,26.026,12.417,7.956, 5435.528, 555.545,20.312,20,89.933,96.317),
    ("COCOMO81","CV+",            98.125, 2.939, 8.860, 8.426, 5.163,1.406, 2781.016, 521.797,17.188,20,96.837,99.413),
    ("COCOMO81","Cross-conformal",93.750, 8.111, 5.105, 5.105, 1.688,0.000, 2510.801, 502.171,18.750,20,90.195,97.305),
    ("COCOMO81","Split conformal",93.125,11.088, 6.763, 6.763, 3.707,0.000, 3006.725, 536.659,18.125,20,88.265,97.985),
    ("China","CQR",               90.120, 3.417, 5.193, 5.139, 0.688,1.603,16578.601,2577.051,23.320,20,88.623,91.617),
    ("China","CV+",               95.600, 2.132, 6.388, 6.355, 0.478,0.276,19784.580,2446.680,25.800,20,94.665,96.535),
    ("China","Cross-conformal",   90.440, 2.942, 4.353, 4.353, 0.211,0.000,16322.378,2445.995,25.560,20,89.151,91.729),
    ("China","Split conformal",   90.240, 3.667, 4.469, 4.469, 0.495,0.000,16646.600,2536.304,24.240,20,88.633,91.847),
    ("Desharnais","CQR",          91.429, 7.505, 3.723, 3.594, 0.815,0.887,15599.983,2035.173,36.667,20,88.139,94.718),
    ("Desharnais","CV+",          96.190, 5.484, 3.212, 3.185, 0.482,0.207,13339.208,1966.886,38.571,20,93.787,98.594),
    ("Desharnais","Cross-conformal",91.905,8.043,2.426, 2.426, 0.200,0.000,10892.983,1968.576,40.476,20,88.380,95.430),
    ("Desharnais","Split conformal",91.190,8.912,2.794, 2.794, 0.721,0.000,12441.221,2022.763,39.286,20,87.285,95.096),
    ("Maxwell","CQR",             94.062, 8.949, 6.003, 5.939, 2.107,1.323,32043.480,3470.117,30.625,20,90.141,97.984),
    ("Maxwell","CV+",             98.125, 3.570, 3.320, 3.259, 0.348,0.254,20606.701,3172.592,30.938,20,96.560,99.690),
    ("Maxwell","Cross-conformal", 95.000, 7.198, 2.715, 2.715, 0.241,0.000,18447.273,3113.458,31.875,20,91.845,98.155),
    ("Maxwell","Split conformal", 95.938, 7.661, 3.403, 3.403, 0.875,0.000,22399.310,3491.084,25.625,20,92.580,99.295),
], columns=["dataset","method","coverage","coverage_sd","k_gmean","k_median","k_sd",
            "k_iqr","interval_score","MAE","Pred25","n_rep","cov_lo95","cov_hi95"])
mth.to_csv(f"{OUT}/methods_summary.csv", index=False)

# see the note above: the methods statistics file is not regenerated here either

# ------------------------------------------------------------------- subgroup
pd.DataFrame([
    ("China","AFP",          90.189, 91.713, 88.699),
    ("Desharnais","PointsAjust", 96.897, 90.188, 87.101),
    ("COCOMO81","loc",       98.819, 94.511, 85.433),
    ("Maxwell","Size",       96.792, 96.250, 94.286),
], columns=["dataset","size_attribute","band1","band2","band3"]
).to_csv(f"{OUT}/subgroup_coverage.csv", index=False)

# ------------------------------------------------------------------- datasets
pd.DataFrame([
    ("China",      499, 12,    26.0, 54620.0, "person-hours"),
    ("Desharnais",  81, 10,   546.0, 23940.0, "person-hours"),
    ("COCOMO81",    63, 19,     5.9, 11400.0, "person-months"),
    ("Maxwell",     62, 26,   583.0, 63694.0, "person-months"),
], columns=["dataset","n","features","min_effort","max_effort","unit"]
).to_csv(f"{OUT}/datasets_overview.csv", index=False)

for f in sorted(os.listdir(OUT)):
    print(" ", f)
