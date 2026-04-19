import optimize_table_quality as base


base.DEFAULT_STUDY_NAME = "table_topdown_quality"
base.DEFAULT_STORAGE = "sqlite:///table_topdown_quality_optuna.db"
base.DEFAULT_BEST_PARAMS_OUT = "output/best_topdown_table_quality_params.json"
base.DEFAULT_VIEW_FILTER = "top_down"
base.TUNABLE_PARAM_KEYS = (
    "border_expand",
    "min_scan_scale",
    "max_scan_scale",
    "inlier_thresh",
)


if __name__ == "__main__":
    base.main()
