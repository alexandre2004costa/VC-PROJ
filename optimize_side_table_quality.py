import optimize_table_quality as base


base.DEFAULT_STUDY_NAME = "table_side_quality"
base.DEFAULT_BEST_PARAMS_OUT = "output/best_side_table_quality_params.json"
base.DEFAULT_VIEW_FILTER = "side"
base.TUNABLE_PARAM_KEYS = (
    "side_bottom_end",
    "side_bottom_start",
    "side_depth_gain",
    "side_lateral_gain",
    "side_left_end",
    "side_left_start",
    "side_right_end",
    "side_right_start",
    "side_skew_gain",
    "side_top_end",
    "side_top_start",
    "side_vertical_gain",
)


if __name__ == "__main__":
    base.main()
