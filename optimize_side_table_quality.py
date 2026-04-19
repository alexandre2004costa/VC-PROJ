import optimize_table_quality as base


base.DEFAULT_STUDY_NAME = "table_side_quality"
base.DEFAULT_STORAGE = "sqlite:///table_side_quality_optuna.db"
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

#Params = [side_bottom_end: 2.75, side_bottom_start: 2.06, side_depth_gain: -0.2899999999999999, side_lateral_gain: -1.2, side_left_end: 0.09, side_left_start: 2.37, side_right_end: 2.2199999999999998, side_right_start: 1.1, side_skew_gain: 0.020000000000000018, side_top_end: 0.22000000000000003, side_top_start: 0.64, side_vertical_gain: 0.9299999999999999]