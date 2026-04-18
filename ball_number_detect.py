import argparse
import json
import math
import os

import cv2
import numpy as np

from task1 import (
    AREA_MAX,
    AREA_MIN,
    ASPECT_MAX,
    ASPECT_MIN,
    CIRCULARITY_MIN,
    DARK_S_MAX,
    DARK_V_MAX,
    ERODE_TABLE,
    FELT_H_MARGIN,
    FELT_S_MARGIN,
    FELT_V_MARGIN,
    MORPH_KERNEL,
    process_image,
)


DEFAULT_DEBUG_DIR = "output/ball_number_debug"
DEFAULT_OUTPUT_JSON = "output/ball_numbers.json"
DEFAULT_COLOR_PROTOTYPES_JSON = "output/color_hist_prototypes.json"
FAMILY_FEATURE_NAMES = [
    "c22_low",
    "c22_high",
    "c22_bright",
    "c30_low",
    "c30_high",
    "c30_bright",
    "c42_low",
    "c42_high",
    "c42_bright",
    "r30_48_low",
    "r30_48_high",
    "r30_48_bright",
    "c30_meds",
    "c30_medv",
    "channel_range",
]
FAMILY_LDA_WEIGHTS = {
    "Cue": np.array(
        [
            -3.9076756622,
            16.6246217367,
            -9.1959333806,
            16.1590502069,
            -5.6415672963,
            -12.1328071304,
            18.8023635755,
            -53.0464091632,
            -30.3371737021,
            18.8153899862,
            45.0507148076,
            28.2057563285,
            0.4253355856,
            0.6484519637,
            -0.4275366772,
        ],
        dtype=np.float32,
    ),
    "Black": np.array(
        [
            4.9780410565,
            2.5873798025,
            -14.0781540866,
            8.0286445497,
            -0.7622869675,
            -9.5859602333,
            -1.6954376511,
            -20.1044312259,
            -13.4707262907,
            23.9743006655,
            30.4362103410,
            3.2559337696,
            0.3447652102,
            0.4603886212,
            -0.3215148206,
        ],
        dtype=np.float32,
    ),
    "Solid": np.array(
        [
            -4.8308753856,
            0.3523212126,
            -31.2869513087,
            11.3244009446,
            6.6754355259,
            -20.7996362237,
            2.6164229441,
            -14.6001134926,
            -25.7686374859,
            14.0976565187,
            19.9168335569,
            1.9301560858,
            0.3052374476,
            0.7627728304,
            -0.3324032989,
        ],
        dtype=np.float32,
    ),
    "Striped": np.array(
        [
            -9.7028938834,
            5.9281930916,
            -22.7919317798,
            12.5278593780,
            -0.1795422709,
            -18.0975975367,
            11.2291530594,
            -29.9607710540,
            -29.1813647532,
            15.4706360343,
            30.2857466202,
            13.0362602588,
            0.3505435008,
            0.7446814241,
            -0.3837819996,
        ],
        dtype=np.float32,
    ),
}
FAMILY_LDA_BIASES = {
    "Cue": -82.0470848964,
    "Black": -44.2729515889,
    "Solid": -56.4123450554,
    "Striped": -61.1961761433,
}
SOLID_STRIPED_MEAN = np.array(
    [
        0.2497136504,
        0.5266668835,
        0.4092378158,
        0.2515702343,
        0.5063423612,
        0.3894921355,
        0.2619533644,
        0.4557383767,
        0.3535322610,
        0.2595639981,
        0.4158499723,
        0.3224120362,
        137.0696378830,
        151.3133704735,
        81.2395543175,
    ],
    dtype=np.float32,
)
SOLID_STRIPED_SCALE = np.array(
    [
        0.3062235632,
        0.3776855404,
        0.3396191259,
        0.2745690972,
        0.3352727050,
        0.2961127079,
        0.2239126324,
        0.2584527440,
        0.2358602547,
        0.1678555732,
        0.2289964610,
        0.1811629558,
        51.9732832334,
        45.7393607832,
        46.1554657093,
    ],
    dtype=np.float32,
)
SOLID_STRIPED_WEIGHTS = np.array(
    [
        -0.1841468753,
        0.7117309287,
        0.5291822727,
        0.2191524951,
        -0.4787241095,
        0.3084287571,
        0.0374828002,
        -1.0965210246,
        -0.1517397182,
        0.3704778544,
        0.8541019853,
        0.3723261852,
        0.3499338283,
        -0.2811124579,
        -0.3909196026,
    ],
    dtype=np.float32,
)
BLACK_GUARD_DARK_RATIO = 0.35
BLACK_GUARD_MEDIAN_V = 75.0
BLACK_GUARD_CHANNEL_RANGE = 35.0
BLACK_GUARD_CORE_BRIGHT = 0.05
BLACK_GUARD_MEDIAN_S = 120.0
CUE_GUARD_MEDIAN_V = 195.0
CUE_GUARD_MEDIAN_S = 95.0
CUE_GUARD_HIGH_SAT = 0.04
CUE_GUARD_CHANNEL_RANGE = 60.0
CUE_GUARD_BRIGHT_RATIO = 0.70
SOLID_STRIPED_DISAGREE_SCORE = 0.04
SOLID_STRIPED_OVERRIDE_CONFIDENCE = 0.50
SOLID_STRIPED_OVERRIDE_SCORE = 0.20
IDEAL_HIST_STD_DEV = 27.205580956104885
RED_MAROON_VALUE_SPLIT = 116.66857930160546
UNIQUE_NUMBER_MIN_SCORE = 0.00
UNIQUE_NUMBER_ASSIGN_BONUS = 0.02
GEOMETRY_AREA_LOG_SIGMA = 0.55
GEOMETRY_ASPECT_SIGMA = 0.35
SPECIAL_FAMILY_SCORE_WEIGHT = 0.65
SPECIAL_GEOMETRY_SCORE_WEIGHT = 0.35
FAMILY_ASSIGN_FAMILY_WEIGHT = 0.14
FAMILY_ASSIGN_GEOMETRY_WEIGHT = 0.24
EXTRA_SPECIAL_ALT_SS_CONFIDENCE = 0.74
EXTRA_SPECIAL_ALT_COLOR_CONFIDENCE = 0.78
EXTRA_SPECIAL_ALT_MARGIN = 0.10
EXTRA_SPECIAL_MIN_GEOMETRY = 0.55
BALL_TYPE_BY_NUMBER = {
    0: "Cue",
    8: "Black",
}
SOLID_NUMBER_BY_COLOR = {
    "yellow": 1,
    "blue": 2,
    "red": 3,
    "purple": 4,
    "orange": 5,
    "green": 6,
    "maroon": 7,
}
CANONICAL_HUES = {
    "orange": 12.0,
    "yellow": 28.0,
    "green": 70.0,
    "blue": 104.0,
    "purple": 138.0,
}

HIST_CORREL_WEIGHT = 0.60
HIST_INTERSECT_WEIGHT = 0.40
PROTOTYPE_CORREL_WEIGHT = 0.55
PROTOTYPE_INTERSECT_WEIGHT = 0.45


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def collect_images(inputs):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    if not inputs:
        inputs = ["new"]

    image_paths = []
    for item in inputs:
        if os.path.isdir(item):
            image_paths.extend(
                os.path.join(item, name)
                for name in sorted(os.listdir(item))
                if name.lower().endswith(exts)
            )
        elif os.path.isfile(item):
            image_paths.append(item)

    return image_paths


def extract_circle_mask(shape, radius_scale):
    h, w = shape[:2]
    yy, xx = np.ogrid[:h, :w]
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    radius = max(1.0, min(h, w) * radius_scale)
    return ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius ** 2


def extract_ring_mask(shape, inner_scale, outer_scale):
    return extract_circle_mask(shape, outer_scale) & (~extract_circle_mask(shape, inner_scale))


def hue_distance(a, b):
    diff = abs(float(a) - float(b))
    return min(diff, 180.0 - diff)


def clamp01(value):
    return float(max(0.0, min(1.0, value)))


def summarize_masked_region(hsv, mask):
    pixels_hsv = hsv[mask].astype(np.float32)
    if len(pixels_hsv) == 0:
        return None

    hue = pixels_hsv[:, 0]
    sat = pixels_hsv[:, 1]
    val = pixels_hsv[:, 2]
    
    # Filtramos para apanhar apenas os píxeis "coloridos" (ignorando reflexos brancos/pretos)
    colored = (sat > 85) & (val > 45)
    colored_hues = hue[colored]
    
    # --- NOVO: Extração do Histograma Real da Cor ---
    hist = None
    if colored.sum() > 0:
        hist = np.zeros((180, 1), dtype=np.float32)
        np.add.at(hist, colored_hues.astype(np.int32), 1)
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)

    return {
        "low": float(((sat < 80) & (val > 80)).mean()),
        "high": float((sat > 140).mean()),
        "bright": float((val > 165).mean()),
        "dark": float((val < 70).mean()),
        "meds": float(np.median(sat)),
        "medv": float(np.median(val)),
        "stds": float(np.std(sat)),
        "stdv": float(np.std(val)),
        "median_h": float(np.median(colored_hues)) if len(colored_hues) else None,
        "colored_count": int(colored.sum()),
        "hue_hist": hist # Guardamos o histograma para comparar mais tarde!
    }


def pick_representative_hue_and_hist(region_data):
    # Procura a região (anel ou centro) que tem mais píxeis coloridos com informação válida
    best_fallback = None
    for prefix in ("r30_48", "r22_42", "c42", "c30", "c22"):
        region = region_data.get(prefix)
        if not region or region["median_h"] is None:
            continue
        if region["colored_count"] >= 8:
            return region["median_h"], region["hue_hist"], region["medv"]
        if best_fallback is None or region["colored_count"] > best_fallback[0]:
            best_fallback = (region["colored_count"], region["median_h"], region["hue_hist"], region["medv"])
            
    if best_fallback is None:
        return None, None, None
    return best_fallback[1], best_fallback[2], best_fallback[3]


def summarize_ball_roi(roi):
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    region_data = {}
    masks = {
        "c22": extract_circle_mask(roi.shape, 0.22),
        "c30": extract_circle_mask(roi.shape, 0.30),
        "c42": extract_circle_mask(roi.shape, 0.42),
        "r22_42": extract_ring_mask(roi.shape, 0.22, 0.42),
        "r30_48": extract_ring_mask(roi.shape, 0.30, 0.48),
    }

    for prefix, mask in masks.items():
        region = summarize_masked_region(hsv, mask)
        if region is not None:
            region_data[prefix] = region

    core_region = region_data.get("c30")
    if core_region is None:
        return None

    core_pixels_bgr = roi[masks["c30"]].astype(np.float32)
    median_bgr = np.median(core_pixels_bgr, axis=0)
    
    # Extraímos a mediana antiga e o novo Histograma
    median_h, hue_hist, hist_v = pick_representative_hue_and_hist(region_data)

    summary = {
        "low_sat_ratio": core_region["low"],
        "high_sat_ratio": core_region["high"],
        "bright_ratio": core_region["bright"],
        "dark_ratio": core_region["dark"],
        "median_s": core_region["meds"],
        "median_v": core_region["medv"],
        "median_h": median_h,
        "hue_hist": hue_hist, # <- Passado para o classificador
        "hist_v": hist_v,     # <- Passado para o classificador
        "channel_range": float(median_bgr.max() - median_bgr.min()),
        "median_bgr": median_bgr,
    }

    for prefix, region in region_data.items():
        for suffix in ("low", "high", "bright", "dark", "meds", "medv", "stds", "stdv"):
            summary[f"{prefix}_{suffix}"] = region[suffix]
        summary[f"{prefix}_colored_count"] = region["colored_count"]
        summary[f"{prefix}_median_h"] = region["median_h"]

    return summary


# --- CLASSIFICADORES BASEADOS EM HISTOGRAMA ---

def create_ideal_hist(target_hue):
    """Cria uma distribuição Gaussiana ideal para uma dada cor de referência."""
    ideal = np.zeros((180, 1), dtype=np.float32)
    for i in range(180):
        dist = min(abs(i - target_hue), 180 - abs(i - target_hue))
        ideal[i] = math.exp(- (dist ** 2) / (2 * (IDEAL_HIST_STD_DEV ** 2)))
    cv2.normalize(ideal, ideal, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return ideal


def normalize_hist(hist):
    if hist is None:
        return None
    hist = np.asarray(hist, dtype=np.float32).reshape(-1, 1)
    if hist.shape[0] != 180:
        return None
    if float(hist.max()) <= 0.0:
        return None
    hist = hist.copy()
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def load_color_prototypes(prototypes_path=DEFAULT_COLOR_PROTOTYPES_JSON):
    if not prototypes_path or not os.path.isfile(prototypes_path):
        return {}

    try:
        with open(prototypes_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {}

    prototypes = {}
    for color_name, value in raw.items():
        if color_name not in SOLID_NUMBER_BY_COLOR:
            continue

        hist_list = value if isinstance(value, list) else [value]
        normalized = []
        for hist in hist_list:
            normalized_hist = normalize_hist(hist)
            if normalized_hist is not None:
                normalized.append(normalized_hist)

        if normalized:
            prototypes[color_name] = normalized

    return prototypes


# Fallbacks gaussianos usados apenas se ainda não existirem protótipos reais no JSON.
IDEAL_HISTS = {color: create_ideal_hist(hue) for color, hue in CANONICAL_HUES.items()}
IDEAL_HISTS["red"] = create_ideal_hist(0.0)
IDEAL_HISTS["maroon"] = create_ideal_hist(170.0)
COLOR_PROTOTYPES = load_color_prototypes()


def score_ball_color_candidates(features):
    scores = {color: 0.0 for color in SOLID_NUMBER_BY_COLOR}
    if features is None or features.get("hue_hist") is None:
        return scores

    hist = normalize_hist(features["hue_hist"])
    if hist is None:
        return scores

    value = float(features.get("hist_v", features["median_v"]))

    for color in SOLID_NUMBER_BY_COLOR:
        prototypes = COLOR_PROTOTYPES.get(color, [])

        if prototypes:
            prototype_scores = []
            for prototype_hist in prototypes:
                corr_score = cv2.compareHist(hist, prototype_hist, cv2.HISTCMP_CORREL)
                corr_score = max(0.0, float(corr_score))

                inter_score = cv2.compareHist(hist, prototype_hist, cv2.HISTCMP_INTERSECT)
                inter_score = max(0.0, float(inter_score))

                prototype_scores.append(
                    PROTOTYPE_CORREL_WEIGHT * corr_score + PROTOTYPE_INTERSECT_WEIGHT * inter_score
                )

            score = max(prototype_scores) if prototype_scores else 0.0
        else:
            ideal_hist = IDEAL_HISTS[color]
            corr_score = cv2.compareHist(hist, ideal_hist, cv2.HISTCMP_CORREL)
            corr_score = max(0.0, float(corr_score))

            inter_score = cv2.compareHist(hist, ideal_hist, cv2.HISTCMP_INTERSECT)
            inter_score = max(0.0, float(inter_score))

            score = HIST_CORREL_WEIGHT * corr_score + HIST_INTERSECT_WEIGHT * inter_score

        # O vermelho e o bordô (maroon) são parecidos no Matiz, diferenciamos pela Luminosidade (Value).
        # Usamos o split otimizado em vez de limiares fixos.
        if color == "red":
            score *= clamp01(0.60 + 0.40 * clamp01((value - RED_MAROON_VALUE_SPLIT) / 60.0))
        elif color == "maroon":
            score *= clamp01(0.60 + 0.40 * clamp01((RED_MAROON_VALUE_SPLIT - value) / 60.0))

        scores[color] = float(score)

    return scores

def classify_ball_color(features):
    scores = score_ball_color_candidates(features)
    if not scores or max(scores.values()) == 0.0:
        return None, 0.0
        
    best_color = max(scores, key=scores.get)
    confidence = scores[best_color]
    
    return best_color, min(1.0, float(confidence))

# Atenção: Deixa as funções "classify_ball_family" e "classify_solid_striped" exatamente como já as tens no código original!

def classify_ball_family(features):
    if features is None:
        return "Unknown", 0.0

    core_bright = float(features.get("c30_bright", features.get("bright_ratio", 0.0)))

    if (
        features["low_sat_ratio"] >= 0.88
        and features["high_sat_ratio"] <= 0.05
        and features["bright_ratio"] >= 0.65
    ):
        confidence = min(1.0, 0.45 * features["low_sat_ratio"] + 0.55 * features["bright_ratio"])
        return "Cue", float(confidence)

    if (
        features["median_v"] >= CUE_GUARD_MEDIAN_V
        and features["median_s"] <= CUE_GUARD_MEDIAN_S
        and features["high_sat_ratio"] <= CUE_GUARD_HIGH_SAT
        and features["channel_range"] >= CUE_GUARD_CHANNEL_RANGE
        and features["bright_ratio"] >= CUE_GUARD_BRIGHT_RATIO
    ):
        confidence = min(
            1.0,
            0.30 * min(1.0, features["bright_ratio"])
            + 0.25 * min(1.0, features["median_v"] / 255.0)
            + 0.20 * max(0.0, 1.0 - features["median_s"] / CUE_GUARD_MEDIAN_S)
            + 0.15 * min(1.0, features["channel_range"] / 90.0)
            + 0.10,
        )
        return "Cue", float(confidence)

    if (
        features["dark_ratio"] >= 0.70
        and features["median_v"] <= 70
        and features["channel_range"] <= 65
    ):
        confidence = min(
            1.0,
            0.45 * features["dark_ratio"] + 0.30 * (1.0 - features["channel_range"] / 65.0) + 0.25,
        )
        return "Black", float(confidence)

    if (
        features["dark_ratio"] >= BLACK_GUARD_DARK_RATIO
        and features["median_v"] <= BLACK_GUARD_MEDIAN_V
        and features["channel_range"] <= BLACK_GUARD_CHANNEL_RANGE
        and core_bright <= BLACK_GUARD_CORE_BRIGHT
        and features["median_s"] <= BLACK_GUARD_MEDIAN_S
    ):
        confidence = min(
            1.0,
            0.35 * features["dark_ratio"]
            + 0.30 * (1.0 - features["median_v"] / BLACK_GUARD_MEDIAN_V)
            + 0.20 * (1.0 - features["channel_range"] / BLACK_GUARD_CHANNEL_RANGE)
            + 0.15,
        )
        return "Black", float(confidence)

    feature_vector = np.array(
        [float(features.get(name, 0.0)) for name in FAMILY_FEATURE_NAMES],
        dtype=np.float32,
    )
    scores = {
        family: float(np.dot(weights, feature_vector) + FAMILY_LDA_BIASES[family])
        for family, weights in FAMILY_LDA_WEIGHTS.items()
    }
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    family = ranked[0][0]
    score_values = np.array([item[1] for item in ranked], dtype=np.float32)
    score_values -= score_values.max()
    probabilities = np.exp(score_values / 6.0)
    probabilities /= probabilities.sum()
    confidence = float(probabilities[0])

    solid_striped_family, solid_striped_confidence, solid_striped_score = classify_solid_striped(features)

    if family in ("Solid", "Striped"):
        if solid_striped_family == family:
            return family, max(confidence, solid_striped_confidence)
        if abs(solid_striped_score) < SOLID_STRIPED_DISAGREE_SCORE:
            return family, confidence
        return solid_striped_family, solid_striped_confidence

    if confidence <= SOLID_STRIPED_OVERRIDE_CONFIDENCE and abs(solid_striped_score) >= SOLID_STRIPED_OVERRIDE_SCORE:
        return solid_striped_family, solid_striped_confidence

    return family, confidence


def classify_solid_striped(features):
    feature_vector = np.array(
        [float(features.get(name, 0.0)) for name in FAMILY_FEATURE_NAMES],
        dtype=np.float32,
    )
    standardized = (feature_vector - SOLID_STRIPED_MEAN) / SOLID_STRIPED_SCALE
    score = float(np.dot(standardized, SOLID_STRIPED_WEIGHTS))
    family = "Striped" if score >= 0.0 else "Solid"
    confidence = float(1.0 / (1.0 + np.exp(-abs(score))))
    return family, confidence, score

def family_and_color_to_number(family, color_name):
    if family == "Cue":
        return 0
    if family == "Black":
        return 8
    if family not in ("Solid", "Striped") or color_name not in SOLID_NUMBER_BY_COLOR:
        return None

    base_number = SOLID_NUMBER_BY_COLOR[color_name]
    return base_number if family == "Solid" else base_number + 8


def update_prediction_confidence(prediction):
    family_conf = float(prediction.get("family_confidence", 0.0))
    color_conf = float(prediction.get("color_confidence", 0.0))
    prediction["confidence"] = round(float(max(0.0, min(1.0, 0.6 * family_conf + 0.4 * color_conf))), 3)


def compute_geometry_score(prediction, median_area):
    width = max(1.0, float(prediction.get("w", 1.0)))
    height = max(1.0, float(prediction.get("h", 1.0)))
    area = width * height
    aspect = max(width, height) / max(1.0, min(width, height))
    area_ratio = area / max(1.0, float(median_area))

    area_score = math.exp(-((math.log(area_ratio) / GEOMETRY_AREA_LOG_SIGMA) ** 2))
    aspect_score = math.exp(-(((aspect - 1.0) / GEOMETRY_ASPECT_SIGMA) ** 2))
    return float(0.55 * aspect_score + 0.45 * area_score)


def prepare_prediction_geometry(predictions):
    if not predictions:
        return

    areas = [max(1.0, float(pred.get("w", 1.0)) * float(pred.get("h", 1.0))) for pred in predictions]
    median_area = float(np.median(areas)) if areas else 1.0

    for prediction in predictions:
        prediction["_geometry_score"] = round(compute_geometry_score(prediction, median_area), 3)


def assign_special_number(predictions, family, number):
    indices = [i for i, pred in enumerate(predictions) if pred["family"] == family]
    if not indices:
        return []

    def special_score(index):
        prediction = predictions[index]
        family_conf = float(prediction.get("family_confidence", 0.0))
        geometry_conf = float(prediction.get("_geometry_score", 0.0))
        return SPECIAL_FAMILY_SCORE_WEIGHT * family_conf + SPECIAL_GEOMETRY_SCORE_WEIGHT * geometry_conf

    best_idx = max(indices, key=special_score)
    extra_indices = []
    for idx in indices:
        predictions[idx]["color"] = family.lower()
        predictions[idx]["color_confidence"] = predictions[idx]["family_confidence"]
        predictions[idx]["number"] = number if idx == best_idx else None
        update_prediction_confidence(predictions[idx])
        if idx != best_idx:
            extra_indices.append(idx)

    return extra_indices


def maybe_reclassify_extra_special(predictions, idx):
    prediction = predictions[idx]
    features = prediction.get("_features")
    if features is None:
        return False

    solid_striped_family, solid_striped_confidence, _ = classify_solid_striped(features)
    color_scores = score_ball_color_candidates(features)
    best_color = max(color_scores, key=color_scores.get)
    best_color_score = float(color_scores[best_color])
    geometry_score = float(prediction.get("_geometry_score", 0.0))
    family_confidence = float(prediction.get("family_confidence", 0.0))

    if solid_striped_confidence < EXTRA_SPECIAL_ALT_SS_CONFIDENCE:
        return False
    if best_color_score < EXTRA_SPECIAL_ALT_COLOR_CONFIDENCE:
        return False
    if geometry_score < EXTRA_SPECIAL_MIN_GEOMETRY:
        return False
    if solid_striped_confidence - family_confidence < EXTRA_SPECIAL_ALT_MARGIN:
        return False

    prediction["family"] = solid_striped_family
    prediction["family_confidence"] = round(float(solid_striped_confidence), 3)
    prediction["color"] = best_color
    prediction["color_confidence"] = round(best_color_score, 3)
    prediction["number"] = family_and_color_to_number(solid_striped_family, best_color)
    update_prediction_confidence(prediction)
    return True


def assign_family_numbers(predictions, family):
    indices = [i for i, pred in enumerate(predictions) if pred["family"] == family]
    if not indices:
        return

    colors = list(SOLID_NUMBER_BY_COLOR.keys())
    color_scores = [score_ball_color_candidates(predictions[idx].get("_features")) for idx in indices]
    mask_count = 1 << len(colors)
    neg_inf = -1e9
    dp = [[neg_inf] * mask_count for _ in range(len(indices) + 1)]
    parent = [[None] * mask_count for _ in range(len(indices) + 1)]
    dp[0][0] = 0.0

    for row_idx in range(len(indices)):
        for mask in range(mask_count):
            current = dp[row_idx][mask]
            if current <= neg_inf / 2:
                continue

            if current > dp[row_idx + 1][mask]:
                dp[row_idx + 1][mask] = current
                parent[row_idx + 1][mask] = (mask, None)

            for color_idx, color_name in enumerate(colors):
                if mask & (1 << color_idx):
                    continue
                score = float(color_scores[row_idx].get(color_name, 0.0))
                if score < UNIQUE_NUMBER_MIN_SCORE:
                    continue

                next_mask = mask | (1 << color_idx)
                family_conf = float(predictions[indices[row_idx]].get("family_confidence", 0.0))
                geometry_conf = float(predictions[indices[row_idx]].get("_geometry_score", 0.0))
                candidate = (
                    current
                    + score
                    + UNIQUE_NUMBER_ASSIGN_BONUS
                    + FAMILY_ASSIGN_FAMILY_WEIGHT * family_conf
                    + FAMILY_ASSIGN_GEOMETRY_WEIGHT * geometry_conf
                )
                if candidate > dp[row_idx + 1][next_mask]:
                    dp[row_idx + 1][next_mask] = candidate
                    parent[row_idx + 1][next_mask] = (mask, color_idx)

    best_mask = max(range(mask_count), key=lambda mask: dp[len(indices)][mask])
    assigned = {}
    mask = best_mask
    for row_idx in range(len(indices), 0, -1):
        prev = parent[row_idx][mask]
        if prev is None:
            continue
        prev_mask, color_idx = prev
        if color_idx is not None:
            assigned[row_idx - 1] = colors[color_idx]
        mask = prev_mask

    for row_idx, pred_idx in enumerate(indices):
        color_name = assigned.get(row_idx)
        if color_name is None:
            predictions[pred_idx]["number"] = None
            update_prediction_confidence(predictions[pred_idx])
            continue

        color_conf = float(color_scores[row_idx].get(color_name, 0.0))
        predictions[pred_idx]["color"] = color_name
        predictions[pred_idx]["color_confidence"] = round(color_conf, 3)
        predictions[pred_idx]["number"] = family_and_color_to_number(family, color_name)
        update_prediction_confidence(predictions[pred_idx])


def apply_number_consistency(predictions):
    prepare_prediction_geometry(predictions)

    extra_indices = []
    extra_indices.extend(assign_special_number(predictions, "Cue", 0))
    extra_indices.extend(assign_special_number(predictions, "Black", 8))

    for idx in extra_indices:
        maybe_reclassify_extra_special(predictions, idx)

    assign_family_numbers(predictions, "Solid")
    assign_family_numbers(predictions, "Striped")


def classify_ball_number(roi):
    features = summarize_ball_roi(roi)
    family, family_conf = classify_ball_family(features)

    if family in ("Cue", "Black"):
        number = family_and_color_to_number(family, None)
        color_name = family.lower()
        color_conf = family_conf
    else:
        color_name, color_conf = classify_ball_color(features)
        number = family_and_color_to_number(family, color_name)

    confidence = float(max(0.0, min(1.0, 0.6 * family_conf + 0.4 * color_conf)))
    return {
        "family": family,
        "family_confidence": round(float(family_conf), 3),
        "color": color_name,
        "color_confidence": round(float(color_conf), 3),
        "number": number,
        "confidence": round(confidence, 3),
        "features": features,
    }


def crop_ball_roi(image, ball, padding=2):
    h, w = image.shape[:2]
    x1 = max(0, int(ball["x"]) - padding)
    y1 = max(0, int(ball["y"]) - padding)
    x2 = min(w, int(ball["x"] + ball["w"]) + padding)
    y2 = min(h, int(ball["y"] + ball["h"]) + padding)
    return image[y1:y2, x1:x2]


def draw_predictions(image, predictions):
    debug = image.copy()
    for pred in predictions:
        x = int(pred["x"])
        y = int(pred["y"])
        w = int(pred["w"])
        h = int(pred["h"])
        number = pred["number"]
        label = pred["family"]
        if number is not None and pred.get("color_confidence", pred["confidence"]) >= 0.35:
            label = f"{pred['family']} #{number}"
        if pred["family"] == "Cue":
            color = (255, 255, 255)
        elif pred["family"] == "Black":
            color = (30, 30, 30)
        elif pred["family"] == "Striped":
            color = (0, 255, 255)
        else:
            color = (0, 255, 0)

        cv2.rectangle(debug, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            debug,
            f"{label}:{pred['family']}",
            (x, max(15, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            2,
        )
    return debug


def detect_ball_numbers(image_path, debug_dir=DEFAULT_DEBUG_DIR):
    ensure_dir(debug_dir)

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    base = os.path.basename(image_path)
    name, ext = os.path.splitext(base)
    if ext == "":
        ext = ".png"

    detection = process_image(
        image_path,
        debug_dir,
        felt_h_margin=FELT_H_MARGIN,
        felt_s_margin=FELT_S_MARGIN,
        felt_v_margin=FELT_V_MARGIN,
        dark_s_max=DARK_S_MAX,
        dark_v_max=DARK_V_MAX,
        erode_table=ERODE_TABLE,
        morph_kernel=MORPH_KERNEL,
        area_min=AREA_MIN,
        area_max=AREA_MAX,
        circularity_min=CIRCULARITY_MIN,
        aspect_min=ASPECT_MIN,
        aspect_max=ASPECT_MAX,
    )

    predictions = []
    for idx, ball in enumerate(detection["balls"], start=1):
        roi = crop_ball_roi(image, ball)
        cls = classify_ball_number(roi)
        predictions.append(
            {
                "id": idx,
                "x": int(ball["x"]),
                "y": int(ball["y"]),
                "w": int(ball["w"]),
                "h": int(ball["h"]),
                "cx": int(ball["cx"]),
                "cy": int(ball["cy"]),
                "family": cls["family"],
                "family_confidence": cls["family_confidence"],
                "color": cls["color"],
                "color_confidence": cls["color_confidence"],
                "number": cls["number"],
                "confidence": cls["confidence"],
                "_features": cls["features"],
            }
        )

    apply_number_consistency(predictions)

    for pred in predictions:
        pred.pop("_features", None)
        pred.pop("_geometry_score", None)

    debug_image = draw_predictions(image, predictions)
    debug_path = os.path.join(debug_dir, f"{name}_numbers_debug{ext}")
    cv2.imwrite(debug_path, debug_image)

    return {
        "image_path": image_path,
        "num_balls": len(predictions),
        "balls": predictions,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Detect individual pool-ball identities from the existing ball detector."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Image files or folders. Defaults to the ./new folder.",
    )
    parser.add_argument(
        "--debug-dir",
        default=DEFAULT_DEBUG_DIR,
        help="Where to save debug visualizations.",
    )
    parser.add_argument(
        "--output-json",
        default=DEFAULT_OUTPUT_JSON,
        help="Where to save the aggregated predictions JSON.",
    )
    parser.add_argument(
        "--color-prototypes-json",
        default=DEFAULT_COLOR_PROTOTYPES_JSON,
        help="JSON file with real hue-histogram prototypes per color.",
    )
    args = parser.parse_args()

    global COLOR_PROTOTYPES
    COLOR_PROTOTYPES = load_color_prototypes(args.color_prototypes_json)

    ensure_dir(os.path.dirname(args.output_json) or ".")
    ensure_dir(args.debug_dir)

    image_paths = collect_images(args.inputs)
    if not image_paths:
        raise SystemExit("No images found.")

    results = []
    for path in image_paths:
        
        print(f"Processing {path}")
        results.append(detect_ball_numbers(path, args.debug_dir))

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Saved predictions to {args.output_json}")


if __name__ == "__main__":
    main()
