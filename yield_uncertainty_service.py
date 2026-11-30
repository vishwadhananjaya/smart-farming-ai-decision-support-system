
from pathlib import Path
import json
import numpy as np
import pandas as pd

from backend import yield_service


uncertainty_reference = None
uncertainty_config = None


def initialize_yield_uncertainty_service(models_dir=None):

    global uncertainty_reference
    global uncertainty_config

    if models_dir is None:
        models_dir = (
            Path(__file__).resolve().parent.parent
            / "models"
        )

    models_dir = Path(models_dir)

    uncertainty_reference = pd.read_csv(
        models_dir / "yield_uncertainty_reference.csv"
    )

    with open(
        models_dir / "yield_uncertainty_config.json",
        "r",
        encoding="utf-8"
    ) as file:
        uncertainty_config = json.load(file)

    if len(uncertainty_reference) != 17:
        raise ValueError(
            "Expected 17 crop uncertainty records"
        )

    if uncertainty_reference["Crop"].duplicated().any():
        raise ValueError(
            "Duplicate crop uncertainty records"
        )

    if uncertainty_reference["Half_Width_kg_ha"].isna().any():
        raise ValueError(
            "Missing uncertainty interval widths"
        )

    if (
        uncertainty_reference["Half_Width_kg_ha"] < 0
    ).any():
        raise ValueError(
            "Invalid negative interval width"
        )

    return {
        "status": "initialized",
        "crops": len(uncertainty_reference),
        "target_coverage": uncertainty_config["Target_Coverage"],
        "calibration_year": uncertainty_config["Calibration_Year"],
        "evaluation_year": uncertainty_config["Evaluation_Year"]
    }


def estimate_yield_uncertainty(district, crop, season):

    if uncertainty_reference is None:
        raise RuntimeError(
            "Yield uncertainty service not initialized"
        )

    yield_result = (
        yield_service.assess_candidate_crop_yields(
            district=district,
            season=season
        )
    )

    assessment = yield_result["Yield_Assessment"]

    matching_yield = assessment.loc[
        assessment["Crop"] == crop
    ]

    if len(matching_yield) != 1:
        raise ValueError(
            "Unsupported crop or missing yield assessment"
        )

    reference = uncertainty_reference.loc[
        uncertainty_reference["Crop"] == crop
    ]

    if len(reference) != 1:
        raise ValueError(
            "Missing crop uncertainty reference"
        )

    yield_row = matching_yield.iloc[0]
    uncertainty_row = reference.iloc[0]

    predicted_yield = float(
        yield_row["Predicted_Yield_kg_ha"]
    )

    half_width = float(
        uncertainty_row["Half_Width_kg_ha"]
    )

    lower_yield = max(
        0.0,
        predicted_yield - half_width
    )

    upper_yield = predicted_yield + half_width

    reliability = str(
        uncertainty_row["Reliability_Status"]
    )

    method = str(
        uncertainty_row["Calibration_Method"]
    )

    evaluation_coverage = (
        uncertainty_row["Evaluation_Coverage_pct"]
    )

    if pd.isna(evaluation_coverage):
        evaluation_coverage = None
    else:
        evaluation_coverage = float(
            evaluation_coverage
        )

    warnings = []

    if method == "Global fallback":
        warnings.append(
            "Crop-specific calibration evidence was limited. "
            "A pooled global error width was used."
        )

    if reliability != "Met target in historical evaluation":
        warnings.append(
            "Crop-level interval reliability requires caution: "
            + reliability + "."
        )

    warnings.append(
        "This is an experimental historical prediction interval. "
        "Future coverage is not guaranteed."
    )

    warnings.append(
        "Historical evaluation may not represent current "
        "climate, crop management or market conditions."
    )

    return {
        "District": district,
        "Crop": crop,
        "Season": season,
        "Predicted_Yield_kg_ha": round(
            predicted_yield, 2
        ),
        "Lower_Yield_kg_ha": round(
            lower_yield, 2
        ),
        "Upper_Yield_kg_ha": round(
            upper_yield, 2
        ),
        "Interval_Half_Width_kg_ha": round(
            half_width, 2
        ),
        "Target_Coverage_pct": (
            uncertainty_config["Target_Coverage"] * 100
        ),
        "Calibration_Method": method,
        "Calibration_Records": int(
            uncertainty_row["Calibration_Records"]
        ),
        "Evaluation_Records": int(
            uncertainty_row["Evaluation_Records"]
        ),
        "Evaluation_Coverage_pct": evaluation_coverage,
        "Reliability_Status": reliability,
        "Overall_Historical_Coverage_pct": (
            uncertainty_config[
                "Overall_Evaluation_Coverage_pct"
            ]
        ),
        "Interval_Status": (
            "Experimental retrospective yield interval"
        ),
        "Warnings": warnings
    }
