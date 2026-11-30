from pathlib import Path

import json

import numpy as np

import pandas as pd

from backend import yield_service

from backend import profitability_service

from backend import risk_service



def classify_recommendation_eligibility(row):

    # 1. Check financial constraints

    rejection_reasons = []

    if not row["Within_Budget"]:

        rejection_reasons.append(

            "Estimated cultivation cost exceeds "
            "the farmer's budget."
        )

    if row["Expected_Profit_LKR"] <= 0:

        rejection_reasons.append(

            "Expected cultivation profit is "
            "zero or negative."
        )


    # Reject financially infeasible crops

    if rejection_reasons:

        return {

            "Recommendation_Eligibility":
                "Not Eligible",

            "Eligibility_Reason":
                " ".join(rejection_reasons)
        }


    # 2. Check essential local evidence

    local_training_records = int(
        row["Local_Training_Records"]
    )

    production_records = int(
        row["Production_Historical_Records"]
    )

    insufficient_evidence = (

        local_training_records

        <

        recommendation_eligibility_config[
            "Require_Local_Training_Records"
        ]

        or

        production_records

        <

        recommendation_eligibility_config[
            "Minimum_Production_History_Records"
        ]

        or

        row["Production_Variability_Risk"]

        == "Insufficient Evidence"
    )


    if insufficient_evidence:

        return {

            "Recommendation_Eligibility":
                "Evidence Review",

            "Eligibility_Reason":

                "The crop is financially feasible, "
                "but essential local historical "
                "evidence is insufficient. Further "
                "verification is required."
        }


    # 3. Crop can enter recommendation comparison

    return {

        "Recommendation_Eligibility":
            "Eligible Candidate",

        "Eligibility_Reason":

            "Estimated cost is within budget, "
            "expected profit is positive and "
            "minimum local evidence requirements "
            "are satisfied."
    }


def create_recommendation_warnings(row):

    warnings = []


    # 1. Overall risk warning

    if row["Overall_Risk"] == "High":

        warnings.append(

            "High overall advisory risk."
        )


    # 2. Local historical evidence warning

    if row["Overall_Evidence_Status"] == (

        "Insufficient Local Evidence"
    ):

        warnings.append(

            "Insufficient local historical evidence."
        )

    elif row["Overall_Evidence_Status"] == (

        "Limited Local Evidence"
    ):

        warnings.append(

            "Limited local historical evidence."
        )


    # 3. Agronomic concerns

    if row["Agronomic_Concern_Level"] != "Low":

        warnings.append(

            "Growing-condition review required: "

            + str(row["Agronomic_Check_Status"])

            + "."
        )


    # 4. Forecast reliability

    if row["Price_Forecast_Concern"] == "High":

        warnings.append(

            "High price forecast reliability "
            "concern."
        )


    # 5. Financial downside

    if row["Combined_Stress_Profit_LKR"] <= 0:

        warnings.append(

            "Combined downside scenario "
            "produces zero profit or a loss."
        )


    # 6. Stress budget

    if not row["Combined_Stress_Within_Budget"]:

        warnings.append(

            "Cultivation cost under stress "
            "exceeds the farmer's budget."
        )


    return warnings


def assess_recommendation_eligibility(
    risk_assessment
):

    if risk_assessment.empty:

        raise ValueError(
            "Risk assessment is empty."
        )


    required_columns = [

        "Crop",

        "District",

        "Season",

        "Within_Budget",

        "Expected_Profit_LKR",

        "Local_Training_Records",

        "Production_Historical_Records",

        "Production_Variability_Risk",

        "Overall_Evidence_Status",

        "Overall_Risk",

        "Agronomic_Concern_Level",

        "Agronomic_Check_Status",

        "Price_Forecast_Concern",

        "Combined_Stress_Profit_LKR",

        "Combined_Stress_Within_Budget"
    ]


    missing_columns = [

        column

        for column in required_columns

        if column not in risk_assessment.columns
    ]


    if missing_columns:

        raise ValueError(

            f"Missing required columns: "
            f"{missing_columns}"
        )


    assessment = risk_assessment.copy()


    if assessment.duplicated(

        subset=["District", "Crop", "Season"]

    ).any():

        raise ValueError(
            "Duplicate crop assessment records."
        )


    if assessment[required_columns].isna().any().any():

        raise ValueError(
            "Required eligibility information "
            "contains missing values."
        )


    # Apply eligibility rules

    eligibility_results = [

        classify_recommendation_eligibility(row)

        for _, row in assessment.iterrows()
    ]


    eligibility_df = pd.DataFrame(

        eligibility_results,

        index=assessment.index
    )


    assessment = pd.concat(

        [assessment, eligibility_df],

        axis=1
    )


    # Create warnings

    warning_lists = assessment.apply(

        create_recommendation_warnings,

        axis=1
    )


    assessment["Recommendation_Warning_Count"] = (

        warning_lists.apply(len)
    )


    assessment["Recommendation_Warnings"] = (

        warning_lists.apply(

            lambda warnings:

                " ".join(warnings)

                if warnings

                else "No additional flagged concerns."
        )
    )


    # Add candidate review status

    def classify_candidate_review(row):

        if row["Recommendation_Eligibility"] == (

            "Not Eligible"
        ):

            return "Excluded by financial constraints"


        if row["Recommendation_Eligibility"] == (

            "Evidence Review"
        ):

            return "Further evidence required"


        if row["Recommendation_Warning_Count"] > 0:

            return "Candidate with caution"


        return "Candidate for further assessment"


    assessment["Candidate_Review_Status"] = (

        assessment.apply(

            classify_candidate_review,

            axis=1
        )
    )


    # Preserve limitations for every crop

    assessment["Recommendation_Assessment_Status"] = (

        "Provisional historical demonstration"
    )


    assessment["Recommendation_Limitation"] = (

        "Financial eligibility does not establish "
        "farm-level suitability. Price and cost "
        "data end in 2024. Selling dates are "
        "illustrative. Historical cost provenance, "
        "crop duration, rainfall suitability, future "
        "weather and yield uncertainty require "
        "further verification."
    )


    return assessment.sort_values(

        ["Expected_Profit_LKR", "Crop"],

        ascending=[False, True]

    ).reset_index(drop=True)


def calculate_recommendation_scores(
    eligible_crops
):

    candidates = eligible_crops.copy()

    if candidates.empty:
        return candidates


    # 1. Calculate relative profit score

    maximum_profit = candidates[
        "Expected_Profit_LKR"
    ].max()

    candidates["Profit_Score"] = (

        candidates["Expected_Profit_LKR"]

        / maximum_profit

        * 100
    )


    # 2. Calculate financial resilience score

    positive_stress_profit = candidates[

        "Combined_Stress_Profit_LKR"

    ].clip(lower=0)

    maximum_stress_profit = (
        positive_stress_profit.max()
    )

    if maximum_stress_profit > 0:

        candidates[
            "Financial_Resilience_Score"
        ] = (

            positive_stress_profit

            / maximum_stress_profit

            * 100
        )

    else:

        candidates[
            "Financial_Resilience_Score"
        ] = 0.0


    # Reduce resilience score if stressed
    # expenses exceed the farmer's budget

    over_stress_budget = (

        ~candidates[
            "Combined_Stress_Within_Budget"
        ]
    )

    candidates.loc[

        over_stress_budget,

        "Financial_Resilience_Score"

    ] *= recommendation_ranking_config[

        "Stress_Budget_Penalty_Multiplier"
    ]


    # 3. Convert individual risk levels
    # to numerical decision scores

    risk_scores = (
        recommendation_ranking_config[
            "Risk_Level_Scores"
        ]
    )

    individual_risk_scores = pd.DataFrame(

        {

            column:

                candidates[column].map(
                    risk_scores
                )

            for column in overall_risk_dimensions
        },

        index=candidates.index
    )

    if individual_risk_scores.isna().any().any():

        raise ValueError(
            "Unexpected risk level in assessment."
        )

    candidates["Risk_Score"] = (

        individual_risk_scores.mean(axis=1)
    )


    # 4. Calculate evidence score

    candidates["Evidence_Score"] = (

        candidates[
            "Overall_Evidence_Status"
        ]

        .map(

            recommendation_ranking_config[
                "Evidence_Scores"
            ]
        )
    )

    if candidates[
        "Evidence_Score"
    ].isna().any():

        raise ValueError(
            "Unexpected local evidence status."
        )


    # 5. Calculate weighted balanced score

    weights = recommendation_ranking_config[
        "Balanced_Weights"
    ]

    candidates["Balanced_Score"] = (

        sum(

            candidates[column] * weight

            for column, weight in weights.items()
        )
    )


    # Preserve numerical risk ordering
    # for the risk-conscious strategy

    candidates["Overall_Risk_Order"] = (

        candidates["Overall_Risk"].map({

            "Low": 1,

            "Medium": 2,

            "High": 3
        })
    )

    if candidates[
        "Overall_Risk_Order"
    ].isna().any():

        raise ValueError(
            "Unexpected overall risk level."
        )


    candidates["Stress_Profitable"] = (

        candidates[
            "Combined_Stress_Profit_LKR"
        ] > 0
    )

    return candidates


def rank_crop_recommendations(
    eligibility_assessment,
    priority="Balanced"
):

    supported_priorities = (

        recommendation_ranking_config[
            "Supported_Priorities"
        ]
    )

    if priority not in supported_priorities:

        raise ValueError(

            f"Unsupported farmer priority: {priority}"
        )


    required_columns = [

        "Crop",

        "District",

        "Season",

        "Recommendation_Eligibility",

        "Expected_Profit_LKR",

        "ROI_pct",

        "Combined_Stress_Profit_LKR",

        "Combined_Stress_Within_Budget",

        "Overall_Risk",

        "Overall_Evidence_Status",

        "High_Risk_Dimension_Count",

        "Recommendation_Warnings"

    ] + overall_risk_dimensions


    missing_columns = [

        column

        for column in required_columns

        if column not in eligibility_assessment.columns
    ]

    if missing_columns:

        raise ValueError(

            f"Missing ranking columns: {missing_columns}"
        )


    assessment = eligibility_assessment.copy()


    if assessment["Crop"].duplicated().any():

        raise ValueError(
            "Duplicate crops in recommendation input."
        )


    # Select eligible crops only

    candidates = assessment.loc[

        assessment["Recommendation_Eligibility"]

        == "Eligible Candidate"

    ].copy()


    # Handle a farming request with
    # no eligible crops

    if candidates.empty:

        candidates["Recommendation_Rank"] = (

            pd.Series(dtype="Int64")
        )

        candidates["Farmer_Priority"] = (

            pd.Series(dtype="object")
        )

        return {

            "Priority": priority,

            "Ranked_Crops": candidates,

            "Eligible_Crop_Count": 0,

            "Top_Candidate": None,

            "Message":

                "No crops meet the current eligibility "
                "requirements. Review budget, land "
                "area or local evidence."
        }


    # Check required candidate data

    if candidates[
        required_columns
    ].isna().any().any():

        raise ValueError(
            "Eligible candidates contain "
            "missing ranking information."
        )


    if not np.isfinite(

        candidates[
            [
                "Expected_Profit_LKR",

                "Combined_Stress_Profit_LKR",

                "ROI_pct"
            ]
        ].to_numpy(dtype=float)

    ).all():

        raise ValueError(
            "Financial ranking inputs must be finite."
        )


    if not (

        candidates["Expected_Profit_LKR"] > 0

    ).all():

        raise ValueError(
            "Eligible crops must have positive profit."
        )


    # Calculate transparent scoring components

    candidates = calculate_recommendation_scores(

        candidates
    )


    # --------------------------------------------------
    # STRATEGY 1: PROFIT-FOCUSED
    # --------------------------------------------------

    if priority == "Profit-focused":

        candidates = candidates.sort_values(

            [
                "Expected_Profit_LKR",

                "Combined_Stress_Profit_LKR",

                "Crop"
            ],

            ascending=[False, False, True]
        )

        ranking_reason = (

            "Ranked primarily by expected "
            "cultivation profit."
        )


    # --------------------------------------------------
    # STRATEGY 2: RISK-CONSCIOUS
    # --------------------------------------------------

    elif priority == "Risk-conscious":

        candidates = candidates.sort_values(

            [
                "Overall_Risk_Order",

                "Stress_Profitable",

                "Combined_Stress_Within_Budget",

                "Evidence_Score",

                "High_Risk_Dimension_Count",

                "Risk_Score",

                "Combined_Stress_Profit_LKR",

                "Expected_Profit_LKR",

                "Crop"
            ],

            ascending=[

                True,

                False,

                False,

                False,

                True,

                False,

                False,

                False,

                True
            ]
        )

        ranking_reason = (

            "Ranked by lower overall advisory risk, "
            "downside profitability, stressed "
            "budget feasibility, evidence quality "
            "and individual risk indicators."
        )


    # --------------------------------------------------
    # STRATEGY 3: BALANCED
    # --------------------------------------------------

    else:

        candidates = candidates.sort_values(

            [
                "Balanced_Score",

                "Overall_Risk_Order",

                "Expected_Profit_LKR",

                "Crop"
            ],

            ascending=[False, True, False, True]
        )

        ranking_reason = (

            "Ranked by weighted profit, financial "
            "resilience, risk and evidence scores."
        )


    # Assign recommendation ranks

    candidates = candidates.reset_index(drop=True)

    candidates["Recommendation_Rank"] = (

        np.arange(1, len(candidates) + 1)
    )

    candidates["Farmer_Priority"] = priority

    candidates["Ranking_Reason"] = ranking_reason


    # Keep financial and risk warnings visible

    candidates["Recommendation_Status"] = (

        "Provisional ranked candidate"
    )

    candidates["Ranking_Warning"] = (

        "Ranking reflects the selected farmer priority "
        "under historical demonstration assumptions. "
        "It is not a probability of suitability or "
        "a verified planting recommendation."
    )


    # Generate personalized explanations

    def create_ranking_explanation(row):

        explanation = (

            f"Rank {int(row['Recommendation_Rank'])} "

            f"under the {priority} strategy. "

            f"Expected profit: "

            f"LKR {row['Expected_Profit_LKR']:,.2f}. "

            f"Combined stress profit: "

            f"LKR {row['Combined_Stress_Profit_LKR']:,.2f}. "

            f"Overall advisory risk: "

            f"{row['Overall_Risk']}. "
        )

        if priority == "Balanced":

            explanation += (

                f"Balanced score: "

                f"{row['Balanced_Score']:.2f}/100. "
            )

        explanation += row[
            "Recommendation_Warnings"
        ]

        return explanation


    candidates["Personalized_Explanation"] = (

        candidates.apply(

            create_ranking_explanation,

            axis=1
        )
    )


    # Return ranking and top candidate

    top = candidates.iloc[0]

    return {

        "Priority": priority,

        "Ranked_Crops": candidates,

        "Eligible_Crop_Count": len(candidates),

        "Top_Candidate": {

            "Crop": top["Crop"],

            "Expected_Profit_LKR": float(
                top["Expected_Profit_LKR"]
            ),

            "Overall_Risk": top["Overall_Risk"],

            "Balanced_Score": float(
                top["Balanced_Score"]
            ),

            "Explanation": top[
                "Personalized_Explanation"
            ]
        },

        "Message":

            "Provisional ranking completed. "
            "Review all crop-specific warnings."
    }


def generate_crop_recommendations(
    district,
    season,
    land_area_ha,
    budget_lkr,
    selling_month,
    priority="Balanced",
    selected_crops=None,
    custom_costs=None,
    top_n=5
):

    # Validate recommendation count

    if (

        isinstance(top_n, bool)

        or not isinstance(
            top_n, (int, np.integer)
        )

        or top_n <= 0
    ):

        raise ValueError(

            "top_n must be a positive integer."
        )


    # Validate farmer priority

    if priority not in (

        recommendation_ranking_config[
            "Supported_Priorities"
        ]
    ):

        raise ValueError(

            f"Unsupported farmer priority: {priority}"
        )


    # STAGE 1: Crop yield prediction

    yield_result = assess_candidate_crop_yields(

        district=district,

        season=season,

        selected_crops=selected_crops
    )


    # STAGE 2: Price forecasting and profitability

    profitability = assess_crop_profitability(

        crop_yield_assessment=

            yield_result["Yield_Assessment"],

        district=district,

        season=season,

        land_area_ha=land_area_ha,

        budget_lkr=budget_lkr,

        selling_month=selling_month,

        custom_costs=custom_costs
    )


    # STAGE 3: Complete risk assessment

    risk_assessment = assess_crop_risk(

        profitability_assessment=profitability,

        weather_inputs=

            yield_result["Candidate_Inputs"]
    )


    # STAGE 4: Recommendation eligibility

    eligibility = assess_recommendation_eligibility(

        risk_assessment
    )


    # STAGE 5: Personalized ranking

    ranking = rank_crop_recommendations(

        eligibility_assessment=eligibility,

        priority=priority
    )


    ranked_crops = ranking["Ranked_Crops"]


    # STAGE 6: Retain all candidate categories

    evidence_review = eligibility.loc[

        eligibility["Recommendation_Eligibility"]

        == "Evidence Review"

    ].copy()


    excluded_crops = eligibility.loc[

        eligibility["Recommendation_Eligibility"]

        == "Not Eligible"

    ].copy()


    # STAGE 7: Generate final recommendation output

    return {

        "Farmer_Inputs": {

            "District": district,

            "Season": season,

            "Land_Area_ha": float(land_area_ha),

            "Budget_LKR": float(budget_lkr),

            "Selling_Month": str(selling_month),

            "Priority": priority
        },

        "Summary": {

            "Crops_Assessed": len(eligibility),

            "Eligible_Crops": len(ranked_crops),

            "Evidence_Review_Crops":

                len(evidence_review),

            "Excluded_Crops": len(excluded_crops),

            "Top_Candidate":

                ranking["Top_Candidate"],

            "Message": ranking["Message"]
        },

        "Recommendations":

            ranked_crops.head(top_n).copy(),

        "All_Ranked_Crops": ranked_crops,

        "Evidence_Review": evidence_review,

        "Excluded_Crops": excluded_crops,

        "Complete_Assessment": eligibility,

        "Candidate_Inputs":

            yield_result["Candidate_Inputs"],

        "Assessment_Warning":

            "Historical demonstration using price "
            "and cost data ending in 2024. "
            "Selling dates and farming conditions "
            "are illustrative. This is not verified "
            "current planting advice."
    }



def initialize_recommendation_service(models_dir=None):

    global overall_risk_dimensions
    global recommendation_eligibility_config
    global recommendation_ranking_config

    global assess_candidate_crop_yields
    global assess_crop_profitability
    global assess_crop_risk

    if models_dir is None:
        models_dir = (
            Path(__file__).resolve().parent.parent
            / "models"
        )

    models_dir = Path(models_dir)

    with open(
        models_dir / "recommendation_runtime_config.json",
        "r",
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    overall_risk_dimensions = settings[
        "overall_risk_dimensions"
    ]

    recommendation_eligibility_config = settings[
        "recommendation_eligibility_config"
    ]

    recommendation_ranking_config = settings[
        "recommendation_ranking_config"
    ]

    # Connect the existing services without retraining

    assess_candidate_crop_yields = (
        yield_service.assess_candidate_crop_yields
    )

    assess_crop_profitability = (
        profitability_service.assess_crop_profitability
    )

    assess_crop_risk = (
        risk_service.assess_crop_risk
    )

    required_services = {
        "yield": assess_candidate_crop_yields,
        "profitability": assess_crop_profitability,
        "risk": assess_crop_risk
    }

    for name, function in required_services.items():

        if not callable(function):
            raise RuntimeError(
                f"{name} service is unavailable"
            )

    return {
        "status": "initialized",
        "recommendation_functions": 6,
        "configuration_groups": 3,
        "connected_services": list(
            required_services.keys()
        )
    }

