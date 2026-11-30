from pathlib import Path

import json

import numpy as np

import pandas as pd



def assess_crop_risk(
    profitability_assessment,
    weather_inputs=None
):

    # 1. Copy the supplied profitability assessment

    risk_data = profitability_assessment.copy()

    required_columns = [

        "District",
        "Crop",
        "Season",
        "Predicted_Yield_kg_ha",
        "Predicted_Price_LKR_per_kg",
        "Estimated_Cost_LKR_ha",
        "Land_Area_ha",
        "Budget_LKR",
        "Expected_Profit_LKR",
        "Within_Budget",
        "Local_Training_Records",
        "Agronomic_Check_Status",
        "District_Soil_pH",
        "Expected_Temperature_C",
        "Rolling_Test_MAPE_pct",
        "Historical_Interval_Coverage_pct",
        "Price_Model_Disagreement_pct"
    ]

    missing_columns = [

        column

        for column in required_columns

        if column not in risk_data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if risk_data.empty:

        raise ValueError(
            "Profitability assessment is empty."
        )

    if risk_data.duplicated(
        subset=["District", "Crop", "Season"]
    ).any():

        raise ValueError(
            "Duplicate crop assessment records."
        )


    # 2. Retrieve historical price risk

    price_columns = [

        "Crop",
        "Historical_Price_Volatility_pct",
        "Recent_Price_Volatility_pct",
        "Price_Volatility_Risk",
        "Price_Volatility_Reason"
    ]

    risk_data = risk_data.merge(

        price_risk_classified[price_columns],

        on="Crop",

        how="left",

        validate="many_to_one"
    )


    # 3. Retrieve historical production risk

    production_columns = [

        "District",
        "Crop",
        "Season",
        "Production_Historical_Records",
        "Production_CV_pct",
        "Production_Variability_Risk",
        "Production_Evidence_Status",
        "Production_Variability_Reason"
    ]

    risk_data = risk_data.merge(

        production_risk_classified[
            production_columns
        ],

        on=["District", "Crop", "Season"],

        how="left",

        validate="many_to_one"
    )


    # Verify reference matching

    if risk_data[

        [
            "Price_Volatility_Risk",
            "Production_Variability_Risk",
            "Production_Historical_Records"
        ]

    ].isna().any().any():

        raise ValueError(
            "Missing historical risk reference."
        )


    # 4. Assess agronomic concerns

    risk_data["Agronomic_Concern_Level"] = (

        risk_data[
            "Agronomic_Check_Status"
        ].apply(
            classify_agronomic_risk
        )
    )

    risk_data["Agronomic_Risk_Reason"] = (

        risk_data.apply(
            create_agronomic_risk_reason,
            axis=1
        )
    )


    # 5. Preserve historical weather context

    if weather_inputs is not None:

        weather_reference = (

            weather_inputs[
                [
                    "District",
                    "Season",
                    "Expected_Rainfall_Total_mm"
                ]
            ]

            .drop_duplicates()

            .rename(columns={

                "Expected_Rainfall_Total_mm":
                    "Expected_Seasonal_Rainfall_mm"
            })
        )

        risk_data = risk_data.merge(

            weather_reference,

            on=["District", "Season"],

            how="left",

            validate="many_to_one"
        )

    else:

        risk_data[
            "Expected_Seasonal_Rainfall_mm"
        ] = np.nan


    risk_data["Rainfall_Assessment_Status"] = (

        "Not Classified - Requirement Period "
        "Requires Verification"
    )

    risk_data["Weather_Anomaly_Status"] = (

        "Not Assessed - Current Forecast Unavailable"
    )

    risk_data["Weather_Risk_Reason"] = (

        "Historical weather assumptions are not "
        "current weather forecasts. Rainfall "
        "suitability and future weather anomalies "
        "remain unclassified."
    )


    # 6. Retrieve configured stress assumptions

    price_drop = financial_risk_settings[
        "Price_Decrease_pct"
    ]

    yield_drop = financial_risk_settings[
        "Yield_Decrease_pct"
    ]

    cost_increase = financial_risk_settings[
        "Cost_Increase_pct"
    ]

    minimum_roi = financial_risk_settings[
        "Minimum_Stress_ROI_pct"
    ]


    results = []


    # 7. Calculate risks for each crop

    for _, row in risk_data.iterrows():

        result = row.to_dict()

        base_yield = float(
            row["Predicted_Yield_kg_ha"]
        )

        base_price = float(
            row["Predicted_Price_LKR_per_kg"]
        )

        base_cost = float(
            row["Estimated_Cost_LKR_ha"]
        )

        land_area = float(
            row["Land_Area_ha"]
        )

        budget = float(
            row["Budget_LKR"]
        )


        # Financial downside scenarios

        scenarios = {

            "Price_Downside": (
                price_drop, 0, 0
            ),

            "Yield_Downside": (
                0, yield_drop, 0
            ),

            "Cost_Upside": (
                0, 0, cost_increase
            ),

            "Combined_Stress": (
                price_drop,
                yield_drop,
                cost_increase
            )
        }


        for scenario_name, adjustments in (
            scenarios.items()
        ):

            scenario_result = (

                calculate_financial_stress(

                    predicted_yield_kg_ha=
                        base_yield,

                    predicted_price_lkr_kg=
                        base_price,

                    cost_per_ha_lkr=
                        base_cost,

                    land_area_ha=
                        land_area,

                    price_decrease_pct=
                        adjustments[0],

                    yield_decrease_pct=
                        adjustments[1],

                    cost_increase_pct=
                        adjustments[2]
                )
            )

            result[
                f"{scenario_name}_Profit_LKR"
            ] = scenario_result[
                "Expected_Profit_LKR"
            ]

            if scenario_name == "Combined_Stress":

                result[
                    "Combined_Stress_ROI_pct"
                ] = scenario_result[
                    "ROI_pct"
                ]

                result[
                    "Combined_Stress_Cost_LKR"
                ] = scenario_result[
                    "Total_Cultivation_Cost_LKR"
                ]


        # 8. Classify financial risk

        stress_profit = result[
            "Combined_Stress_Profit_LKR"
        ]

        stress_roi = result[
            "Combined_Stress_ROI_pct"
        ]

        stress_cost = result[
            "Combined_Stress_Cost_LKR"
        ]

        result[
            "Combined_Stress_Within_Budget"
        ] = stress_cost <= budget

        result[
            "Stress_Profit_Reduction_LKR"
        ] = round(

            row["Expected_Profit_LKR"]
            - stress_profit,

            2
        )

        result["Financial_Risk"] = (

            classify_financial_risk(

                base_profit=
                    row["Expected_Profit_LKR"],

                stressed_profit=
                    stress_profit,

                stressed_roi=
                    stress_roi,

                stressed_cost=
                    stress_cost,

                budget=budget
            )
        )


        # Financial risk explanation

        if row["Expected_Profit_LKR"] <= 0:

            financial_reason = (
                "The original assessment predicts "
                "zero profit or a loss."
            )

        elif stress_profit <= 0:

            financial_reason = (
                "The combined downside scenario "
                "produces zero profit or a loss."
            )

        elif stress_cost > budget:

            financial_reason = (
                "The combined downside remains "
                "profitable but exceeds the budget."
            )

        elif stress_roi < minimum_roi:

            financial_reason = (
                "The combined downside remains "
                "profitable but ROI is below "
                f"{minimum_roi:.0f}%."
            )

        else:

            financial_reason = (
                "The combined downside remains "
                "profitable, with ROI of at least "
                f"{minimum_roi:.0f}% and cost "
                "within budget."
            )

        result["Financial_Risk_Reason"] = (
            financial_reason
        )


        # 9. Assess forecasting reliability

        mape_concern = classify_mape_concern(

            row["Rolling_Test_MAPE_pct"]
        )

        coverage_concern = (
            classify_interval_concern(

                row["Historical_Interval_Coverage_pct"]
            )
        )

        disagreement_concern = (
            classify_disagreement_concern(

                row["Price_Model_Disagreement_pct"]
            )
        )

        result["MAPE_Concern"] = (
            mape_concern
        )

        result["Interval_Coverage_Concern"] = (
            coverage_concern
        )

        result["Model_Disagreement_Concern"] = (
            disagreement_concern
        )

        result["Price_Forecast_Concern"] = (

            combine_forecast_concerns(

                [
                    mape_concern,
                    coverage_concern,
                    disagreement_concern
                ]
            )
        )


        result["Forecast_Concern_Reason"] = (

            f"Historical rolling MAPE: "
            f"{row['Rolling_Test_MAPE_pct']:.2f}% "
            f"({mape_concern}). "

            f"Historical interval coverage: "
            f"{row['Historical_Interval_Coverage_pct']:.2f}% "
            f"({coverage_concern}). "

            f"Model disagreement: "
            f"{row['Price_Model_Disagreement_pct']:.2f}% "
            f"({disagreement_concern}). "

            "These historical indicators do not "
            "guarantee future forecast accuracy."
        )


        # Preserve stress assumptions

        result["Stress_Price_Decrease_pct"] = (
            price_drop
        )

        result["Stress_Yield_Decrease_pct"] = (
            yield_drop
        )

        result["Stress_Cost_Increase_pct"] = (
            cost_increase
        )


        # 10. Classify overall evidence

        result["Overall_Evidence_Status"] = (

            classify_overall_evidence(result)
        )


        # 11. Classify overall risk

        result["Overall_Risk"] = (

            classify_overall_risk(result)
        )

        result["High_Risk_Dimension_Count"] = sum(

            result[column] == "High"

            for column in overall_risk_dimensions
        )

        result["Overall_Risk_Reason"] = (

            create_overall_risk_reason(result)
        )


        result["Overall_Risk_Method"] = (

            "Conservative rule-based prototype"
        )

        result["Overall_Risk_Warning"] = (

            "Risk classifications are advisory "
            "and based on provisional thresholds. "
            "They are not probabilities of "
            "crop failure or financial loss. "
            "Yield uncertainty intervals and "
            "future weather extremes have not "
            "been fully assessed."
        )

        results.append(result)


    # 12. Return complete risk assessment

    return (

        pd.DataFrame(results)

        .sort_values(

            "Expected_Profit_LKR",

            ascending=False
        )

        .reset_index(drop=True)
    )


def classify_overall_risk(row):

    risk_levels = [

        row[column]

        for column in overall_risk_dimensions
    ]

    allowed_levels = {

        "Low",

        "Medium",

        "High",

        "Insufficient Evidence"
    }

    if not set(risk_levels).issubset(
        allowed_levels
    ):

        raise ValueError(
            "Unexpected risk classification."
        )

    local_training_records = int(

        row["Local_Training_Records"]
    )

    production_records = int(

        row["Production_Historical_Records"]
    )


    # Rule 1: Serious identified concern

    if "High" in risk_levels:

        return "High"


    # Rule 2: Insufficient essential evidence

    if (

        "Insufficient Evidence" in risk_levels

        or local_training_records == 0

        or production_records < 2
    ):

        return "High"


    # Rule 3: Moderate concern or limited evidence

    if (

        "Medium" in risk_levels

        or local_training_records < 5

        or production_records < 5
    ):

        return "Medium"


    # Rule 4: All assessed indicators Low

    return "Low"


def classify_interval_concern(coverage):

    if pd.isna(coverage):

        return "Insufficient Evidence"

    coverage = float(coverage)

    if not np.isfinite(coverage) or not (
        0 <= coverage <= 100
    ):

        raise ValueError(
            "Coverage must be between 0 and 100."
        )

    if coverage >= forecast_reliability_thresholds[
        "Coverage_Low_Minimum"
    ]:

        return "Low"

    if coverage >= forecast_reliability_thresholds[
        "Coverage_Medium_Minimum"
    ]:

        return "Medium"

    return "High"


def classify_agronomic_risk(status):

    if pd.isna(status):

        return "Insufficient Evidence"

    status = str(status).strip()

    if status in agronomic_risk_rules:

        return agronomic_risk_rules[status]

    # Handle alternative wording for both
    # checks requiring review

    normalized_status = status.lower()

    if (

        "both" in normalized_status

        and "review" in normalized_status
    ):

        return "High"

    return "Insufficient Evidence"


def combine_forecast_concerns(concerns):

    if "High" in concerns:

        return "High"

    if "Insufficient Evidence" in concerns:

        return "Insufficient Evidence"

    if "Medium" in concerns:

        return "Medium"

    return "Low"


def classify_mape_concern(mape):

    if pd.isna(mape):

        return "Insufficient Evidence"

    mape = float(mape)

    if not np.isfinite(mape) or mape < 0:

        raise ValueError(
            "MAPE must be finite and non-negative."
        )

    if mape < forecast_reliability_thresholds[
        "MAPE_Low_Upper"
    ]:

        return "Low"

    if mape < forecast_reliability_thresholds[
        "MAPE_Medium_Upper"
    ]:

        return "Medium"

    return "High"


def calculate_financial_stress(
    predicted_yield_kg_ha,
    predicted_price_lkr_kg,
    cost_per_ha_lkr,
    land_area_ha,
    price_decrease_pct=0,
    yield_decrease_pct=0,
    cost_increase_pct=0
):

    # 1. Validate scenario adjustments

    adjustments = {

        "Price decrease": price_decrease_pct,

        "Yield decrease": yield_decrease_pct,

        "Cost increase": cost_increase_pct
    }

    for name, value in adjustments.items():

        if not np.isfinite(float(value)):

            raise ValueError(
                f"{name} must be finite."
            )

        if float(value) < 0:

            raise ValueError(
                f"{name} cannot be negative."
            )

    if price_decrease_pct >= 100:

        raise ValueError(
            "Price decrease must be below 100%."
        )

    if yield_decrease_pct >= 100:

        raise ValueError(
            "Yield decrease must be below 100%."
        )


    # 2. Calculate adjusted yield

    stressed_yield = (

        float(predicted_yield_kg_ha)

        *

        (1 - yield_decrease_pct / 100)
    )


    # 3. Calculate adjusted selling price

    stressed_price = (

        float(predicted_price_lkr_kg)

        *

        (1 - price_decrease_pct / 100)
    )


    # 4. Calculate adjusted cultivation cost

    stressed_cost = (

        float(cost_per_ha_lkr)

        *

        (1 + cost_increase_pct / 100)
    )


    # 5. Reuse the profitability function

    result = calculate_profitability(

        predicted_yield_kg_ha=
            stressed_yield,

        predicted_price_lkr_kg=
            stressed_price,

        cost_per_ha_lkr=
            stressed_cost,

        land_area_ha=
            land_area_ha
    )

    return result


def calculate_profitability(
    predicted_yield_kg_ha,
    predicted_price_lkr_kg,
    cost_per_ha_lkr,
    land_area_ha
):

    # 1. Validate inputs

    inputs = {
        "Predicted yield": predicted_yield_kg_ha,
        "Predicted price": predicted_price_lkr_kg,
        "Cost per hectare": cost_per_ha_lkr,
        "Land area": land_area_ha
    }

    for name, value in inputs.items():

        if not np.isfinite(float(value)):

            raise ValueError(
                f"{name} must be a finite number."
            )

        if float(value) <= 0:

            raise ValueError(
                f"{name} must be greater than zero."
            )


    predicted_yield_kg_ha = float(
        predicted_yield_kg_ha
    )

    predicted_price_lkr_kg = float(
        predicted_price_lkr_kg
    )

    cost_per_ha_lkr = float(
        cost_per_ha_lkr
    )

    land_area_ha = float(
        land_area_ha
    )


    # 2. Calculate total expected production

    expected_production = (
        predicted_yield_kg_ha
        * land_area_ha
    )


    # 3. Calculate expected revenue

    expected_revenue = (
        expected_production
        * predicted_price_lkr_kg
    )


    # 4. Calculate total cultivation cost

    total_cost = (
        cost_per_ha_lkr
        * land_area_ha
    )


    # 5. Calculate expected profit

    expected_profit = (
        expected_revenue
        - total_cost
    )


    # 6. Calculate return on investment

    roi_pct = (

        expected_profit

        /

        total_cost

    ) * 100


    # 7. Calculate break-even selling price

    break_even_price = (

        total_cost

        /

        expected_production
    )


    # 8. Calculate break-even production

    break_even_production = (

        total_cost

        /

        predicted_price_lkr_kg
    )


    # 9. Determine financial status

    if expected_profit > 0:

        financial_status = "Expected Profit"

    elif expected_profit < 0:

        financial_status = "Expected Loss"

    else:

        financial_status = "Break-even"


    # 10. Return profitability results

    return {

        "Land_Area_ha":
            land_area_ha,

        "Predicted_Yield_kg_ha":
            round(
                predicted_yield_kg_ha, 2
            ),

        "Predicted_Price_LKR_per_kg":
            round(
                predicted_price_lkr_kg, 2
            ),

        "Estimated_Cost_LKR_ha":
            round(
                cost_per_ha_lkr, 2
            ),

        "Expected_Production_kg":
            round(
                expected_production, 2
            ),

        "Expected_Revenue_LKR":
            round(
                expected_revenue, 2
            ),

        "Total_Cultivation_Cost_LKR":
            round(
                total_cost, 2
            ),

        "Expected_Profit_LKR":
            round(
                expected_profit, 2
            ),

        "ROI_pct":
            round(
                roi_pct, 2
            ),

        "Break_Even_Price_LKR_per_kg":
            round(
                break_even_price, 2
            ),

        "Break_Even_Production_kg":
            round(
                break_even_production, 2
            ),

        "Financial_Status":
            financial_status
    }


def classify_financial_risk(
    base_profit,
    stressed_profit,
    stressed_roi,
    stressed_cost,
    budget
):

    if base_profit <= 0:

        return "High"

    if stressed_profit <= 0:

        return "High"

    if stressed_roi < financial_risk_settings[
        "Minimum_Stress_ROI_pct"
    ]:

        return "Medium"

    if stressed_cost > budget:

        return "Medium"

    return "Low"


def classify_disagreement_concern(disagreement):

    if pd.isna(disagreement):

        return "Insufficient Evidence"

    disagreement = float(disagreement)

    if not np.isfinite(disagreement) or disagreement < 0:

        raise ValueError(
            "Model disagreement must be "
            "finite and non-negative."
        )

    if disagreement < forecast_reliability_thresholds[
        "Disagreement_Low_Upper"
    ]:

        return "Low"

    if disagreement < forecast_reliability_thresholds[
        "Disagreement_Medium_Upper"
    ]:

        return "Medium"

    return "High"


def create_overall_risk_reason(row):

    reasons = []

    # Identify High risk dimensions

    high_dimensions = [

        risk_dimension_names[column]

        for column in overall_risk_dimensions

        if row[column] == "High"
    ]

    if high_dimensions:

        reasons.append(

            "High concern identified in: "

            + ", ".join(high_dimensions)

            + "."
        )


    # Identify insufficient evidence

    insufficient_dimensions = [

        risk_dimension_names[column]

        for column in overall_risk_dimensions

        if row[column] == "Insufficient Evidence"
    ]

    if insufficient_dimensions:

        reasons.append(

            "Insufficient evidence for: "

            + ", ".join(insufficient_dimensions)

            + "."
        )


    # Identify Medium risk dimensions

    medium_dimensions = [

        risk_dimension_names[column]

        for column in overall_risk_dimensions

        if row[column] == "Medium"
    ]

    if medium_dimensions:

        reasons.append(

            "Moderate concern identified in: "

            + ", ".join(medium_dimensions)

            + "."
        )


    # Check local evidence

    if row["Overall_Evidence_Status"] == (

        "Insufficient Local Evidence"
    ):

        reasons.append(

            "Essential local historical evidence "

            "is insufficient. A precautionary "

            "High classification is applied "

            "where appropriate."
        )

    elif row["Overall_Evidence_Status"] == (

        "Limited Local Evidence"
    ):

        reasons.append(

            "Local historical evidence is limited; "

            "interpret predictions cautiously."
        )


    # Preserve financial feasibility separately

    if not row["Within_Budget"]:

        reasons.append(

            "Estimated cultivation cost exceeds "

            "the farmer's available budget."
        )

    if row["Expected_Profit_LKR"] <= 0:

        reasons.append(

            "The original financial assessment "

            "predicts no profit or a loss."
        )


    if not reasons:

        reasons.append(

            "All assessed risk indicators are Low "

            "and local historical evidence is available."
        )


    # Always preserve assessment limitations

    reasons.append(

        "This is an advisory risk classification. "

        "Future weather extremes, farm-level soil "

        "conditions, rainfall suitability and actual "

        "market outcomes remain uncertain."
    )

    return " ".join(reasons)


def create_agronomic_risk_reason(row):

    status = row["Agronomic_Check_Status"]

    level = row["Agronomic_Concern_Level"]

    soil_ph = row["District_Soil_pH"]

    temperature = row[
        "Expected_Temperature_C"
    ]

    if level == "Insufficient Evidence":

        return (

            "Available agronomic information "

            "is insufficient for classification."
        )

    if status == "Both Checks Passed":

        return (

            f"District soil pH ({soil_ph:.2f}) "

            f"and expected seasonal temperature "

            f"({temperature:.2f} C) pass the "

            "available crop requirement checks. "

            "Farm-level suitability still "

            "requires verification."
        )

    if status == "pH Review Needed":

        return (

            f"District soil pH ({soil_ph:.2f}) "

            "requires review against crop "

            "requirements. Verify actual farm "

            "soil conditions before cultivation."
        )

    if status == "Temperature Review Needed":

        return (

            f"Expected seasonal temperature "

            f"({temperature:.2f} C) requires "

            "review against crop requirements. "

            "Actual future temperature may differ."
        )

    return (

        "Both soil pH and expected temperature "

        "require agronomic review."
    )


def classify_overall_evidence(row):

    training_records = int(

        row["Local_Training_Records"]
    )

    production_records = int(

        row["Production_Historical_Records"]
    )

    if (

        training_records == 0

        or production_records < 2

        or row["Production_Variability_Risk"]

        == "Insufficient Evidence"
    ):

        return "Insufficient Local Evidence"

    if (

        training_records < 5

        or production_records < 5
    ):

        return "Limited Local Evidence"

    return "Available Local Evidence"



def initialize_risk_service(models_dir=None):

    global price_risk_classified
    global production_risk_classified

    if models_dir is None:
        models_dir = (
            Path(__file__).resolve().parent.parent
            / "models"
        )

    models_dir = Path(models_dir)

    price_risk_classified = pd.read_csv(
        models_dir / "risk_price_classified.csv"
    )

    production_risk_classified = pd.read_csv(
        models_dir / "risk_production_classified.csv"
    )

    with open(
        models_dir / "risk_support_config.json",
        "r",
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    for name, value in settings.items():
        globals()[name] = value

    if len(price_risk_classified) != 17:
        raise ValueError(
            "Incorrect price risk reference count"
        )

    if len(production_risk_classified) != 850:
        raise ValueError(
            "Incorrect production risk reference count"
        )

    return {
        "status": "initialized",
        "price_risk_records": len(
            price_risk_classified
        ),
        "production_risk_records": len(
            production_risk_classified
        )
    }
