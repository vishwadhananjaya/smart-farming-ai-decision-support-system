from pathlib import Path

import numpy as np

import pandas as pd



cost_component_columns = ['Seed_Planting_Material_Cost_LKR_ha', 'Fertilizer_Cost_LKR_ha', 'Pesticide_Cost_LKR_ha', 'Labour_Cost_LKR_ha', 'Machinery_Cost_LKR_ha', 'Water_Cost_LKR_ha', 'Electricity_Cost_LKR_ha', 'Fuel_Cost_LKR_ha', 'Land_Rent_Cost_LKR_ha', 'Other_Cost_LKR_ha']



cultivation_cost_reference = None




def initialize_profitability_service(models_dir=None):

    global cultivation_cost_reference

    if models_dir is None:
        models_dir = (
            Path(__file__).resolve().parent.parent / "models"
        )

    models_dir = Path(models_dir)

    reference_path = (
        models_dir / "cultivation_cost_reference.csv"
    )

    cultivation_cost_reference = pd.read_csv(
        reference_path
    )

    if len(cultivation_cost_reference) != 850:
        raise ValueError(
            "Unexpected cultivation cost reference count"
        )

    required_columns = (
        ["District", "Crop", "Season", "Estimated_Cost_LKR_ha"]
        + cost_component_columns
    )

    missing = [
        column for column in required_columns
        if column not in cultivation_cost_reference.columns
    ]

    if missing:
        raise ValueError(
            f"Missing cultivation cost columns: {missing}"
        )

    if cultivation_cost_reference.duplicated(
        subset=["District", "Crop", "Season"]
    ).any():
        raise ValueError(
            "Duplicate district-crop-season cost records"
        )

    return {
        "status": "initialized",
        "cost_reference_records": len(
            cultivation_cost_reference
        )
    }


def estimate_cultivation_cost(
    district,
    crop,
    season,
    land_area_ha,
    custom_cost_per_ha=None
):

    # 1. Validate inputs

    if district not in (
        cultivation_cost_reference["District"]
        .unique()
    ):

        raise ValueError(
            f"Unsupported district: {district}"
        )

    if crop not in (
        cultivation_cost_reference["Crop"]
        .unique()
    ):

        raise ValueError(
            f"Unsupported crop: {crop}"
        )

    if season not in ["Maha", "Yala"]:

        raise ValueError(
            "Season must be Maha or Yala."
        )

    land_area_ha = float(land_area_ha)

    if (
        not np.isfinite(land_area_ha)
        or land_area_ha <= 0
    ):

        raise ValueError(
            "Land area must be greater than zero."
        )


    # 2. Retrieve the matching cost reference

    matching_cost = (
        cultivation_cost_reference[
            (
                cultivation_cost_reference[
                    "District"
                ] == district
            )
            &
            (
                cultivation_cost_reference[
                    "Crop"
                ] == crop
            )
            &
            (
                cultivation_cost_reference[
                    "Season"
                ] == season
            )
        ]
    )

    if len(matching_cost) != 1:

        raise ValueError(
            "A unique cultivation cost reference "
            "could not be found."
        )

    reference = matching_cost.iloc[0]


    # 3. Retrieve historical cost estimates

    latest_cost_per_ha = float(
        reference["Latest_Cost_LKR_ha"]
    )

    recent_median_per_ha = float(
        reference["Recent_Median_Cost_LKR_ha"]
    )

    historical_median_per_ha = float(
        reference["Historical_Median_Cost_LKR_ha"]
    )


    # 4. Select the cost estimation method

    if custom_cost_per_ha is not None:

        custom_cost_per_ha = float(
            custom_cost_per_ha
        )

        if (
            not np.isfinite(custom_cost_per_ha)
            or custom_cost_per_ha <= 0
        ):

            raise ValueError(
                "Custom cost per hectare must "
                "be greater than zero."
            )

        estimated_cost_per_ha = (
            custom_cost_per_ha
        )

        cost_method = (
            "Farmer-provided cost estimate"
        )

        cost_warning = (
            "Uses the farmer's supplied cost "
            "estimate. Verify that all relevant "
            "cultivation expenses are included."
        )

    else:

        estimated_cost_per_ha = (
            latest_cost_per_ha
        )

        cost_method = (
            "Latest matching historical season"
        )

        cost_warning = (
            "Historical cost reference from "
            f"{reference['Cost_Reference_Season_Year']}. "
            "Actual current cultivation costs "
            "may differ. Source provenance "
            "requires verification."
        )


    # 5. Calculate total cultivation cost

    total_cultivation_cost = (
        estimated_cost_per_ha
        * land_area_ha
    )


    # 6. Calculate historical cost breakdown

    historical_cost_breakdown = {}

    for column in cost_component_columns:

        historical_cost_breakdown[column] = (
            round(
                float(reference[column])
                * land_area_ha,
                2
            )
        )


    # 7. Return the final cost information

    result = {

        "District": district,

        "Crop": crop,

        "Season": season,

        "Land_Area_ha": land_area_ha,

        "Cost_Reference_Season_Year": str(
            reference[
                "Cost_Reference_Season_Year"
            ]
        ),

        "Historical_Cost_Records": int(
            reference[
                "Historical_Cost_Records"
            ]
        ),

        "Latest_Cost_LKR_ha":
            latest_cost_per_ha,

        "Recent_Median_Cost_LKR_ha":
            recent_median_per_ha,

        "Historical_Median_Cost_LKR_ha":
            historical_median_per_ha,

        "Estimated_Cost_LKR_ha":
            round(estimated_cost_per_ha, 2),

        "Total_Cultivation_Cost_LKR":
            round(total_cultivation_cost, 2),

        "Cost_Estimation_Method":
            cost_method,

        "Custom_Cost_Used":
            custom_cost_per_ha is not None,

        "Cost_Warning":
            cost_warning,

        "Historical_Cost_Breakdown_LKR":
            historical_cost_breakdown
    }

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


def assess_crop_profitability(
    crop_yield_assessment,
    district,
    season,
    land_area_ha,
    budget_lkr,
    selling_month,
    custom_costs=None
):

    # 1. Validate farmer inputs

    land_area_ha = float(land_area_ha)

    budget_lkr = float(budget_lkr)

    if (
        not np.isfinite(land_area_ha)
        or land_area_ha <= 0
    ):

        raise ValueError(
            "Land area must be greater than zero."
        )

    if (
        not np.isfinite(budget_lkr)
        or budget_lkr <= 0
    ):

        raise ValueError(
            "Budget must be greater than zero."
        )

    if season not in ["Maha", "Yala"]:

        raise ValueError(
            "Season must be Maha or Yala."
        )

    if custom_costs is None:

        custom_costs = {}


    # 2. Validate the yield assessment

    yield_data = crop_yield_assessment.copy()

    required_columns = [
        "Crop",
        "District",
        "Season",
        "Predicted_Yield_kg_ha"
    ]

    missing_columns = [

        column

        for column in required_columns

        if column not in yield_data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing yield columns: {missing_columns}"
        )

    if yield_data.empty:

        raise ValueError(
            "Crop yield assessment is empty."
        )

    if set(yield_data["District"]) != {district}:

        raise ValueError(
            "Yield assessment district does not "
            "match the farmer's district."
        )

    if set(yield_data["Season"]) != {season}:

        raise ValueError(
            "Yield assessment season does not "
            "match the farmer's season."
        )

    if yield_data["Crop"].duplicated().any():

        raise ValueError(
            "Duplicate crops in yield assessment."
        )

    if not set(yield_data["Crop"]).issubset(
        service_crop_model_map
    ):

        raise ValueError(
            "Unsupported crops in yield assessment."
        )

    unknown_custom_crops = (

        set(custom_costs)

        -

        set(yield_data["Crop"])
    )

    if unknown_custom_crops:

        raise ValueError(
            f"Unknown custom cost crops: "
            f"{unknown_custom_crops}"
        )


    # 3. Assess profitability for each crop

    results = []

    for _, crop_row in yield_data.iterrows():

        crop = crop_row["Crop"]

        predicted_yield = float(
            crop_row["Predicted_Yield_kg_ha"]
        )


        # Retrieve price forecast

        price_result = forecast_crop_price(

            crop=crop,

            selling_month=selling_month
        )

        predicted_price = (

            price_result[
                "Predicted_Price_LKR_per_kg"
            ]
        )


        # Retrieve cultivation costs

        cost_result = estimate_cultivation_cost(

            district=district,

            crop=crop,

            season=season,

            land_area_ha=land_area_ha,

            custom_cost_per_ha=custom_costs.get(
                crop
            )
        )

        estimated_cost = (

            cost_result[
                "Estimated_Cost_LKR_ha"
            ]
        )


        # Calculate expected financial performance

        financial_result = calculate_profitability(

            predicted_yield_kg_ha=
                predicted_yield,

            predicted_price_lkr_kg=
                predicted_price,

            cost_per_ha_lkr=
                estimated_cost,

            land_area_ha=land_area_ha
        )


        # 4. Preserve crop assessment information

        result = crop_row.to_dict()

        result.update(financial_result)

        result["Selling_Month"] = (

            price_result["Selling_Month"]
        )

        result["Forecast_Origin"] = (

            price_result["Forecast_Origin"]
        )

        result["Forecast_Horizon"] = (

            price_result["Forecast_Horizon"]
        )

        result["Selected_Model"] = (

            price_result["Selected_Model"]
        )

        result["Price_Type"] = (

            price_result["Price_Type"]
        )


        # 5. Add cost reference information

        result["Cost_Reference_Season_Year"] = (

            cost_result[
                "Cost_Reference_Season_Year"
            ]
        )

        result["Cost_Estimation_Method"] = (

            cost_result[
                "Cost_Estimation_Method"
            ]
        )

        result["Custom_Cost_Used"] = (

            cost_result["Custom_Cost_Used"]
        )

        result["Cost_Warning"] = (

            cost_result["Cost_Warning"]
        )


        # 6. Check budget constraints

        result["Budget_LKR"] = budget_lkr

        result["Within_Budget"] = (

            result[
                "Total_Cultivation_Cost_LKR"
            ]

            <= budget_lkr
        )

        result["Remaining_Budget_LKR"] = round(

            budget_lkr

            -

            result[
                "Total_Cultivation_Cost_LKR"
            ],

            2
        )

        result["Positive_Expected_Profit"] = (

            result["Expected_Profit_LKR"] > 0
        )

        result["Financially_Feasible"] = (

            result["Within_Budget"]

            and

            result["Positive_Expected_Profit"]
        )


        # 7. Calculate price uncertainty scenarios

        scenario_prices = {

            "Lower_Price":

                price_result[
                    "Lower_Price_LKR_per_kg"
                ],

            "Upper_Price":

                price_result[
                    "Upper_Price_LKR_per_kg"
                ],

            "Seasonal_Benchmark":

                price_result[
                    "Seasonal_Benchmark_LKR_per_kg"
                ]
        }

        for scenario, scenario_price in (
            scenario_prices.items()
        ):

            result[
                f"{scenario}_LKR_per_kg"
            ] = scenario_price

            if scenario_price is None:

                result[
                    f"{scenario}_Profit_LKR"
                ] = None

                continue

            scenario_result = (

                calculate_profitability(

                    predicted_yield_kg_ha=
                        predicted_yield,

                    predicted_price_lkr_kg=
                        scenario_price,

                    cost_per_ha_lkr=
                        estimated_cost,

                    land_area_ha=land_area_ha
                )
            )

            result[
                f"{scenario}_Profit_LKR"
            ] = scenario_result[
                "Expected_Profit_LKR"
            ]


        # 8. Add forecasting reliability information

        result[
            "Historical_Interval_Coverage_pct"
        ] = price_result[
            "Historical_Interval_Coverage_pct"
        ]

        result["Rolling_Test_MAE"] = (

            price_result["Rolling_Test_MAE"]
        )

        result["Rolling_Test_MAPE_pct"] = (

            price_result[
                "Rolling_Test_MAPE_pct"
            ]
        )

        result["Price_Reliability_Warning"] = (

            price_result[
                "Reliability_Warning"
            ]
        )

        result["Interval_Status"] = (

            price_result["Interval_Status"]
        )

        result["Data_Freshness_Warning"] = (

            price_result[
                "Data_Freshness_Warning"
            ]
        )


        # 9. Calculate model disagreement

        result[
            "Price_Model_Disagreement_pct"
        ] = round(

            abs(

                predicted_price

                -

                scenario_prices[
                    "Seasonal_Benchmark"
                ]
            )

            / predicted_price

            * 100,

            2
        )

        result["Assessment_Status"] = (

            "Historical financial demonstration only"
        )

        result["Assessment_Warning"] = (

            "This is a financial assessment, "
            "not a final planting recommendation. "
            "Verify crop duration, planting dates, "
            "selling month, actual costs and "
            "agronomic suitability. "
            "Wholesale price is a selling-price proxy."
        )

        results.append(result)


    # 10. Return the complete assessment

    return (

        pd.DataFrame(results)

        .sort_values(

            "Expected_Profit_LKR",

            ascending=False
        )

        .reset_index(drop=True)
    )

