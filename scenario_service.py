from pathlib import Path

import json

import numpy as np

import pandas as pd

from backend import profitability_service

from backend import risk_service



def adjust_cultivation_expenses(
    base_assessment,
    expense_changes=None
):

    if expense_changes is None:
        expense_changes = {}

    # Retrieve original cost reference

    district = base_assessment["District"]
    crop = base_assessment["Crop"]
    season = base_assessment["Season"]

    matching_cost = cultivation_cost_reference.loc[

        (cultivation_cost_reference["District"] == district)

        &

        (cultivation_cost_reference["Crop"] == crop)

        &

        (cultivation_cost_reference["Season"] == season)
    ]

    if len(matching_cost) != 1:

        raise ValueError(
            "A unique cultivation cost reference "
            "could not be found."
        )

    reference = matching_cost.iloc[0]

    base_cost = float(
        base_assessment["Estimated_Cost_LKR_ha"]
    )


    # Historical breakdown must match the base cost.
    # Custom totals cannot automatically be split
    # into historical expense components.

    if base_assessment.get("Custom_Cost_Used", False):

        raise ValueError(
            "Individual expense adjustments require "
            "an itemized cost breakdown. A custom "
            "total cost alone is insufficient."
        )

    historical_total = float(
        reference["Estimated_Cost_LKR_ha"]
    )

    if not np.isclose(
        base_cost,
        historical_total,
        atol=0.02,
        rtol=0
    ):

        raise ValueError(
            "Base cost does not match the "
            "historical itemized reference."
        )


    # Validate requested expense names

    unknown_components = (

        set(expense_changes)

        -

        set(cost_component_columns)
    )

    if unknown_components:

        raise ValueError(
            f"Unknown expenses: {unknown_components}"
        )


    # Adjust each expense independently

    expense_results = []

    for component in cost_component_columns:

        original_cost = float(
            reference[component]
        )

        change_pct = float(
            expense_changes.get(component, 0)
        )

        if not np.isfinite(change_pct):

            raise ValueError(
                "Expense change must be finite."
            )

        if change_pct < -100:

            raise ValueError(
                "An expense cannot decrease "
                "by more than 100%."
            )

        adjusted_cost = (

            original_cost
            * (1 + change_pct / 100)
        )

        expense_results.append({

            "Expense": component,

            "Original_Cost_LKR_ha": original_cost,

            "Change_pct": change_pct,

            "Adjusted_Cost_LKR_ha": adjusted_cost,

            "Cost_Difference_LKR_ha": (

                adjusted_cost - original_cost
            )
        })

    expense_df = pd.DataFrame(
        expense_results
    )

    original_total = expense_df[
        "Original_Cost_LKR_ha"
    ].sum()

    adjusted_total = expense_df[
        "Adjusted_Cost_LKR_ha"
    ].sum()

    assert np.isclose(
        original_total,
        base_cost,
        atol=0.02,
        rtol=0
    )

    if not np.isfinite(adjusted_total) or adjusted_total <= 0:

        raise ValueError(
            "Adjusted total cost must be positive "
            "and finite."
        )

    return {

        "Original_Cost_LKR_ha": original_total,

        "Adjusted_Cost_LKR_ha": adjusted_total,

        "Total_Cost_Change_LKR_ha": (

            adjusted_total - original_total
        ),

        "Expense_Breakdown": expense_df
    }


def calculate_scenario_finances(
    yield_kg_ha,
    price_lkr_kg,
    cost_per_ha_lkr,
    land_area_ha
):

    yield_kg_ha = float(yield_kg_ha)
    price_lkr_kg = float(price_lkr_kg)
    cost_per_ha_lkr = float(cost_per_ha_lkr)
    land_area_ha = float(land_area_ha)

    values = [

        yield_kg_ha,
        price_lkr_kg,
        cost_per_ha_lkr,
        land_area_ha
    ]

    if not np.isfinite(values).all():

        raise ValueError(
            "Financial inputs must be finite."
        )

    if yield_kg_ha < 0 or price_lkr_kg < 0:

        raise ValueError(
            "Yield and price cannot be negative."
        )

    if cost_per_ha_lkr <= 0 or land_area_ha <= 0:

        raise ValueError(
            "Cost and land area must be positive."
        )


    production = yield_kg_ha * land_area_ha

    revenue = production * price_lkr_kg

    cost = cost_per_ha_lkr * land_area_ha

    profit = revenue - cost

    roi = (profit / cost) * 100


    # Avoid division by zero during crop failure

    break_even_price = (

        cost / production

        if production > 0

        else None
    )

    break_even_production = (

        cost / price_lkr_kg

        if price_lkr_kg > 0

        else None
    )


    if not np.isfinite(
        [production, revenue, cost, profit, roi]
    ).all():

        raise ValueError(
            "Scenario calculation exceeds "
            "valid numerical limits."
        )


    return {

        "Production_kg": production,

        "Revenue_LKR": revenue,

        "Total_Cost_LKR": cost,

        "Profit_LKR": profit,

        "ROI_pct": roi,

        "Break_Even_Price_LKR_per_kg":
            break_even_price,

        "Break_Even_Production_kg":
            break_even_production
    }


def simulate_crop_scenario(
    base_assessment,
    price_change_pct=0,
    yield_change_pct=0,
    cost_change_pct=0,
    new_land_area_ha=None,
    new_budget_lkr=None
):

    # 1. Retrieve original farming information

    base_yield = float(
        base_assessment["Predicted_Yield_kg_ha"]
    )

    base_price = float(
        base_assessment["Predicted_Price_LKR_per_kg"]
    )

    base_cost = float(
        base_assessment["Estimated_Cost_LKR_ha"]
    )

    original_area = float(
        base_assessment["Land_Area_ha"]
    )

    original_budget = float(
        base_assessment["Budget_LKR"]
    )


    # 2. Validate percentage changes

    adjustments = {

        "Price change": price_change_pct,

        "Yield change": yield_change_pct,

        "Cost change": cost_change_pct
    }

    for name, value in adjustments.items():

        value = float(value)

        if not np.isfinite(value):

            raise ValueError(
                f"{name} must be finite."
            )

        if value <= -100:

            raise ValueError(
                f"{name} must be greater than -100%."
            )

    price_change_pct = float(price_change_pct)

    yield_change_pct = float(yield_change_pct)

    cost_change_pct = float(cost_change_pct)


    # 3. Select land area and budget

    if new_land_area_ha is None:

        scenario_area = original_area

    else:

        scenario_area = float(new_land_area_ha)


    if new_budget_lkr is None:

        scenario_budget = original_budget

    else:

        scenario_budget = float(new_budget_lkr)


    if (
        not np.isfinite(scenario_area)
        or scenario_area <= 0
    ):

        raise ValueError(
            "Land area must be greater than zero."
        )

    if (
        not np.isfinite(scenario_budget)
        or scenario_budget <= 0
    ):

        raise ValueError(
            "Budget must be greater than zero."
        )


    # 4. Calculate adjusted values

    scenario_yield = (

        base_yield
        * (1 + yield_change_pct / 100)
    )

    scenario_price = (

        base_price
        * (1 + price_change_pct / 100)
    )

    scenario_cost_per_ha = (

        base_cost
        * (1 + cost_change_pct / 100)
    )


    # 5. Calculate original financial results
    # using the same input precision

    original_financial = calculate_profitability(

        predicted_yield_kg_ha=base_yield,

        predicted_price_lkr_kg=base_price,

        cost_per_ha_lkr=base_cost,

        land_area_ha=original_area
    )


    # 6. Calculate scenario financial results

    scenario_financial = calculate_profitability(

        predicted_yield_kg_ha=scenario_yield,

        predicted_price_lkr_kg=scenario_price,

        cost_per_ha_lkr=scenario_cost_per_ha,

        land_area_ha=scenario_area
    )


    # 7. Calculate changes in profit and ROI

    original_profit = original_financial[
        "Expected_Profit_LKR"
    ]

    scenario_profit = scenario_financial[
        "Expected_Profit_LKR"
    ]

    profit_change = (

        scenario_profit - original_profit
    )

    roi_change = (

        scenario_financial["ROI_pct"]

        -

        original_financial["ROI_pct"]
    )


    # 8. Calculate budget feasibility

    scenario_total_cost = scenario_financial[
        "Total_Cultivation_Cost_LKR"
    ]

    within_budget = (

        scenario_total_cost <= scenario_budget
    )

    remaining_budget = (

        scenario_budget - scenario_total_cost
    )


    # 9. Determine scenario outcome

    if scenario_profit <= 0:

        scenario_status = (
            "No positive expected profit"
        )

    elif not within_budget:

        scenario_status = (
            "Profitable but exceeds budget"
        )

    else:

        scenario_status = (
            "Financially feasible"
        )


    # 10. Return complete scenario results

    return {

        "Crop":
            base_assessment["Crop"],

        "District":
            base_assessment["District"],

        "Season":
            base_assessment["Season"],

        "Selling_Month":
            base_assessment["Selling_Month"],

        "Price_Change_pct":
            price_change_pct,

        "Yield_Change_pct":
            yield_change_pct,

        "Cost_Change_pct":
            cost_change_pct,

        "Original_Land_Area_ha":
            original_area,

        "Scenario_Land_Area_ha":
            scenario_area,

        "Original_Budget_LKR":
            original_budget,

        "Scenario_Budget_LKR":
            scenario_budget,

        "Original_Yield_kg_ha":
            base_yield,

        "Scenario_Yield_kg_ha":
            round(scenario_yield, 2),

        "Original_Price_LKR_per_kg":
            base_price,

        "Scenario_Price_LKR_per_kg":
            round(scenario_price, 2),

        "Scenario_Cost_LKR_ha":
            round(scenario_cost_per_ha, 2),

        "Scenario_Production_kg":
            scenario_financial[
                "Expected_Production_kg"
            ],

        "Scenario_Revenue_LKR":
            scenario_financial[
                "Expected_Revenue_LKR"
            ],

        "Scenario_Total_Cost_LKR":
            scenario_total_cost,

        "Original_Profit_LKR":
            original_profit,

        "Scenario_Profit_LKR":
            scenario_profit,

        "Profit_Change_LKR":
            round(profit_change, 2),

        "Original_ROI_pct":
            original_financial["ROI_pct"],

        "Scenario_ROI_pct":
            scenario_financial["ROI_pct"],

        "ROI_Change_Percentage_Points":
            round(roi_change, 2),

        "Scenario_Break_Even_Price":
            scenario_financial[
                "Break_Even_Price_LKR_per_kg"
            ],

        "Scenario_Break_Even_Production_kg":
            scenario_financial[
                "Break_Even_Production_kg"
            ],

        "Scenario_Within_Budget":
            within_budget,

        "Scenario_Remaining_Budget_LKR":
            round(remaining_budget, 2),

        "Scenario_Financial_Status":
            scenario_status,

        "Original_Overall_Risk":
            base_assessment["Overall_Risk"],

        "Scenario_Warning":

            "Illustrative what-if calculation, "
            "not a new AI forecast or guaranteed "
            "financial outcome. Original risk "
            "classification is not recalculated "
            "in this step."
    }


def simulate_all_crop_scenarios(
    base_assessment,
    price_change_pct=0,
    yield_change_pct=0,
    cost_change_pct=0,
    new_land_area_ha=None,
    new_budget_lkr=None
):

    if base_assessment.empty:
        raise ValueError(
            "Base crop assessment is empty."
        )

    if base_assessment["Crop"].duplicated().any():
        raise ValueError(
            "Duplicate crops in base assessment."
        )

    results = []

    # Apply the scenario to every crop

    for _, crop_row in base_assessment.iterrows():

        result = simulate_crop_scenario(

            base_assessment=crop_row,

            price_change_pct=price_change_pct,

            yield_change_pct=yield_change_pct,

            cost_change_pct=cost_change_pct,

            new_land_area_ha=new_land_area_ha,

            new_budget_lkr=new_budget_lkr
        )

        # Preserve original assessment information

        result["Original_Evidence_Status"] = (
            crop_row["Overall_Evidence_Status"]
        )

        result["Original_Agronomic_Concern"] = (
            crop_row["Agronomic_Concern_Level"]
        )

        result["Original_Financial_Risk"] = (
            crop_row["Financial_Risk"]
        )

        # Check scenario financial feasibility

        result["Scenario_Financially_Feasible"] = (

            result["Scenario_Within_Budget"]

            and

            result["Scenario_Profit_LKR"] > 0
        )

        results.append(result)

    # Create complete scenario comparison

    scenario_df = pd.DataFrame(results)

    scenario_df = scenario_df.sort_values(

        "Scenario_Profit_LKR",

        ascending=False

    ).reset_index(drop=True)

    # Rank only financially feasible crops

    scenario_df["Scenario_Financial_Rank"] = (

        pd.Series(

            pd.NA,

            index=scenario_df.index,

            dtype="Int64"
        )
    )

    feasible_mask = (
        scenario_df[
            "Scenario_Financially_Feasible"
        ]
    )

    scenario_df.loc[

        feasible_mask,

        "Scenario_Financial_Rank"

    ] = range(

        1,

        int(feasible_mask.sum()) + 1
    )

    return scenario_df


def simulate_advanced_crop_scenario(
    base_assessment,
    price_change_pct=0,
    yield_change_pct=0,
    cost_change_pct=0,
    expense_changes=None,
    new_land_area_ha=None,
    new_budget_lkr=None
):

    # 1. Validate percentage adjustments

    price_change_pct = float(price_change_pct)
    yield_change_pct = float(yield_change_pct)
    cost_change_pct = float(cost_change_pct)

    changes = [

        price_change_pct,

        yield_change_pct,

        cost_change_pct
    ]

    if not np.isfinite(changes).all():

        raise ValueError(
            "Percentage changes must be finite."
        )

    if price_change_pct < -100:

        raise ValueError(
            "Price change cannot be below -100%."
        )

    if yield_change_pct < -100:

        raise ValueError(
            "Yield change cannot be below -100%."
        )

    if cost_change_pct <= -100:

        raise ValueError(
            "Total cost change must exceed -100%."
        )


    # 2. Select land area and budget

    area = float(

        base_assessment["Land_Area_ha"]

        if new_land_area_ha is None

        else new_land_area_ha
    )

    budget = float(

        base_assessment["Budget_LKR"]

        if new_budget_lkr is None

        else new_budget_lkr
    )

    if not np.isfinite(area) or area <= 0:

        raise ValueError(
            "Land area must be positive."
        )

    if not np.isfinite(budget) or budget <= 0:

        raise ValueError(
            "Budget must be positive."
        )


    # 3. Adjust individual expenses

    base_cost = float(
        base_assessment["Estimated_Cost_LKR_ha"]
    )

    expense_breakdown = None

    if expense_changes:

        # Prevent accidental double counting

        if cost_change_pct != 0:

            raise ValueError(
                "Use either individual expense changes "
                "or a total cost percentage change."
            )

        expense_result = adjust_cultivation_expenses(

            base_assessment,

            expense_changes
        )

        adjusted_cost = expense_result[
            "Adjusted_Cost_LKR_ha"
        ]

        expense_breakdown = expense_result[
            "Expense_Breakdown"
        ]

    else:

        adjusted_cost = (

            base_cost
            * (1 + cost_change_pct / 100)
        )


    # 4. Adjust yield and selling price

    adjusted_yield = (

        float(
            base_assessment[
                "Predicted_Yield_kg_ha"
            ]
        )

        * (1 + yield_change_pct / 100)
    )

    adjusted_price = (

        float(
            base_assessment[
                "Predicted_Price_LKR_per_kg"
            ]
        )

        * (1 + price_change_pct / 100)
    )


    # 5. Calculate scenario financial performance

    scenario = calculate_scenario_finances(

        adjusted_yield,

        adjusted_price,

        adjusted_cost,

        area
    )


    # Calculate a consistent original baseline

    original = calculate_scenario_finances(

        base_assessment["Predicted_Yield_kg_ha"],

        base_assessment["Predicted_Price_LKR_per_kg"],

        base_cost,

        base_assessment["Land_Area_ha"]
    )


    # 6. Recalculate downside financial risk
    # using the changed scenario as the new baseline

    stressed_yield = adjusted_yield * (

        1 - financial_risk_settings[
            "Yield_Decrease_pct"
        ] / 100
    )

    stressed_price = adjusted_price * (

        1 - financial_risk_settings[
            "Price_Decrease_pct"
        ] / 100
    )

    stressed_cost = adjusted_cost * (

        1 + financial_risk_settings[
            "Cost_Increase_pct"
        ] / 100
    )

    stress = calculate_scenario_finances(

        stressed_yield,

        stressed_price,

        stressed_cost,

        area
    )


    scenario_financial_risk = classify_financial_risk(

        base_profit=scenario["Profit_LKR"],

        stressed_profit=stress["Profit_LKR"],

        stressed_roi=stress["ROI_pct"],

        stressed_cost=stress["Total_Cost_LKR"],

        budget=budget
    )


    # 7. Recalculate the combined advisory risk
    # Update financial risk only.
    # Historical risk indicators remain unchanged.

    updated_risk_row = dict(base_assessment)

    updated_risk_row["Financial_Risk"] = (
        scenario_financial_risk
    )

    scenario_overall_risk = classify_overall_risk(

        updated_risk_row
    )


    # 8. Calculate affordability

    within_budget = (

        scenario["Total_Cost_LKR"] <= budget
    )

    feasible = (

        within_budget

        and scenario["Profit_LKR"] > 0
    )


    # 9. Return scenario result

    return {

        "Crop": base_assessment["Crop"],

        "District": base_assessment["District"],

        "Season": base_assessment["Season"],

        "Selling_Month": base_assessment["Selling_Month"],

        "Scenario_Land_Area_ha": area,

        "Scenario_Budget_LKR": budget,

        "Price_Change_pct": price_change_pct,

        "Yield_Change_pct": yield_change_pct,

        "Scenario_Yield_kg_ha": round(
            adjusted_yield, 2
        ),

        "Scenario_Price_LKR_per_kg": round(
            adjusted_price, 2
        ),

        "Scenario_Cost_LKR_ha": round(
            adjusted_cost, 2
        ),

        "Scenario_Production_kg": round(
            scenario["Production_kg"], 2
        ),

        "Scenario_Revenue_LKR": round(
            scenario["Revenue_LKR"], 2
        ),

        "Scenario_Total_Cost_LKR": round(
            scenario["Total_Cost_LKR"], 2
        ),

        "Original_Profit_LKR": round(
            original["Profit_LKR"], 2
        ),

        "Scenario_Profit_LKR": round(
            scenario["Profit_LKR"], 2
        ),

        "Profit_Change_LKR": round(
            scenario["Profit_LKR"]
            - original["Profit_LKR"],
            2
        ),

        "Scenario_ROI_pct": round(
            scenario["ROI_pct"], 2
        ),

        "Scenario_Break_Even_Price": (

            round(
                scenario[
                    "Break_Even_Price_LKR_per_kg"
                ], 2
            )

            if scenario[
                "Break_Even_Price_LKR_per_kg"
            ] is not None

            else None
        ),

        "Scenario_Within_Budget": within_budget,

        "Scenario_Financially_Feasible": feasible,

        "Scenario_Remaining_Budget_LKR": round(
            budget - scenario["Total_Cost_LKR"],
            2
        ),

        "Additional_Stress_Profit_LKR": round(
            stress["Profit_LKR"], 2
        ),

        "Additional_Stress_ROI_pct": round(
            stress["ROI_pct"], 2
        ),

        "Original_Financial_Risk":
            base_assessment["Financial_Risk"],

        "Scenario_Financial_Risk":
            scenario_financial_risk,

        "Original_Overall_Risk":
            base_assessment["Overall_Risk"],

        "Scenario_Overall_Risk":
            scenario_overall_risk,

        "Complete_Crop_Loss":
            adjusted_yield == 0,

        "Expense_Breakdown":
            expense_breakdown,

        "Scenario_Warning":

            "Conditional what-if assessment, not a new "
            "AI prediction. Financial risk has been "
            "recalculated with an additional downside "
            "stress test. Historical variability, "
            "agronomic and forecast concern indicators "
            "remain unchanged."
    }


def run_scenario_assessment(
    base_assessment,
    scenario_name="Custom Scenario",
    selected_crops=None,
    price_change_pct=0,
    yield_change_pct=0,
    cost_change_pct=0,
    expense_changes=None,
    new_land_area_ha=None,
    new_budget_lkr=None
):

    # 1. Validate the supplied assessment

    assessment = base_assessment.copy()

    if assessment.empty:

        raise ValueError(
            "Base assessment is empty."
        )

    if assessment.duplicated(
        subset=["Crop"]
    ).any():

        raise ValueError(
            "Duplicate crops in base assessment."
        )

    # A scenario compares alternative crops
    # for the same farming situation

    for column in [

        "District",

        "Season",

        "Selling_Month",

        "Land_Area_ha",

        "Budget_LKR"
    ]:

        if assessment[column].nunique(
            dropna=False
        ) != 1:

            raise ValueError(
                f"Scenario requires one shared {column}."
            )


    # 2. Select crops

    if selected_crops is not None:

        if isinstance(selected_crops, str):

            selected_crops = [selected_crops]

        unknown_crops = (

            set(selected_crops)

            -

            set(assessment["Crop"])
        )

        if unknown_crops:

            raise ValueError(
                f"Unsupported selected crops: "
                f"{unknown_crops}"
            )

        assessment = assessment.loc[

            assessment["Crop"].isin(
                selected_crops
            )
        ].copy()

    if assessment.empty:

        raise ValueError(
            "No crops selected for simulation."
        )


    # 3. Run advanced scenarios

    results = []

    expense_details = []

    for _, crop_row in assessment.iterrows():

        result = simulate_advanced_crop_scenario(

            base_assessment=crop_row,

            price_change_pct=price_change_pct,

            yield_change_pct=yield_change_pct,

            cost_change_pct=cost_change_pct,

            expense_changes=expense_changes,

            new_land_area_ha=new_land_area_ha,

            new_budget_lkr=new_budget_lkr
        )


        # 4. Preserve scenario information

        result["Scenario"] = scenario_name

        result["Original_Evidence_Status"] = (

            crop_row["Overall_Evidence_Status"]
        )

        result["Original_Agronomic_Concern"] = (

            crop_row["Agronomic_Concern_Level"]
        )

        result["Original_Price_Volatility_Risk"] = (

            crop_row["Price_Volatility_Risk"]
        )

        result["Original_Production_Risk"] = (

            crop_row["Production_Variability_Risk"]
        )

        result["Original_Price_Forecast_Concern"] = (

            crop_row["Price_Forecast_Concern"]
        )

        result["Total_Cost_Change_pct"] = float(
            cost_change_pct
        )

        result["Expense_Changes_JSON"] = json.dumps(

            expense_changes or {},

            sort_keys=True
        )


        # 5. Keep expense breakdown separately

        breakdown = result.pop(

            "Expense_Breakdown",

            None
        )

        if breakdown is not None:

            breakdown = breakdown.copy()

            breakdown["Crop"] = crop_row["Crop"]

            breakdown["Scenario"] = scenario_name

            breakdown["District"] = crop_row["District"]

            breakdown["Season"] = crop_row["Season"]

            breakdown["Land_Area_ha"] = result[
                "Scenario_Land_Area_ha"
            ]

            breakdown["Adjusted_Total_Expense_LKR"] = (

                breakdown["Adjusted_Cost_LKR_ha"]

                *

                result["Scenario_Land_Area_ha"]
            )

            expense_details.append(
                breakdown
            )

        results.append(result)


    # 6. Create scenario results table

    scenario_df = pd.DataFrame(results)

    scenario_df = scenario_df.sort_values(

        ["Scenario_Profit_LKR", "Crop"],

        ascending=[False, True]

    ).reset_index(drop=True)


    # 7. Assign financial rankings

    scenario_df["Scenario_Financial_Rank"] = (

        pd.Series(

            pd.NA,

            index=scenario_df.index,

            dtype="Int64"
        )
    )

    feasible_mask = scenario_df[
        "Scenario_Financially_Feasible"
    ]

    scenario_df.loc[

        feasible_mask,

        "Scenario_Financial_Rank"

    ] = range(

        1,

        int(feasible_mask.sum()) + 1
    )


    # 8. Create scenario summary

    feasible_crops = scenario_df.loc[
        feasible_mask
    ]

    top_crop = (

        feasible_crops.iloc[0]

        if not feasible_crops.empty

        else None
    )

    summary = {

        "Scenario": scenario_name,

        "Crops_Assessed": len(scenario_df),

        "Within_Budget": int(

            scenario_df[
                "Scenario_Within_Budget"
            ].sum()
        ),

        "Financially_Feasible_Crops": len(
            feasible_crops
        ),

        "High_Financial_Risk_Crops": int(

            (
                scenario_df[
                    "Scenario_Financial_Risk"
                ] == "High"
            ).sum()
        ),

        "Highest_Profit_Feasible_Crop": (

            top_crop["Crop"]

            if top_crop is not None

            else None
        ),

        "Highest_Feasible_Profit_LKR": (

            float(
                top_crop["Scenario_Profit_LKR"]
            )

            if top_crop is not None

            else None
        ),

        "Top_Crop_Scenario_Overall_Risk": (

            top_crop["Scenario_Overall_Risk"]

            if top_crop is not None

            else None
        ),

        "Ranking_Method":

            "Expected scenario profit among "
            "financially feasible crops",

        "Assessment_Status":

            "Historical what-if demonstration"
    }


    # 9. Prepare itemized expense results

    if expense_details:

        expense_df = pd.concat(

            expense_details,

            ignore_index=True
        )

    else:

        expense_df = pd.DataFrame()


    # 10. Return complete scenario assessment

    return {

        "Summary": summary,

        "Crop_Results": scenario_df,

        "Expense_Details": expense_df
    }



def initialize_scenario_service(models_dir=None):

    global cultivation_cost_reference
    global cost_component_columns
    global financial_risk_settings
    global classify_financial_risk
    global classify_overall_risk
    global calculate_profitability

    if models_dir is None:
        models_dir = (
            Path(__file__).resolve().parent.parent
            / "models"
        )

    models_dir = Path(models_dir)

    profitability_service.initialize_profitability_service(
        models_dir
    )

    risk_service.initialize_risk_service(
        models_dir
    )

    cultivation_cost_reference = (
        profitability_service.cultivation_cost_reference
    )

    cost_component_columns = (
        profitability_service.cost_component_columns
    )

    financial_risk_settings = (
        risk_service.financial_risk_settings
    )

    classify_financial_risk = (
        risk_service.classify_financial_risk
    )

    classify_overall_risk = (
        risk_service.classify_overall_risk
    )

    calculate_profitability = (
        profitability_service.calculate_profitability
    )

    return {
        "status": "initialized",
        "cultivation_cost_records": len(
            cultivation_cost_reference
        ),
        "cost_components": len(cost_component_columns),
        "scenario_functions": 6
    }

