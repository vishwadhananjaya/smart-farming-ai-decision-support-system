from pathlib import Path

import json

import joblib

import numpy as np

import pandas as pd



def get_local_evidence_level(records):

    if records == 0:

        return "No Local Evidence"

    if records < 3:

        return "Limited"

    if records < 5:

        return "Moderate"

    return "Available"


def get_service_soil_ph(soil_row):

    if service_ph_method == (

        "Mean of soil pH features"
    ):

        return float(

            soil_row[
                soil_ph_features
            ].mean()
        )

    return float(
        soil_row[service_ph_method]
    )


def assess_candidate_crop_yields(
    district,
    season,
    selected_crops=None
):

    # 1. Generate the model inputs

    inputs = generate_candidate_inputs(

        district=district,

        season=season,

        selected_crops=selected_crops
    )


    # 2. Predict yield using our existing RF model

    predictions = loaded_rf_model.predict(
        inputs
    )

    if not np.isfinite(predictions).all():

        raise ValueError(

            "Yield model returned invalid predictions."
        )

    if (predictions <= 0).any():

        raise ValueError(

            "Yield model returned non-positive "
            "candidate predictions."
        )


    assessment = inputs[
        ["District", "Crop", "Season"]
    ].copy()

    assessment["Predicted_Yield_kg_ha"] = (
        predictions
    )


    # 3. Attach local historical evidence

    assessment = assessment.merge(

        service_local_evidence,

        on=["District", "Crop", "Season"],

        how="left",

        validate="one_to_one"
    )


    assessment["Local_Training_Records"] = (

        assessment[
            "Local_Training_Records"
        ]

        .fillna(0)

        .astype(int)
    )


    assessment["Local_Evidence_Level"] = (

        assessment[
            "Local_Training_Records"
        ].apply(
            get_local_evidence_level
        )
    )


    assessment["Evidence_Note"] = (

        assessment[
            "Local_Training_Records"
        ].apply(

            lambda records:

                "No matching local training records; "
                "prediction relies on other observations."

                if records == 0

                else

                f"Prediction supported by {records} "
                "matching local training observations."
        )
    )


    # 4. Retrieve crop growing requirements

    assessment = assessment.merge(

        service_crop_requirements[
            required_requirement_columns
        ],

        on="Crop",

        how="left",

        validate="many_to_one"
    )


    # 5. Retrieve soil pH and expected temperature

    district_soil = service_soil_reference.loc[

        service_soil_reference["District"]
        == district

    ].iloc[0]


    assessment["District_Soil_pH"] = (

        get_service_soil_ph(district_soil)
    )


    assessment["Expected_Temperature_C"] = (

        float(
            inputs["Expected_Temp_Mean_C"].iloc[0]
        )
    )


    # 6. Compare pH against crop requirements

    assessment["pH_Check"] = (

        (

            assessment["District_Soil_pH"]

            >= assessment["Soil_pH_Min"]
        )

        &

        (

            assessment["District_Soil_pH"]

            <= assessment["Soil_pH_Max"]
        )
    )


    # 7. Compare expected temperature
    # against crop requirements

    assessment["Temperature_Check"] = (

        (

            assessment["Expected_Temperature_C"]

            >= assessment["Temperature_Min_C"]
        )

        &

        (

            assessment["Expected_Temperature_C"]

            <= assessment["Temperature_Max_C"]
        )
    )


    # 8. Classify agronomic checks

    def agronomic_status(row):

        ph_ok = row["pH_Check"]

        temperature_ok = row[
            "Temperature_Check"
        ]

        if ph_ok and temperature_ok:

            return "Both Checks Passed"

        if not ph_ok and temperature_ok:

            return "pH Review Needed"

        if ph_ok and not temperature_ok:

            return "Temperature Review Needed"

        return "Both Checks Need Review"


    assessment["Agronomic_Check_Status"] = (

        assessment.apply(

            agronomic_status,

            axis=1
        )
    )


    # 9. Generate crop explanations

    assessment["Agronomic_Explanation"] = (

        assessment.apply(

            lambda row:

                f"{row['Agronomic_Check_Status']}. "

                f"District pH: "

                f"{row['District_Soil_pH']:.2f}. "

                f"Expected temperature: "

                f"{row['Expected_Temperature_C']:.2f} C. "

                "Rainfall suitability and actual "
                "farm-level conditions require "
                "further verification.",

            axis=1
        )
    )


    # Keep the same output format used
    # by our existing profitability module.

    yield_assessment_columns = [

        "District",

        "Crop",

        "Season",

        "Predicted_Yield_kg_ha",

        "Local_Training_Records",

        "Local_Evidence_Level",

        "Evidence_Note",

        "District_Soil_pH",

        "Expected_Temperature_C",

        "pH_Check",

        "Temperature_Check",

        "Agronomic_Check_Status",

        "Agronomic_Explanation"
    ]


    return {

        "Candidate_Inputs": inputs,

        "Yield_Assessment":

            assessment[
                yield_assessment_columns
            ].copy()
    }


def generate_candidate_inputs(
    district,
    season,
    selected_crops=None
):

    # Validate district and season

    if district not in supported_districts:

        raise ValueError(

            f"Unsupported district: {district}"
        )

    if season not in supported_seasons:

        raise ValueError(

            f"Unsupported season: {season}"
        )


    # Select crops

    if selected_crops is None:

        crops = supported_crops.copy()

    else:

        if isinstance(selected_crops, str):

            selected_crops = [selected_crops]

        crops = list(
            dict.fromkeys(selected_crops)
        )

        unknown_crops = (

            set(crops)

            -

            set(supported_crops)
        )

        if unknown_crops:

            raise ValueError(

                f"Unsupported crops: {unknown_crops}"
            )


    if not crops:

        raise ValueError(
            "No candidate crops selected."
        )


    # Retrieve district soil information

    soil_match = service_soil_reference.loc[

        service_soil_reference["District"]

        == district
    ]

    if len(soil_match) != 1:

        raise ValueError(
            "District soil reference unavailable."
        )

    soil_row = soil_match.iloc[0]


    # Retrieve district-season weather information

    weather_match = service_weather_reference.loc[

        (

            service_weather_reference["District"]

            == district
        )

        &

        (

            service_weather_reference["Season"]

            == season
        )
    ]

    if len(weather_match) != 1:

        raise ValueError(

            "Historical weather reference "

            f"unavailable for {district}, {season}."
        )

    weather_row = weather_match.iloc[0]


    # Generate one model input per candidate crop

    rows = []

    for crop in crops:

        row = {

            "District": district,

            "Season": season,

            "Crop": crop
        }

        for column in service_soil_features:

            row[column] = soil_row[column]

        for column in service_weather_features:

            row[column] = weather_row[column]

        rows.append(row)


    inputs = pd.DataFrame(rows)[
        service_yield_features
    ]


    if inputs.isna().any().any():

        raise ValueError(

            "Candidate model inputs contain "
            "missing values."
        )

    if not np.isfinite(

        inputs[
            service_soil_features
            + service_weather_features
        ].to_numpy(dtype=float)

    ).all():

        raise ValueError(

            "Candidate numerical inputs "
            "must be finite."
        )


    return inputs



def initialize_yield_service(models_dir=None):

    global loaded_rf_model
    global service_soil_reference
    global service_weather_reference
    global service_crop_requirements
    global service_local_evidence

    if models_dir is None:
        models_dir = (
            Path(__file__).resolve().parent.parent
            / "models"
        )

    models_dir = Path(models_dir)

    loaded_rf_model = joblib.load(
        models_dir / "final_crop_yield_rf.joblib"
    )

    service_soil_reference = pd.read_csv(
        models_dir / "recommendation_soil_reference.csv"
    )

    service_weather_reference = pd.read_csv(
        models_dir / "recommendation_weather_reference.csv"
    )

    service_crop_requirements = pd.read_csv(
        models_dir / "recommendation_crop_requirements.csv"
    )

    service_local_evidence = pd.read_csv(
        models_dir / "recommendation_local_evidence.csv"
    )

    with open(
        models_dir / "yield_runtime_config.json",
        "r",
        encoding="utf-8"
    ) as file:
        settings = json.load(file)

    for name, value in settings.items():
        globals()[name] = value

    if len(service_soil_reference) != 25:
        raise ValueError("Invalid soil reference count")

    if len(service_weather_reference) != 50:
        raise ValueError("Invalid weather reference count")

    if len(service_crop_requirements) != 17:
        raise ValueError("Invalid crop requirement count")

    if len(service_local_evidence) != 590:
        raise ValueError("Invalid local evidence count")

    if len(service_yield_features) != 28:
        raise ValueError("Invalid yield feature count")

    return {
        "status": "initialized",
        "soil_records": len(service_soil_reference),
        "weather_records": len(service_weather_reference),
        "crop_requirements": len(service_crop_requirements),
        "local_evidence_records": len(service_local_evidence),
        "yield_features": len(service_yield_features)
    }
