
import numpy as np
import pandas as pd
import shap

from backend import yield_service


explainer = None
model_pipeline = None


def initialize_explainability_service():

    global explainer
    global model_pipeline

    model_pipeline = yield_service.loaded_rf_model

    random_forest = model_pipeline.named_steps["model"]

    explainer = shap.TreeExplainer(random_forest)

    return {
        "status": "initialized",
        "original_features": len(
            model_pipeline.feature_names_in_
        ),
        "transformed_features": random_forest.n_features_in_
    }


def explain_crop_yield(district, crop, season, top_n=10):

    if explainer is None:
        raise RuntimeError(
            "Explainability service is not initialized"
        )

    if not isinstance(top_n, int) or top_n < 1 or top_n > 28:
        raise ValueError("top_n must be between 1 and 28")

    yield_result = yield_service.assess_candidate_crop_yields(
        district=district,
        season=season
    )

    candidate_inputs = yield_result["Candidate_Inputs"]

    selected_input = candidate_inputs.loc[
        candidate_inputs["Crop"] == crop
    ].copy()

    if len(selected_input) != 1:
        raise ValueError(
            "Unsupported crop or missing candidate input"
        )

    selected_input = selected_input[
        model_pipeline.feature_names_in_
    ]

    prediction = float(
        model_pipeline.predict(selected_input)[0]
    )

    preprocessor = model_pipeline.named_steps["preprocessing"]

    transformed_input = preprocessor.transform(
        selected_input
    )

    if hasattr(transformed_input, "toarray"):
        transformed_input = transformed_input.toarray()

    transformed_input = np.asarray(
        transformed_input,
        dtype=float
    )

    transformed_names = (
        preprocessor.get_feature_names_out()
    )

    contributions = np.asarray(
        explainer.shap_values(transformed_input)
    ).reshape(-1)

    baseline = float(
        np.asarray(explainer.expected_value).reshape(-1)[0]
    )

    grouped = {
        feature: 0.0
        for feature in model_pipeline.feature_names_in_
    }

    for name, value in zip(
        transformed_names,
        contributions
    ):

        if name.startswith("categorical__District_"):
            feature = "District"

        elif name.startswith("categorical__Crop_"):
            feature = "Crop"

        elif name.startswith("categorical__Season_"):
            feature = "Season"

        elif name.startswith("numerical__"):
            feature = name.replace(
                "numerical__", "", 1
            )

        else:
            raise ValueError(
                f"Unrecognized feature: {name}"
            )

        grouped[feature] += float(value)

    reconstruction = baseline + sum(
        grouped.values()
    )

    if not np.isclose(
        prediction,
        reconstruction,
        rtol=1e-6,
        atol=0.01
    ):
        raise RuntimeError(
            "SHAP reconstruction failed"
        )

    explanation = pd.DataFrame({
        "Feature": list(grouped.keys()),
        "Contribution_kg_ha": list(grouped.values())
    })

    explanation["Absolute_Impact"] = (
        explanation["Contribution_kg_ha"].abs()
    )

    explanation["Direction"] = np.where(
        explanation["Contribution_kg_ha"] >= 0,
        "Increases prediction",
        "Decreases prediction"
    )

    explanation = explanation.sort_values(
        "Absolute_Impact",
        ascending=False
    ).reset_index(drop=True)

    top_features = explanation.head(top_n).copy()

    return {
        "District": district,
        "Crop": crop,
        "Season": season,
        "Predicted_Yield_kg_ha": round(prediction, 2),
        "SHAP_Baseline_kg_ha": round(baseline, 4),
        "SHAP_Total_Contribution_kg_ha": round(
            float(contributions.sum()), 4
        ),
        "Reconstructed_Prediction_kg_ha": round(
            reconstruction, 4
        ),
        "Reconstruction_Error": float(
            abs(prediction - reconstruction)
        ),
        "Top_Features": top_features[
            [
                "Feature",
                "Contribution_kg_ha",
                "Direction"
            ]
        ].to_dict(orient="records"),
        "All_Features": explanation[
            [
                "Feature",
                "Contribution_kg_ha",
                "Direction"
            ]
        ].to_dict(orient="records"),
        "Explanation_Note": (
            "SHAP shows how model input features contribute "
            "to this prediction relative to the model baseline. "
            "It does not establish causal effects or farm-level suitability."
        )
    }
