from backend import yield_uncertainty_service
from backend import explainability_service
from backend import recommendation_service
from backend import scenario_service
from backend import yield_service
from backend import risk_service
from backend import profitability_service

from backend.scenario_history import router as scenario_history_router

from backend import price_service
from pathlib import Path
from contextlib import asynccontextmanager
import json
from backend.auth import router as auth_router

from backend.recommendation_history import router as recommendation_history_router


import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Load saved Random Forest model

    app.state.yield_model = joblib.load(
        MODELS_DIR / "final_crop_yield_rf.joblib"
    )

    # Load recommendation configuration

    with open(
        MODELS_DIR / "recommendation_service_config.json",
        "r",
        encoding="utf-8"
    ) as file:
        app.state.config = json.load(file)

    # Load reference datasets

    app.state.soil = pd.read_csv(
        MODELS_DIR / "recommendation_soil_reference.csv"
    )

    app.state.weather = pd.read_csv(
        MODELS_DIR / "recommendation_weather_reference.csv"
    )

    app.state.requirements = pd.read_csv(
        MODELS_DIR / "recommendation_crop_requirements.csv"
    )

    app.state.evidence = pd.read_csv(
        MODELS_DIR / "recommendation_local_evidence.csv"
    )

    print("Smart Farming backend started")
    print("Random Forest model loaded")
    print("Soil reference loaded")
    print("Weather reference loaded")
    print("Crop requirements loaded")
    print("Local evidence loaded")
    app.state.price_service_status = (
        price_service.initialize_price_service(MODELS_DIR)
    )

    print("Price forecasting service loaded successfully")
    app.state.profitability_service_status = (
        profitability_service.initialize_profitability_service(
            MODELS_DIR
        )
    )

    print("Profitability service loaded successfully")
    app.state.risk_service_status = (
        risk_service.initialize_risk_service(MODELS_DIR)
    )

    print("Risk assessment service loaded successfully")
    profitability_service.forecast_crop_price = (
        price_service.forecast_crop_price
    )

    profitability_service.service_crop_model_map = (
        price_service.service_crop_model_map
    )

    print("Profitability and price services connected")
    app.state.yield_service_status = (
        yield_service.initialize_yield_service(MODELS_DIR)
    )

    print("Complete yield assessment service loaded successfully")
    app.state.scenario_service_status = (
        scenario_service.initialize_scenario_service(MODELS_DIR)
    )

    print("Scenario Simulation Service initialized successfully")
    app.state.recommendation_service_status = (
        recommendation_service.initialize_recommendation_service(
            MODELS_DIR
        )
    )
    
    app.state.recommendation_service_status = (
    recommendation_service.initialize_recommendation_service(
        MODELS_DIR
    )
)

    app.state.recommendation_generator = (
    recommendation_service.generate_crop_recommendations
)


    print("Crop Recommendation Service initialized successfully")
    app.state.explainability_service_status = (
        explainability_service.initialize_explainability_service()
    )

    print("SHAP Explainability Service initialized successfully")
    app.state.yield_uncertainty_service_status = (
        yield_uncertainty_service.initialize_yield_uncertainty_service(
            MODELS_DIR
        )
    )

    print("Yield Uncertainty Service initialized successfully")
    yield

    print("Smart Farming backend stopped")


app = FastAPI(
    title="Smart Farming AI Decision Support System",
    description="AI-powered farming decision support for Sri Lanka",
    version="1.0.0",
    lifespan=lifespan
)
app.include_router(auth_router)

app.include_router(recommendation_history_router)

app.include_router(scenario_history_router)


@app.get("/")
def home():

    return {
        "message": "Smart Farming AI Backend",
        "status": "running"
    }


@app.get("/health")
def health():

    if not hasattr(app.state, "yield_model"):
        raise HTTPException(
            status_code=503,
            detail="Yield model is not loaded"
        )

    return {
        "status": "healthy",
        "yield_model": "loaded",
        "reference_data": "loaded"
    }


@app.get("/api/crops/options")
def get_crop_options():

    config = app.state.config

    return {
        "districts": config["supported_districts"],
        "seasons": config["supported_seasons"],
        "crops": config["supported_crops"]
    }


@app.get("/api/system/reference-summary")
def get_reference_summary():

    return {
        "district_soil_records": len(app.state.soil),
        "district_season_weather_records": len(app.state.weather),
        "crop_requirement_records": len(app.state.requirements),
        "local_evidence_records": len(app.state.evidence),
        "yield_model_features": len(
            app.state.config["yield_feature_columns"]
        ),
        "soil_columns": app.state.soil.columns.tolist(),
        "weather_columns": app.state.weather.columns.tolist(),
        "requirement_columns": app.state.requirements.columns.tolist()
    }

from pydantic import BaseModel
import numpy as np


class YieldPredictionRequest(BaseModel):
    district: str
    crop: str
    season: str


@app.post("/api/yield/predict")
def predict_crop_yield(request: YieldPredictionRequest):

    config = app.state.config

    district = request.district.strip()
    crop = request.crop.strip()
    season = request.season.strip()

    # Validate farmer inputs

    if district not in config["supported_districts"]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported district"
        )

    if crop not in config["supported_crops"]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported crop"
        )

    if season not in config["supported_seasons"]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported season"
        )

    # Get district soil information

    soil_data = app.state.soil.loc[
        app.state.soil["District"] == district
    ]

    if len(soil_data) != 1:
        raise HTTPException(
            status_code=500,
            detail="District soil reference is missing or duplicated"
        )

    # Get expected district-season weather

    weather_data = app.state.weather.loc[
        (app.state.weather["District"] == district)
        & (app.state.weather["Season"] == season)
    ]

    if len(weather_data) != 1:
        raise HTTPException(
            status_code=500,
            detail="Weather reference is missing or duplicated"
        )

    soil_row = soil_data.iloc[0]
    weather_row = weather_data.iloc[0]

    # Prepare the exact 28 model input features

    features = config["yield_feature_columns"]

    input_values = {
        "Crop": crop,
        "District": district,
        "Season": season
    }

    for feature in features:

        if feature in input_values:
            continue

        if feature in soil_row.index:
            input_values[feature] = soil_row[feature]

        elif feature in weather_row.index:
            input_values[feature] = weather_row[feature]

        else:
            raise HTTPException(
                status_code=500,
                detail=f"Missing model feature: {feature}"
            )

    model_input = pd.DataFrame(
        [input_values]
    )[features]

    # Validate numerical model inputs

    numerical_features = [
        feature for feature in features
        if feature not in ["Crop", "District", "Season"]
    ]

    model_input[numerical_features] = (
        model_input[numerical_features]
        .apply(pd.to_numeric, errors="coerce")
    )

    if not np.isfinite(
        model_input[numerical_features].to_numpy(
            dtype=float
        )
    ).all():
        raise HTTPException(
            status_code=500,
            detail="Invalid soil or weather reference values"
        )

    # Predict yield using the saved Random Forest

    predicted_yield = float(
        app.state.yield_model.predict(model_input)[0]
    )

    if not np.isfinite(predicted_yield):
        raise HTTPException(
            status_code=500,
            detail="Model returned an invalid prediction"
        )

    return {
        "district": district,
        "crop": crop,
        "season": season,
        "predicted_yield_kg_per_hectare": round(
            max(0, predicted_yield), 2
        ),
        "model": "Random Forest Regressor",
        "prediction_basis": (
            "Historical soil and expected seasonal weather data"
        ),
        "note": (
            "Experimental yield estimate, not a guaranteed harvest."
        )
    }

@app.post("/api/yield/predict-all")
def predict_all_crop_yields(
    district: str,
    season: str
):
    district = district.strip()
    season = season.strip()
    config = app.state.config

    if district not in config["supported_districts"]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported district"
        )

    if season not in config["supported_seasons"]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported season"
        )

    soil_data = app.state.soil.loc[
        app.state.soil["District"] == district
    ]

    weather_data = app.state.weather.loc[
        (app.state.weather["District"] == district)
        & (app.state.weather["Season"] == season)
    ]

    if len(soil_data) != 1 or len(weather_data) != 1:
        raise HTTPException(
            status_code=500,
            detail="Soil or weather reference missing or duplicated"
        )

    soil_row = soil_data.iloc[0]
    weather_row = weather_data.iloc[0]

    features = config["yield_feature_columns"]

    rows = []

    for crop in config["supported_crops"]:

        inputs = {
            "Crop": crop,
            "District": district,
            "Season": season
        }

        for feature in features:

            if feature in inputs:
                continue

            if feature in soil_row.index:
                inputs[feature] = soil_row[feature]

            elif feature in weather_row.index:
                inputs[feature] = weather_row[feature]

            else:
                raise HTTPException(
                    status_code=500,
                    detail=f"Missing feature: {feature}"
                )

        rows.append(inputs)

    model_inputs = pd.DataFrame(rows)[features]

    numeric_features = [
        feature for feature in features
        if feature not in ["Crop", "District", "Season"]
    ]

    model_inputs[numeric_features] = (
        model_inputs[numeric_features]
        .apply(pd.to_numeric, errors="coerce")
    )

    if not np.isfinite(
        model_inputs[numeric_features].to_numpy(dtype=float)
    ).all():
        raise HTTPException(
            status_code=500,
            detail="Invalid reference features"
        )

    predictions = app.state.yield_model.predict(model_inputs)

    results = []

    for crop, prediction in zip(
        config["supported_crops"],
        predictions
    ):
        if not np.isfinite(prediction):
            raise HTTPException(
                status_code=500,
                detail=f"Invalid prediction for {crop}"
            )

        results.append({
            "crop": crop,
            "predicted_yield_kg_per_hectare": round(
                max(0, float(prediction)), 2
            )
        })

    return {
        "district": district,
        "season": season,
        "total_crops": len(results),
        "model": "Random Forest Regressor",
        "predictions": results,
        "note": (
            "Experimental estimates using historical soil "
            "and expected seasonal weather."
        )
    }

from datetime import date
from pydantic import BaseModel, Field


class PriceForecastRequest(BaseModel):
    crop: str = Field(min_length=1)
    selling_month: date


@app.post("/api/price/forecast")
def predict_crop_price(request: PriceForecastRequest):

    crop = request.crop.strip()

    if crop not in app.state.config["supported_crops"]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported crop"
        )

    try:
        result = price_service.forecast_crop_price(
            crop=crop,
            selling_month=request.selling_month.isoformat()
        )

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

from datetime import date
from pydantic import BaseModel, Field
import numpy as np


class ProfitabilityRequest(BaseModel):
    district: str
    crop: str
    season: str
    land_area_ha: float = Field(gt=0)
    budget_lkr: float = Field(ge=0)
    selling_month: date


@app.post("/api/profitability/assess")
def assess_profitability_api(request: ProfitabilityRequest):

    district = request.district.strip()
    crop = request.crop.strip()
    season = request.season.strip()

    config = app.state.config

    if district not in config["supported_districts"]:
        raise HTTPException(400, "Unsupported district")

    if crop not in config["supported_crops"]:
        raise HTTPException(400, "Unsupported crop")

    if season not in config["supported_seasons"]:
        raise HTTPException(400, "Unsupported season")

    # Retrieve soil and weather inputs

    soil = app.state.soil.loc[
        app.state.soil["District"] == district
    ]

    weather = app.state.weather.loc[
        (app.state.weather["District"] == district)
        & (app.state.weather["Season"] == season)
    ]

    if len(soil) != 1 or len(weather) != 1:
        raise HTTPException(
            500,
            "Missing or duplicate soil/weather reference"
        )

    soil_row = soil.iloc[0]
    weather_row = weather.iloc[0]

    # Prepare Random Forest input features

    feature_columns = config["yield_feature_columns"]

    values = {
        "Crop": crop,
        "District": district,
        "Season": season
    }

    for feature in feature_columns:

        if feature in values:
            continue

        if feature in soil_row.index:
            values[feature] = soil_row[feature]

        elif feature in weather_row.index:
            values[feature] = weather_row[feature]

        else:
            raise HTTPException(
                500,
                f"Missing model feature: {feature}"
            )

    model_input = pd.DataFrame(
        [values]
    )[feature_columns]

    numeric_columns = [
        name for name in feature_columns
        if name not in ["Crop", "District", "Season"]
    ]

    model_input[numeric_columns] = (
        model_input[numeric_columns]
        .apply(pd.to_numeric, errors="coerce")
    )

    if not np.isfinite(
        model_input[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise HTTPException(
            500,
            "Invalid numerical input features"
        )

    # Predict crop yield

    predicted_yield = float(
        app.state.yield_model.predict(model_input)[0]
    )

    if not np.isfinite(predicted_yield) or predicted_yield <= 0:
        raise HTTPException(
            500,
            "Invalid yield prediction"
        )

    # Forecast wholesale price

    try:
        price_result = price_service.forecast_crop_price(
            crop=crop,
            selling_month=request.selling_month.isoformat()
        )

        # Estimate cultivation cost

        cost_result = (
            profitability_service.estimate_cultivation_cost(
                district=district,
                crop=crop,
                season=season,
                land_area_ha=request.land_area_ha
            )
        )

        # Calculate profitability

        financial_result = (
            profitability_service.calculate_profitability(
                predicted_yield_kg_ha=predicted_yield,
                predicted_price_lkr_kg=price_result[
                    "Predicted_Price_LKR_per_kg"
                ],
                cost_per_ha_lkr=cost_result[
                    "Estimated_Cost_LKR_ha"
                ],
                land_area_ha=request.land_area_ha
            )
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    total_cost = cost_result[
        "Total_Cultivation_Cost_LKR"
    ]

    expected_profit = financial_result[
        "Expected_Profit_LKR"
    ]

    return {
        "District": district,
        "Crop": crop,
        "Season": season,
        "Land_Area_ha": request.land_area_ha,
        "Budget_LKR": request.budget_lkr,
        "Selling_Month": request.selling_month.isoformat(),

        "Predicted_Yield_kg_ha": round(
            predicted_yield, 2
        ),

        "Price_Forecast": price_result,
        "Cultivation_Cost": cost_result,
        "Financial_Results": financial_result,

        "Within_Budget": bool(
            total_cost <= request.budget_lkr
        ),

        "Expected_Profitable": bool(
            expected_profit > 0
        ),

        "Financially_Feasible": bool(
            total_cost <= request.budget_lkr
            and expected_profit > 0
        ),

        "Assessment_Warning": (
            "Historical demonstration using price data "
            "through 2024 and historical cultivation costs. "
            "Results are estimates, not guaranteed profits."
        )
    }

@app.get("/api/risk/status")
def get_risk_service_status():

    if not hasattr(app.state, "risk_service_status"):
        raise HTTPException(
            status_code=503,
            detail="Risk assessment service is not initialized"
        )

    return {
        "service": "Risk Assessment",
        "status": "ready",
        "reference_data": app.state.risk_service_status,
        "risk_dimensions": [
            "Price Volatility Risk",
            "Production Variability Risk",
            "Agronomic Concern",
            "Financial Risk",
            "Price Forecast Concern"
        ],
        "note": (
            "Risk labels are based on historical evidence "
            "and decision rules, not calibrated probabilities."
        )
    }

@app.get("/api/system/integration-status")
def get_integration_status():

    price_ready = (
        hasattr(app.state, "price_service_status")
        and callable(
            profitability_service.forecast_crop_price
        )
        and hasattr(
            profitability_service,
            "service_crop_model_map"
        )
    )

    profitability_ready = (
        hasattr(app.state, "profitability_service_status")
        and callable(
            profitability_service.assess_crop_profitability
        )
    )

    risk_ready = (
        hasattr(app.state, "risk_service_status")
        and callable(
            risk_service.assess_crop_risk
        )
    )

    return {
        "yield_model": (
            "loaded"
            if hasattr(app.state, "yield_model")
            else "missing"
        ),
        "price_service": (
            "ready" if price_ready else "missing"
        ),
        "profitability_service": (
            "ready" if profitability_ready else "missing"
        ),
        "risk_service": (
            "ready" if risk_ready else "missing"
        ),
        "complete_risk_pipeline": (
            "dependencies_initialized"
            if all([
                price_ready,
                profitability_ready,
                risk_ready
            ])
            else "not_ready"
        ),
        "note": (
            "Service initialization only. "
            "End-to-end risk assessment still requires testing."
        )
    }

import json


@app.post("/api/risk/assess")
def assess_crop_risk_api(request: ProfitabilityRequest):

    district = request.district.strip()
    crop = request.crop.strip()
    season = request.season.strip()

    config = app.state.config

    # Validate farmer inputs

    if district not in config["supported_districts"]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported district"
        )

    if crop not in config["supported_crops"]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported crop"
        )

    if season not in config["supported_seasons"]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported season"
        )

    try:

        # Generate complete yield and agronomic assessment

        yield_result = (
            yield_service.assess_candidate_crop_yields(
                district=district,
                season=season
            )
        )

        yield_assessment = yield_result[
            "Yield_Assessment"
        ]

        selected_crop = yield_assessment.loc[
            yield_assessment["Crop"] == crop
        ].copy()

        if len(selected_crop) != 1:
            raise ValueError(
                "Selected crop assessment not found"
            )

        # Calculate complete profitability assessment

        profitability_result = (
            profitability_service.assess_crop_profitability(
                crop_yield_assessment=selected_crop,
                district=district,
                season=season,
                land_area_ha=request.land_area_ha,
                budget_lkr=request.budget_lkr,
                selling_month=request.selling_month.isoformat()
            )
        )

        # Apply original risk assessment rules

        risk_result = risk_service.assess_crop_risk(
            profitability_result
        )

        if len(risk_result) != 1:
            raise ValueError(
                "Expected one crop risk assessment"
            )

        # Convert pandas results into JSON-safe values

        assessment = json.loads(
            risk_result.to_json(
                orient="records",
                date_format="iso",
                date_unit="ms"
            )
        )[0]

        return {
            "status": "success",
            "district": district,
            "crop": crop,
            "season": season,
            "risk_assessment": assessment,
            "note": (
                "Historical demonstration. Risk levels "
                "are rule-based classifications, not "
                "probabilities of crop failure."
            )
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

from datetime import date
from pydantic import BaseModel, Field
from fastapi import HTTPException
from typing import Optional
import json


class ScenarioRequest(BaseModel):
    district: str
    season: str
    land_area_ha: float = Field(gt=0)
    budget_lkr: float = Field(ge=0)
    selling_month: date

    scenario_name: str = "Custom Scenario"
    selected_crops: Optional[list[str]] = None

    price_change_pct: float = Field(default=0, ge=-100)
    yield_change_pct: float = Field(default=0, ge=-100)
    cost_change_pct: float = Field(default=0, ge=-100)

    expense_changes: Optional[dict[str, float]] = None
    new_land_area_ha: Optional[float] = Field(default=None, gt=0)
    new_budget_lkr: Optional[float] = Field(default=None, ge=0)


@app.post("/api/scenario/simulate")
def simulate_scenario_api(request: ScenarioRequest):

    district = request.district.strip()
    season = request.season.strip()

    if district not in yield_service.supported_districts:
        raise HTTPException(
            status_code=400,
            detail="Unsupported district"
        )

    if season not in yield_service.supported_seasons:
        raise HTTPException(
            status_code=400,
            detail="Unsupported season"
        )

    if request.selected_crops is not None:

        invalid_crops = [
            crop for crop in request.selected_crops
            if crop not in yield_service.supported_crops
        ]

        if invalid_crops:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported crops: {invalid_crops}"
            )

    try:

        # Prepare original yield assessments for all crops

        yield_result = yield_service.assess_candidate_crop_yields(
            district=district,
            season=season
        )

        yield_assessment = yield_result["Yield_Assessment"]

        # Generate original financial assessments

        profitability_result = (
            profitability_service.assess_crop_profitability(
                crop_yield_assessment=yield_assessment,
                district=district,
                season=season,
                land_area_ha=request.land_area_ha,
                budget_lkr=request.budget_lkr,
                selling_month=request.selling_month.isoformat()
            )
        )

        # Generate original risk assessments

        base_assessment = risk_service.assess_crop_risk(
            profitability_result
        )

        # Apply original notebook scenario simulation

        scenario_result = (
            scenario_service.run_scenario_assessment(
                base_assessment=base_assessment,
                scenario_name=request.scenario_name,
                selected_crops=request.selected_crops,
                price_change_pct=request.price_change_pct,
                yield_change_pct=request.yield_change_pct,
                cost_change_pct=request.cost_change_pct,
                expense_changes=request.expense_changes,
                new_land_area_ha=request.new_land_area_ha,
                new_budget_lkr=request.new_budget_lkr
            )
        )

        # Convert results into JSON-safe values

        summary = json.loads(
            pd.DataFrame(
                [scenario_result["Summary"]]
            ).to_json(orient="records")
        )[0]

        crop_results = json.loads(
            scenario_result["Crop_Results"].to_json(
                orient="records"
            )
        )

        expense_details = json.loads(
            scenario_result["Expense_Details"].to_json(
                orient="records"
            )
        )

        return {
            "status": "success",
            "district": district,
            "season": season,
            "scenario_summary": summary,
            "crop_results": crop_results,
            "expense_details": expense_details,
            "note": (
                "Historical what-if simulation based on "
                "existing predictions and financial rules. "
                "Scenario changes are assumptions, not "
                "new AI forecasts."
            )
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
    
app.state.scenario_simulator = simulate_scenario_api


from datetime import date
from typing import Optional
from pydantic import BaseModel, Field
from fastapi import HTTPException
import pandas as pd
import numpy as np
import json


class RecommendationRequest(BaseModel):
    district: str
    season: str
    land_area_ha: float = Field(gt=0)
    budget_lkr: float = Field(ge=0)
    selling_month: date

    priority: str = "Balanced"
    selected_crops: Optional[list[str]] = None
    top_n: int = Field(default=5, ge=1, le=17)


def recommendation_json_safe(value):

    if isinstance(value, pd.DataFrame):
        return json.loads(
            value.to_json(
                orient="records",
                date_format="iso"
            )
        )

    if isinstance(value, pd.Series):
        return recommendation_json_safe(
            value.to_dict()
        )

    if isinstance(value, dict):
        return {
            str(key): recommendation_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            recommendation_json_safe(item)
            for item in value
        ]

    if isinstance(value, (pd.Timestamp, date)):
        return value.isoformat()

    if isinstance(value, np.generic):
        return recommendation_json_safe(
            value.item()
        )

    if value is None:
        return None

    if isinstance(value, float) and not np.isfinite(value):
        return None

    if value is pd.NA:
        return None

    return value


@app.post("/api/recommendations/generate")
def generate_recommendations_api(
    request: RecommendationRequest
):

    district = request.district.strip()
    season = request.season.strip()

    if district not in yield_service.supported_districts:
        raise HTTPException(
            status_code=400,
            detail="Unsupported district"
        )

    if season not in yield_service.supported_seasons:
        raise HTTPException(
            status_code=400,
            detail="Unsupported season"
        )

    if request.selected_crops is not None:

        invalid_crops = [
            crop for crop in request.selected_crops
            if crop not in yield_service.supported_crops
        ]

        if invalid_crops:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported crops: {invalid_crops}"
            )

        if not request.selected_crops:
            raise HTTPException(
                status_code=400,
                detail="Select at least one crop"
            )

    try:

        result = (
            recommendation_service.generate_crop_recommendations(
                district=district,
                season=season,
                land_area_ha=request.land_area_ha,
                budget_lkr=request.budget_lkr,
                selling_month=request.selling_month.isoformat(),
                priority=request.priority,
                selected_crops=request.selected_crops,
                top_n=request.top_n
            )
        )

        return {
            "status": "success",
            **recommendation_json_safe(result)
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

from pydantic import BaseModel, Field
from fastapi import HTTPException


class YieldExplanationRequest(BaseModel):
    district: str
    crop: str
    season: str
    top_n: int = Field(default=10, ge=1, le=28)


@app.post("/api/explainability/yield")
def explain_yield_api(request: YieldExplanationRequest):

    district = request.district.strip()
    crop = request.crop.strip()
    season = request.season.strip()

    if district not in yield_service.supported_districts:
        raise HTTPException(
            status_code=400,
            detail="Unsupported district"
        )

    if crop not in yield_service.supported_crops:
        raise HTTPException(
            status_code=400,
            detail="Unsupported crop"
        )

    if season not in yield_service.supported_seasons:
        raise HTTPException(
            status_code=400,
            detail="Unsupported season"
        )

    try:

        explanation = (
            explainability_service.explain_crop_yield(
                district=district,
                crop=crop,
                season=season,
                top_n=request.top_n
            )
        )

        return {
            "status": "success",
            "explanation": explanation
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

from pydantic import BaseModel
from fastapi import HTTPException


class YieldUncertaintyRequest(BaseModel):
    district: str
    crop: str
    season: str


@app.post("/api/yield/uncertainty")
def predict_yield_uncertainty_api(
    request: YieldUncertaintyRequest
):

    district = request.district.strip()
    crop = request.crop.strip()
    season = request.season.strip()

    if district not in yield_service.supported_districts:
        raise HTTPException(
            status_code=400,
            detail="Unsupported district"
        )

    if crop not in yield_service.supported_crops:
        raise HTTPException(
            status_code=400,
            detail="Unsupported crop"
        )

    if season not in yield_service.supported_seasons:
        raise HTTPException(
            status_code=400,
            detail="Unsupported season"
        )

    try:

        result = (
            yield_uncertainty_service.estimate_yield_uncertainty(
                district=district,
                crop=crop,
                season=season
            )
        )

        return {
            "status": "success",
            "yield_uncertainty": result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
