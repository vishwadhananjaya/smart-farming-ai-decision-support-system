
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from datetime import date
from typing import Optional
from pydantic import BaseModel, Field

import json
from decimal import Decimal
from types import SimpleNamespace

from fastapi import Request
from sqlalchemy.exc import SQLAlchemyError


from backend.auth import get_current_farmer
from backend.database import get_db
from backend.db_models import (
    Farmer,
    RecommendationRequest,
    ScenarioSimulation,
    ScenarioResult,
)

router = APIRouter(
    prefix="/api/scenario-history",
    tags=["Scenario History"],
)


def get_farmer_recommendation_request(
    request_id: int,
    farmer: Farmer,
    db: Session,
):
    request_record = (
        db.query(RecommendationRequest)
        .filter(
            RecommendationRequest.RequestID == request_id,
            RecommendationRequest.FarmerID == farmer.FarmerID,
        )
        .first()
    )

    if request_record is None:
        raise HTTPException(
            status_code=404,
            detail="Recommendation request not found."
        )

    return request_record

class SaveScenarioRequest(BaseModel):
    request_id: int = Field(gt=0)

    scenario_name: str = Field(
        default="Custom Scenario",
        max_length=150
    )

    selected_crops: Optional[list[str]] = None

    price_change_pct: float = Field(default=0, ge=-100)
    yield_change_pct: float = Field(default=0, ge=-100)
    cost_change_pct: float = Field(default=0, ge=-100)

    expense_changes: Optional[dict[str, float]] = None

    new_land_area_ha: Optional[float] = Field(
        default=None,
        gt=0
    )

    new_budget_lkr: Optional[float] = Field(
        default=None,
        ge=0
    )

@router.post("/generate-and-save", status_code=201)
def generate_and_save_scenario(
    data: SaveScenarioRequest,
    request: Request,
    farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    # Verify ownership of the original recommendation
    original_request = get_farmer_recommendation_request(
        data.request_id,
        farmer,
        db
    )

    # Prepare inputs from the saved recommendation
    scenario_input = SimpleNamespace(
        district=original_request.District,
        season=original_request.Season,
        land_area_ha=float(original_request.LandAreaHa),
        budget_lkr=float(original_request.BudgetLKR),
        selling_month=original_request.SellingMonth,
        scenario_name=data.scenario_name,
        selected_crops=data.selected_crops,
        price_change_pct=data.price_change_pct,
        yield_change_pct=data.yield_change_pct,
        cost_change_pct=data.cost_change_pct,
        expense_changes=data.expense_changes,
        new_land_area_ha=data.new_land_area_ha,
        new_budget_lkr=data.new_budget_lkr
    )

    # Run the existing scenario simulation
    simulator = getattr(
        request.app.state,
        "scenario_simulator",
        None
    )

    if simulator is None:
        raise HTTPException(
            status_code=503,
            detail="Scenario simulation service is unavailable."
        )

    scenario_output = simulator(scenario_input)

    crop_results = scenario_output.get("crop_results", [])

    if not isinstance(crop_results, list) or not crop_results:
        raise HTTPException(
            status_code=422,
            detail="No scenario results available to save."
        )

    effective_land_area = (
        data.new_land_area_ha
        if data.new_land_area_ha is not None
        else float(original_request.LandAreaHa)
    )

    effective_budget = (
        data.new_budget_lkr
        if data.new_budget_lkr is not None
        else float(original_request.BudgetLKR)
    )

    # Save the scenario and results in one transaction
    try:
        new_scenario = ScenarioSimulation(
            RequestID=original_request.RequestID,
            ScenarioName=data.scenario_name,
            PriceChangePct=Decimal(str(data.price_change_pct)),
            YieldChangePct=Decimal(str(data.yield_change_pct)),
            CostChangePct=Decimal(str(data.cost_change_pct)),
            LandAreaHa=Decimal(str(effective_land_area)),
            BudgetLKR=Decimal(str(effective_budget)),
            ExpenseChangesJSON=json.dumps(
                data.expense_changes,
                allow_nan=False
            ) if data.expense_changes is not None else None
        )

        db.add(new_scenario)
        db.flush()

        for crop in crop_results:
            db.add(
                ScenarioResult(
                    ScenarioID=new_scenario.ScenarioID,
                    Crop=str(crop["Crop"]),
                    OriginalProfitLKR=crop.get(
                        "Original_Profit_LKR"
                    ),
                    ScenarioProfitLKR=crop.get(
                        "Scenario_Profit_LKR"
                    ),
                    ProfitChangeLKR=crop.get(
                        "Profit_Change_LKR"
                    ),
                    ScenarioROIPercent=crop.get(
                        "Scenario_ROI_pct"
                    ),
                    ScenarioTotalCostLKR=crop.get(
                        "Scenario_Total_Cost_LKR"
                    ),
                    ScenarioRisk=crop.get(
                        "Scenario_Overall_Risk"
                    )
                )
            )

        db.commit()

        return {
            "message": "Scenario generated and saved successfully.",
            "scenario_id": new_scenario.ScenarioID,
            "request_id": original_request.RequestID,
            "farmer_id": farmer.FarmerID,
            "saved_crops": len(crop_results),
            "scenario_name": data.scenario_name
        }

    except (SQLAlchemyError, ValueError, TypeError, KeyError):
        db.rollback()

        raise HTTPException(
            status_code=500,
            detail="Unable to save scenario results."
        )

@router.get("/my-history")
def get_my_scenario_history(
    farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    scenarios = (
        db.query(ScenarioSimulation)
        .join(
            RecommendationRequest,
            ScenarioSimulation.RequestID
            == RecommendationRequest.RequestID
        )
        .filter(
            RecommendationRequest.FarmerID == farmer.FarmerID
        )
        .order_by(
            ScenarioSimulation.CreatedAt.desc(),
            ScenarioSimulation.ScenarioID.desc()
        )
        .all()
    )

    history = []

    for scenario in scenarios:
        crop_results = (
            db.query(ScenarioResult)
            .filter(
                ScenarioResult.ScenarioID == scenario.ScenarioID
            )
            .order_by(
                ScenarioResult.ScenarioResultID
            )
            .all()
        )

        history.append({
            "scenario_id": scenario.ScenarioID,
            "request_id": scenario.RequestID,
            "scenario_name": scenario.ScenarioName,
            "price_change_pct": float(scenario.PriceChangePct),
            "yield_change_pct": float(scenario.YieldChangePct),
            "cost_change_pct": float(scenario.CostChangePct),
            "land_area_ha": float(scenario.LandAreaHa),
            "budget_lkr": float(scenario.BudgetLKR),
            "expense_changes": (
                json.loads(scenario.ExpenseChangesJSON)
                if scenario.ExpenseChangesJSON
                else None
            ),
            "created_at": scenario.CreatedAt.isoformat(),
            "crops": [
                {
                    "crop": crop.Crop,
                    "original_profit_lkr": (
                        float(crop.OriginalProfitLKR)
                        if crop.OriginalProfitLKR is not None
                        else None
                    ),
                    "scenario_profit_lkr": (
                        float(crop.ScenarioProfitLKR)
                        if crop.ScenarioProfitLKR is not None
                        else None
                    ),
                    "profit_change_lkr": (
                        float(crop.ProfitChangeLKR)
                        if crop.ProfitChangeLKR is not None
                        else None
                    ),
                    "scenario_roi_pct": (
                        float(crop.ScenarioROIPercent)
                        if crop.ScenarioROIPercent is not None
                        else None
                    ),
                    "scenario_total_cost_lkr": (
                        float(crop.ScenarioTotalCostLKR)
                        if crop.ScenarioTotalCostLKR is not None
                        else None
                    ),
                    "scenario_risk": crop.ScenarioRisk,
                }
                for crop in crop_results
            ],
        })

    return {
        "farmer_id": farmer.FarmerID,
        "total_scenarios": len(history),
        "history": history,
    }
