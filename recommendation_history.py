
from datetime import date
from decimal import Decimal
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError
from backend.db_models import RecommendationRequest, CropRecommendation
from backend.auth import get_current_farmer
from backend.database import get_db
from typing import Optional
from sqlalchemy.exc import SQLAlchemyError
from backend.db_models import (
    Farmer,
    RecommendationRequest,
    CropRecommendation,
)

router = APIRouter(
    prefix="/api/recommendation-history",
    tags=["Recommendation History"],
)


class CropResultInput(BaseModel):
    crop: str = Field(min_length=1, max_length=100)
    rank: int | None = Field(default=None, ge=1)
    predicted_yield_kg_ha: float | None = None
    predicted_price_lkr_kg: float | None = None
    expected_profit_lkr: float | None = None
    roi_percent: float | None = None
    overall_risk: str | None = None
    eligibility: str | None = None
    eligibility_reason: str | None = None


class SaveRecommendationInput(BaseModel):
    district: str = Field(min_length=1, max_length=100)
    season: str
    land_area_ha: float = Field(gt=0)
    budget_lkr: float = Field(ge=0)
    selling_month: date
    priority: str = Field(min_length=1, max_length=30)
    crops: list[CropResultInput] = Field(min_length=1)


@router.post("/save", status_code=201)
def save_recommendation(
    data: SaveRecommendationInput,
    farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    if data.season not in ("Maha", "Yala"):
        raise HTTPException(
            status_code=422,
            detail="Season must be Maha or Yala."
        )

    try:
        request_record = RecommendationRequest(
            FarmerID=farmer.FarmerID,
            District=data.district,
            Season=data.season,
            LandAreaHa=Decimal(str(data.land_area_ha)),
            BudgetLKR=Decimal(str(data.budget_lkr)),
            SellingMonth=data.selling_month,
            Priority=data.priority,
        )

        db.add(request_record)
        db.flush()

        for crop in data.crops:
            db.add(
                CropRecommendation(
                    RequestID=request_record.RequestID,
                    Crop=crop.crop,
                    RankNumber=crop.rank,
                    PredictedYieldKgHa=crop.predicted_yield_kg_ha,
                    PredictedPriceLKRKg=crop.predicted_price_lkr_kg,
                    ExpectedProfitLKR=crop.expected_profit_lkr,
                    ROIPercent=crop.roi_percent,
                    OverallRisk=crop.overall_risk,
                    Eligibility=crop.eligibility,
                    EligibilityReason=crop.eligibility_reason,
                )
            )

        db.commit()

        return {
            "message": "Recommendation saved successfully.",
            "request_id": request_record.RequestID,
            "farmer_id": farmer.FarmerID,
            "saved_crops": len(data.crops),
        }

    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Unable to save recommendation."
        )

@router.get("/my-history")
def get_my_recommendation_history(
    farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    requests = (
        db.query(RecommendationRequest)
        .filter(
            RecommendationRequest.FarmerID == farmer.FarmerID
        )
        .order_by(
            RecommendationRequest.CreatedAt.desc(),
            RecommendationRequest.RequestID.desc()
        )
        .all()
    )

    history = []

    for request_record in requests:
        crops = (
            db.query(CropRecommendation)
            .filter(
                CropRecommendation.RequestID
                == request_record.RequestID
            )
            .order_by(
                CropRecommendation.RankNumber.asc()
            )
            .all()
        )

        history.append({
            "request_id": request_record.RequestID,
            "district": request_record.District,
            "season": request_record.Season,
            "land_area_ha": float(request_record.LandAreaHa),
            "budget_lkr": float(request_record.BudgetLKR),
            "selling_month": request_record.SellingMonth.isoformat(),
            "priority": request_record.Priority,
            "created_at": request_record.CreatedAt.isoformat(),
            "crops": [
                {
                    "crop": crop.Crop,
                    "rank": crop.RankNumber,
                    "predicted_yield_kg_ha": (
                        float(crop.PredictedYieldKgHa)
                        if crop.PredictedYieldKgHa is not None
                        else None
                    ),
                    "predicted_price_lkr_kg": (
                        float(crop.PredictedPriceLKRKg)
                        if crop.PredictedPriceLKRKg is not None
                        else None
                    ),
                    "expected_profit_lkr": (
                        float(crop.ExpectedProfitLKR)
                        if crop.ExpectedProfitLKR is not None
                        else None
                    ),
                    "roi_percent": (
                        float(crop.ROIPercent)
                        if crop.ROIPercent is not None
                        else None
                    ),
                    "overall_risk": crop.OverallRisk,
                    "eligibility": crop.Eligibility,
                    "eligibility_reason": crop.EligibilityReason,
                }
                for crop in crops
            ],
        })

    return {
        "farmer_id": farmer.FarmerID,
        "total_requests": len(history),
        "history": history,
    }

class GenerateAndSaveRequest(BaseModel):
    district: str
    season: str
    land_area_ha: float = Field(gt=0)
    budget_lkr: float = Field(ge=0)
    selling_month: date
    priority: str = "Balanced"
    selected_crops: Optional[list[str]] = None
    top_n: int = Field(default=5, ge=1, le=17)


@router.post("/generate-and-save", status_code=201)
def generate_and_save_recommendations(
    data: GenerateAndSaveRequest,
    request: Request,
    farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    try:
        generator = request.app.state.recommendation_generator

        result = generator(
            district=data.district.strip(),
            season=data.season.strip(),
            land_area_ha=data.land_area_ha,
            budget_lkr=data.budget_lkr,
            selling_month=data.selling_month.isoformat(),
            priority=data.priority,
            selected_crops=data.selected_crops,
            top_n=data.top_n
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except AttributeError:
        raise HTTPException(
            status_code=503,
            detail="AI recommendation service is unavailable."
        )

    recommendations = result.get("Recommendations", [])

    if hasattr(recommendations, "to_dict"):
        recommendations = recommendations.to_dict("records")

    if not recommendations:
        raise HTTPException(
            status_code=422,
            detail="No recommended crops available to save."
        )

    if not isinstance(recommendations, list):
        raise HTTPException(
            status_code=500,
            detail="Unexpected recommendation result format."
        )

    try:
        saved_request = RecommendationRequest(
            FarmerID=farmer.FarmerID,
            District=data.district.strip(),
            Season=data.season.strip(),
            LandAreaHa=Decimal(str(data.land_area_ha)),
            BudgetLKR=Decimal(str(data.budget_lkr)),
            SellingMonth=data.selling_month,
            Priority=data.priority
        )

        db.add(saved_request)
        db.flush()

        for rank, crop in enumerate(recommendations, start=1):
            db.add(
                CropRecommendation(
                    RequestID=saved_request.RequestID,
                    Crop=str(crop["Crop"]),
                    RankNumber=rank,
                    PredictedYieldKgHa=(
                        float(crop["Predicted_Yield_kg_ha"])
                        if crop.get("Predicted_Yield_kg_ha") is not None
                        else None
                    ),
                    PredictedPriceLKRKg=(
                        float(crop["Predicted_Price_LKR_per_kg"])
                        if crop.get("Predicted_Price_LKR_per_kg") is not None
                        else None
                    ),
                    ExpectedProfitLKR=(
                        float(crop["Expected_Profit_LKR"])
                        if crop.get("Expected_Profit_LKR") is not None
                        else None
                    ),
                    ROIPercent=(
                        float(crop["ROI_pct"])
                        if crop.get("ROI_pct") is not None
                        else None
                    ),
                    OverallRisk=crop.get("Overall_Risk"),
                    Eligibility=crop.get("Recommendation_Eligibility"),
                    EligibilityReason=crop.get("Eligibility_Reason")
                )
            )

        db.commit()

        return {
            "message": "AI recommendations generated and saved successfully.",
            "request_id": saved_request.RequestID,
            "farmer_id": farmer.FarmerID,
            "saved_crops": len(recommendations),
            "crop_names": [
                crop["Crop"] for crop in recommendations
            ]
        }

    except (SQLAlchemyError, KeyError, TypeError, ValueError) as error:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Unable to save generated recommendations."
        ) from error
