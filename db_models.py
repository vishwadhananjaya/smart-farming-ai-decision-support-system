
from sqlalchemy import Column, Integer, String, DateTime, Numeric, Date, ForeignKey, UnicodeText
from sqlalchemy.orm import declarative_base
from sqlalchemy.sql import func

Base = declarative_base()


class Farmer(Base):
    __tablename__ = "Farmers"

    FarmerID = Column(Integer, primary_key=True, autoincrement=True)

    FullName = Column(String(100), nullable=False)

    Email = Column(String(255), unique=True, nullable=False)

    PasswordHash = Column(String(255), nullable=False)

    District = Column(String(100), nullable=True)

    CreatedAt = Column(
        DateTime,
        server_default=func.sysutcdatetime(),
        nullable=False
    )

class RecommendationRequest(Base):
    __tablename__ = "RecommendationRequests"

    RequestID = Column(
        Integer,
        primary_key=True,
        autoincrement=True
    )

    FarmerID = Column(
        Integer,
        ForeignKey("Farmers.FarmerID"),
        nullable=False
    )

    District = Column(String(100), nullable=False)

    Season = Column(String(20), nullable=False)

    LandAreaHa = Column(Numeric(12, 3), nullable=False)

    BudgetLKR = Column(Numeric(18, 2), nullable=False)

    SellingMonth = Column(Date, nullable=False)

    Priority = Column(String(30), nullable=False)

    CreatedAt = Column(
        DateTime,
        server_default=func.sysutcdatetime(),
        nullable=False
    )

class CropRecommendation(Base):
    __tablename__ = "CropRecommendations"

    RecommendationID = Column(
        Integer,
        primary_key=True,
        autoincrement=True
    )

    RequestID = Column(
        Integer,
        ForeignKey("RecommendationRequests.RequestID"),
        nullable=False
    )

    Crop = Column(String(100), nullable=False)

    RankNumber = Column(Integer, nullable=True)

    PredictedYieldKgHa = Column(Numeric(18, 2), nullable=True)

    PredictedPriceLKRKg = Column(Numeric(18, 2), nullable=True)

    ExpectedProfitLKR = Column(Numeric(18, 2), nullable=True)

    ROIPercent = Column(Numeric(12, 2), nullable=True)

    OverallRisk = Column(String(50), nullable=True)

    Eligibility = Column(String(50), nullable=True)

    EligibilityReason = Column(String, nullable=True)

    CreatedAt = Column(
        DateTime,
        server_default=func.sysutcdatetime(),
        nullable=False
    )

class ScenarioSimulation(Base):
    __tablename__ = "ScenarioSimulations"

    ScenarioID = Column(
        Integer,
        primary_key=True,
        autoincrement=True
    )

    RequestID = Column(
        Integer,
        ForeignKey("RecommendationRequests.RequestID"),
        nullable=False
    )

    ScenarioName = Column(String(150), nullable=True)

    PriceChangePct = Column(
        Numeric(10, 2),
        nullable=False,
        default=0
    )

    YieldChangePct = Column(
        Numeric(10, 2),
        nullable=False,
        default=0
    )

    CostChangePct = Column(
        Numeric(10, 2),
        nullable=False,
        default=0
    )

    LandAreaHa = Column(Numeric(12, 3), nullable=False)

    BudgetLKR = Column(Numeric(18, 2), nullable=False)

    ExpenseChangesJSON = Column(
        UnicodeText,
        nullable=True
    )


    CreatedAt = Column(
        DateTime,
        server_default=func.sysutcdatetime(),
        nullable=False
    )

class ScenarioResult(Base):
    __tablename__ = "ScenarioResults"

    ScenarioResultID = Column(
        Integer,
        primary_key=True,
        autoincrement=True
    )

    ScenarioID = Column(
        Integer,
        ForeignKey("ScenarioSimulations.ScenarioID"),
        nullable=False
    )

    Crop = Column(String(100), nullable=False)

    OriginalProfitLKR = Column(
        Numeric(18, 2),
        nullable=True
    )

    ScenarioProfitLKR = Column(
        Numeric(18, 2),
        nullable=True
    )

    ProfitChangeLKR = Column(
        Numeric(18, 2),
        nullable=True
    )

    ScenarioROIPercent = Column(
        Numeric(12, 2),
        nullable=True
    )

    ScenarioTotalCostLKR = Column(
        Numeric(18, 2),
        nullable=True
    )

    ScenarioRisk = Column(
        String(50),
        nullable=True
    )
