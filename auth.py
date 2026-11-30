
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError
from argon2 import PasswordHasher

from backend.database import get_db
from backend.db_models import Farmer
from argon2.exceptions import VerifyMismatchError, VerificationError
from backend.security import create_access_token

from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from backend.security import verify_access_token
router = APIRouter(
    prefix="/api/auth",
    tags=["Farmer Authentication"]
)

password_hasher = PasswordHasher()


class FarmerRegistration(BaseModel):
    full_name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    district: str | None = Field(default=None, max_length=100)


class FarmerResponse(BaseModel):
    farmer_id: int
    full_name: str
    email: str
    district: str | None
    message: str


@router.post(
    "/register",
    response_model=FarmerResponse,
    status_code=status.HTTP_201_CREATED
)
def register_farmer(
    farmer_data: FarmerRegistration,
    db: Session = Depends(get_db)
):
    email = str(farmer_data.email).lower()

    existing_farmer = (
        db.query(Farmer)
        .filter(Farmer.Email == email)
        .first()
    )

    if existing_farmer:
        raise HTTPException(
            status_code=409,
            detail="This email address is already registered."
        )

    hashed_password = password_hasher.hash(
        farmer_data.password
    )

    new_farmer = Farmer(
        FullName=farmer_data.full_name.strip(),
        Email=email,
        PasswordHash=hashed_password,
        District=farmer_data.district
    )

    try:
        db.add(new_farmer)
        db.commit()
        db.refresh(new_farmer)

    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="This email address is already registered."
        )

    return FarmerResponse(
        farmer_id=new_farmer.FarmerID,
        full_name=new_farmer.FullName,
        email=new_farmer.Email,
        district=new_farmer.District,
        message="Farmer registered successfully!"
    )


class FarmerLogin(BaseModel):
    email: EmailStr
    password: str



class FarmerLoginResponse(BaseModel):
    farmer_id: int
    full_name: str
    email: str
    district: str | None
    access_token: str
    token_type: str
    message: str



@router.post(
    "/login",
    response_model=FarmerLoginResponse
)
def login_farmer(
    login_data: FarmerLogin,
    db: Session = Depends(get_db)
):
    email = str(login_data.email).lower()

    farmer = (
        db.query(Farmer)
        .filter(Farmer.Email == email)
        .first()
    )

    invalid_credentials = HTTPException(
        status_code=401,
        detail="Invalid email or password."
    )

    if farmer is None:
        raise invalid_credentials

    try:
        password_hasher.verify(
            farmer.PasswordHash,
            login_data.password
        )

    except (VerifyMismatchError, VerificationError):
        raise invalid_credentials

   
    access_token = create_access_token(farmer.FarmerID)

    return FarmerLoginResponse(
        farmer_id=farmer.FarmerID,
        full_name=farmer.FullName,
        email=farmer.Email,
        district=farmer.District,
        access_token=access_token,
        token_type="bearer",
        message="Login successful!"
    )

bearer_scheme = HTTPBearer()


def get_current_farmer(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: Session = Depends(get_db)
):
    farmer_id = verify_access_token(credentials.credentials)

    if farmer_id is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired access token.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    farmer = db.get(Farmer, farmer_id)

    if farmer is None:
        raise HTTPException(
            status_code=401,
            detail="Farmer account not found.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    return farmer


@router.get("/me")
def get_farmer_profile(
    current_farmer: Farmer = Depends(get_current_farmer)
):
    return {
        "farmer_id": current_farmer.FarmerID,
        "full_name": current_farmer.FullName,
        "email": current_farmer.Email,
        "district": current_farmer.District
    }
