"""Pydantic request/response schemas. Field names and categories match the UCI dataset exactly."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Job = Literal["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
              "self-employed", "services", "student", "technician", "unemployed", "unknown"]
Marital = Literal["divorced", "married", "single"]
Education = Literal["primary", "secondary", "tertiary", "unknown"]
YesNo = Literal["yes", "no"]
Contact = Literal["cellular", "telephone", "unknown"]
Month = Literal["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
Poutcome = Literal["failure", "other", "success", "unknown"]


class CustomerInput(BaseModel):
    """A customer as known BEFORE the call. `duration` is intentionally not accepted (data leakage)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "age": 35, "job": "management", "marital": "married", "education": "tertiary",
                "default": "no", "balance": 1500, "housing": "no", "loan": "no", "contact": "cellular",
                "day": 15, "month": "may", "campaign": 2, "pdays": -1, "previous": 0, "poutcome": "unknown",
            }
        },
    )

    age: int = Field(..., ge=18, le=100, description="Age in years")
    job: Job
    marital: Marital
    education: Education
    default: YesNo = Field(..., description="Has credit in default?")
    balance: int = Field(..., ge=-100000, le=1000000, description="Average yearly balance, euros")
    housing: YesNo = Field(..., description="Has housing loan?")
    loan: YesNo = Field(..., description="Has personal loan?")
    contact: Contact = Field(..., description="Contact communication type")
    day: int = Field(..., ge=1, le=31, description="Day of month of the last contact")
    month: Month = Field(..., description="Month of the last contact")
    campaign: int = Field(..., ge=1, le=100, description="Contacts in this campaign (incl. this one)")
    pdays: int = Field(..., ge=-1, le=1000, description="Days since previous campaign contact; -1 = never contacted")
    previous: int = Field(..., ge=0, le=300, description="Contacts before this campaign")
    poutcome: Poutcome = Field(..., description="Outcome of the previous campaign")

    @model_validator(mode="after")
    def check_consistency(self):
        # In the real dataset pdays == -1 holds exactly when previous == 0 (100% of 45,211 rows).
        if (self.pdays == -1) != (self.previous == 0):
            raise ValueError("pdays must be -1 if and only if previous is 0 (client never contacted before)")
        return self


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="1 = predicted to subscribe, 0 = not")
    prediction_label: Literal["yes", "no"]
    subscription_probability: float = Field(..., ge=0, le=1)
    decision_threshold: float
    priority_tier: Literal["High", "Medium", "Low"]
    recommendation: str
    model_name: str


class HealthResponse(BaseModel):
    status: Literal["healthy", "unhealthy"]
    model_loaded: bool
    model_name: str | None = None
