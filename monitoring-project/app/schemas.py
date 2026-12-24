from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    features: list[float] = Field(
        ...,
        min_length=30,
        max_length=30,
        description="30 numeric input features"
    )


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    probability: float