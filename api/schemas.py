from pydantic import BaseModel, Field, validator

class DiscountPredictionRequest(BaseModel):
    actual_price: float = Field(..., gt=0, lt=500000, example=1999.0)
    rating: float = Field(..., ge=0, le=5, example=4.3)
    rating_count: int = Field(..., ge=0, example=1245)
    category: str = Field(..., min_length=3)

    @validator("category")
    def category_must_not_be_empty(cls, v):
        if not v.strip():
            raise ValueError("Category cannot be empty")
        return v
        
class DiscountPredictionResponse(BaseModel):
    predicted_discount_percentage: float = Field(
        ...,
        example=32.5,
        description="Predicted optimal discount percentage"
    )

class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=5)

class QuestionResponse(BaseModel):
    answer: str
