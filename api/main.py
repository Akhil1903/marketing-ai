import joblib
import pandas as pd
from fastapi import FastAPI

from api.schemas import (
    DiscountPredictionRequest,
    DiscountPredictionResponse
)

from rag.retriever import Retriever
from rag.llm import LLM
from api.schemas import QuestionRequest, QuestionResponse

retriever = Retriever()
llm = LLM()


MODEL_PATH = "ml/xgboost_model.joblib"

app = FastAPI(
    title="Marketing Data Intelligence API",
    description="Predicts optimal product discount percentage",
    version="1.0.0"
)

MAX_DISCOUNT = 90.0
MIN_DISCOUNT = 0.0

# Load model ONCE at startup
model = joblib.load(MODEL_PATH)

@app.post(
    "/predict_discount",
    response_model=DiscountPredictionResponse
)
def predict_discount(request: DiscountPredictionRequest):
    """
    Predict discount percentage for a product.
    """
    encoder = (
        model.named_steps["preprocessor"]
             .transformers_[1][1]
             .named_steps["onehot"]
    )

    known_categories = set(encoder.categories_[0])

    if request.category not in known_categories:
        print(f"[WARN] Unseen category received: {request.category}")
        
    input_df = pd.DataFrame([{
        "actual_price": request.actual_price,
        "rating": request.rating,
        "rating_count": request.rating_count,
        "category": request.category
    }])

    prediction = model.predict(input_df)[0]
    prediction = max(MIN_DISCOUNT, min(MAX_DISCOUNT, prediction))

    return DiscountPredictionResponse(
        predicted_discount_percentage=round(float(prediction), 2)
    )

@app.post("/answer_question", response_model=QuestionResponse)
def answer_question(request: QuestionRequest):
    print('in answer question')
    docs = retriever.retrieve(request.question)
    context = "\n".join(docs)
    # print(context)
    answer = llm.generate(context, request.question)

    return QuestionResponse(answer=answer)
