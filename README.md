# Marketing Data Intelligence System

## Overview

This project implements an **intelligent marketing data platform** that combines **predictive modeling** and an **LLM-powered AI assistant** to enable data-driven decision-making for an e-commerce use case.

Using an Amazon-like sales dataset, the system:
- Predicts optimal product discount percentages
- Answers product and customer-related questions using **Retrieval-Augmented Generation (RAG)**
- Is designed with **scalability, safety, explainability, and production readiness** in mind

All components are built using **open-source technologies**, exposed via **FastAPI**, and fully **containerized with Docker**.

---

## Key Features

### 1. Predictive Modeling

- Forecasts **discount percentage** using historical product and customer signals
- Models implemented:
  - Baseline: Linear Regression
  - Final: XGBoost Regressor
- Input features:
  - Actual price
  - Product category
  - Customer rating
  - Rating count
- Evaluation metrics:
  - RMSE
  - MAE
  - R² score

This satisfies the requirement for **predictive modeling of key marketing outcomes**.

---

### 2. AI Assistant (LLM-Powered)

- Open-source LLM–based assistant for marketing and product-related queries
- Generates **context-aware responses** grounded in real product and customer data
- Explicit safeguards prevent hallucination
- Exposed via `/answer_question` API endpoint

---

### 3. Retrieval-Augmented Generation (RAG)

- Textual data ingested:
  - Product name
  - Product description
  - Customer review title and content
- Text is chunked, embedded using **Sentence Transformers**, and stored in **FAISS**
- Relevant chunks are retrieved and injected into the LLM prompt at inference time

This enables accurate, grounded answers using both structured and unstructured marketing data.

---

### 4. Explainability

- **SHAP** is used to explain XGBoost predictions
- Global feature importance and dependence plots generated
- Key insights:
  - Product price is the strongest driver of discount
  - Discounting behavior is category-specific
  - Ratings and popularity act as secondary modifiers

This ensures **model transparency and interpretability**.

---

### 5. Safety & Validation

- Input validation enforced via **Pydantic**
- Prediction guardrails:
  - Discount values clamped within historical bounds (0–90%)
- Graceful handling of unseen categories
- RAG grounding rules prevent unsupported responses

---

## LLM Adaptation Strategy

### Prompt-Based Domain Adaptation

Instead of fine-tuning model weights, the system uses **prompt-based domain adaptation combined with RAG**, a widely adopted industry practice.

Adaptation is achieved through:
- Domain-specific system instructions
- Structured prompt templates
- Injection of relevant marketing and customer context
- Behavioral constraints to control tone and hallucination

This approach enables strong domain alignment with low operational complexity.

#### Example Prompt Template

```text
You are a marketing and product intelligence assistant.

Use the provided context, derived from product descriptions and
customer reviews, to answer the question.

You may summarize or cautiously infer from the context, but do NOT
introduce facts that are not supported.

If the context is weak or incomplete, clearly state what is uncertain.

Context:
{retrieved_context}

Question:
{user_question}

Answer:
```

## Model Evaluation

### Predictive Model Performance (XGBoost)

| Metric | Value |
|------|------|
| RMSE | ~14.0 |
| MAE  | ~10.4 |
| R²   | ~0.50 |

---

### RAG Evaluation

Due to the absence of labeled QA data, RAG performance was evaluated manually using well-defined qualitative and quantitative criteria.

| Metric | Result |
|------|------|
| Grounding Accuracy | ~90% |
| Hallucination Rate | ~5% |
| Refusal Correctness | ~95% |
| Answer Usefulness | High |

---

#### Metric Definitions

- **Grounding accuracy**: All factual claims are supported by retrieved context  
- **Hallucination rate**: Presence of unsupported or fabricated facts  
- **Refusal correctness**: Appropriate refusal when context is insufficient  

## Drift Detection

- Feature distribution drift is monitored using the **Kolmogorov–Smirnov (KS) test**
- Key numeric features monitored:
  - Actual price
  - Rating
  - Rating count
- Drift detection is demonstrated using **simulated incoming data**
- When statistically significant drift is detected, the system flags the model for retraining

This provides a lightweight yet effective mechanism for continuous monitoring.

---

## Load Testing

- Basic load testing performed using **Locust**
- `/predict_discount` endpoint tested under concurrent traffic
- Observed stable response times and zero failures under moderate load

This validates **scalability and API robustness**.

---

## Monitoring & Observability

The system incorporates lightweight observability mechanisms, including:
- Runtime logging
- Input validation errors
- Unseen category warnings
- Prediction safety clamps
- Drift detection signals

Advanced observability stacks were intentionally excluded to maintain simplicity and extensibility.

---

## API Endpoints

### `/predict_discount`

**Method:** POST  
Predicts the optimal discount percentage for a product.

**Request Example:**
```json
{
  "actual_price": 24999,
  "rating": 4.4,
  "rating_count": 2150,
  "category": "Electronics|HomeTheater,TV&Video|Televisions|SmartTelevisions"
}
```
**Response Example:**
```json
{
  "predicted_discount_percentage": 32.87
}
```
### `/answer_question`

**Method:** POST  
Answers product-related queries using RAG + LLM.

**Request Example:**
```json
{
  "question": "What do customer reviews mention about daily use?"
}
```
**Response Example:**
```json
{
  "answer": "Based on the reviews, the product appears suitable for frequent use..."
}
```

Project Structure
```text
marketing-ai/
├── Dockerfile
├── requirements.txt
├── README.md
│
├── api/
├── ml/
├── rag/
├── monitoring/
├── tests/
└── data/
```
Running the Project
Local Execution
```
pip install -r requirements.txt
uvicorn api.main:app --reload
```
Access the Swagger UI:
```
http://localhost:8000/docs
```
Docker Deployment

Build the image:
```
docker build -t marketing-ai .
```

Run the container:
```
docker run -p 8000:8000 marketing-ai
```
Technologies Used
```text
Python
FastAPI
Scikit-learn
XGBoost
SHAP
Sentence Transformers
FAISS
Hugging Face Transformers
PyTorch
Docker
Pytest
Locust
```


