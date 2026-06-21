# main.py
from fastapi import FastAPI, HTTPException, status
import uvicorn

# Module imports from our local architectural files
from config import configure_cors
from schemas import ExpenseRequest, ExpenseResponse, ExtractedData
from nlp_engine import extract_financial_entities, calculate_semantic_match

app = FastAPI(
    title="Modular Expense Vector Engine",
    description="Microservice built explicitly to handle dynamic text classification."
)

# Apply our network rules to allow external browser connections
configure_cors(app)

@app.post("/api/parse_expense", response_model=ExpenseResponse, status_code=status.HTTP_200_OK)
async def parse_expense(payload: ExpenseRequest):
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Transcribed voice parameter cannot be empty.")

    # 1. Run deterministic string sanitation
    amount, currency, clean_text = extract_financial_entities(payload.text)
    
    # 2. Run spatial geometric vector evaluation 
    predicted_category, confidence_score = calculate_semantic_match(clean_text, payload.user_categories)
    
    # 3. Construct response object matching our explicit data schemas
    return ExpenseResponse(
        status="success",
        extracted_data=ExtractedData(
            raw_text=payload.text,
            clean_text=clean_text,
            amount=amount,
            currency=currency,
            predicted_category=predicted_category,
            confidence_score=round(confidence_score, 4)
        )
    )

if __name__ == "__main__":
    # Boot server locally on port 8000. Changes automatically reload code in real time.
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)