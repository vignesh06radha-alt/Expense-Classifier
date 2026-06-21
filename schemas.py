# schemas.py
from pydantic import BaseModel, Field
from typing import List

class ExpenseRequest(BaseModel):
    text: str = Field(..., description="The raw string transcription pulled out from the microphone.")
    user_categories: List[str] = Field(..., min_items=1, description="Dynamic array of active user labels.")

class ExtractedData(BaseModel):
    raw_text: str
    clean_text: str
    amount: float
    currency: str
    predicted_category: str
    confidence_score: float

class ExpenseResponse(BaseModel):
    status: str
    extracted_data: ExtractedData