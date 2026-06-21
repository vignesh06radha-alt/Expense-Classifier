# nlp_engine.py
import re
import numpy as np
from typing import List, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity
from config import embedding_model, SUPPORTED_CURRENCIES, NOISE_VERBS

# Dictionary dictionary mapping spoken text variables to real numbers
TEXT_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000
}

def parse_spoken_number(text_tokens: List[str]) -> Optional[float]:
    """Loops through words sequentially to convert text metrics like 'twenty' to standard floats."""
    total = 0.0
    current = 0.0
    found_any = False
    
    for token in text_tokens:
        clean_token = token.lower().strip()
        if clean_token in TEXT_NUMBERS:
            found_any = True
            val = TEXT_NUMBERS[clean_token]
            if clean_token in ["hundred", "thousand"]:
                current = (current if current != 0 else 1) * val
                total += current
                current = 0.0
            else:
                current += val
        else:
            if found_any and token not in ["and"]:
                break
                
    total += current
    return total if found_any else None

def extract_financial_entities(raw_text: str) -> Tuple[float, str, str]:
    """Isolates financial quantities and currencies, leaving a clean semantic phrase for vectoring."""
    normalized_text = raw_text.strip()
    tokens = normalized_text.split()
    
    # 1. Capture Currency via exact word boundary patterns
    currency_found = "UNKNOWN"
    for cur in SUPPORTED_CURRENCIES:
        if re.search(r'\b' + re.escape(cur) + r'\b', normalized_text, re.IGNORECASE):
            currency_found = cur.upper()
            break
            
    # 2. Extract Numbers via RegEx or verbal fallback loops
    numeric_match = re.search(r'\b\d+(?:\.\d+)?\b', normalized_text)
    amount_found = 0.0
    
    if numeric_match:
        amount_found = float(numeric_match.group(0))
        clean_text = re.sub(r'\b\d+(?:\.\d+)?\b', '', normalized_text, flags=re.IGNORECASE)
    else:
        spoken_amt = parse_spoken_number(tokens)
        if spoken_amt is not None and spoken_amt > 0:
            amount_found = spoken_amt
            clean_text_tokens = [t for t in tokens if t.lower() not in TEXT_NUMBERS]
            clean_text = " ".join(clean_text_tokens)
        else:
            clean_text = normalized_text

    # 3. Strip structural artifacts and punctuation
    for cur in SUPPORTED_CURRENCIES:
        clean_text = re.sub(r'\b' + re.escape(cur) + r'\b', '', clean_text, flags=re.IGNORECASE)
        
    for noise in NOISE_VERBS:
        clean_text = re.sub(noise, '', clean_text, flags=re.IGNORECASE)
        
    clean_text = re.sub(r'[^\w\s]', '', clean_text)
    clean_text = re.sub(r'\s+', ' ', clean_text).strip()
    
    if not clean_text:
        clean_text = "uncategorized purchase"

    return amount_found, currency_found, clean_text

def calculate_semantic_match(clean_text: str, categories: List[str]) -> Tuple[str, float]:
    """Projects text and categories into a geometric vector workspace to compute spatial similarities."""
    # Convert strings into numerical coordinates
    input_vector = embedding_model.encode([clean_text])
    category_vectors = embedding_model.encode(categories)
    
    # Calculate angular proximity scores
    similarities = cosine_similarity(input_vector, category_vectors)[0]
    
    best_match_idx = int(np.argmax(similarities))
    return categories[best_match_idx], float(similarities[best_match_idx])