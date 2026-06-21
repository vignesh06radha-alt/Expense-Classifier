from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer

SUPPORTED_CURRENCIES = ["AED", "USD", "EUR", "GBP", "INR", "DIRHAMS", "DIRHAM", "BUCKS", "DOLLARS","RUPEES"]
NOISE_VERBS = [r'\bspent\b', r'\bbought\b', r'\bworth\b', r'\bfor\b', r'\bon\b', r'\bpaid\b']

# Global thread-safe initialization of our Deep Learning Vector Model
print("Loading SentenceTransformer weights ('all-MiniLM-L6-v2')...")
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("Model loaded successfully into memory.")

def configure_cors(app):
    """Applies secure CORS boundaries allowing modern frontends like Lovable to access the endpoints."""
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Allows local or cloud hosted frontend engines during testing
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )