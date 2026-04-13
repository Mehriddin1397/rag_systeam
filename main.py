from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_engine import RAGEngine

app = FastAPI(title="RAG API - PDF Assistant")

# Dastur xotirasida bitta instansiya yaratamiz
rag = RAGEngine()

# So'rovlar uchun sxema (Validation)
class QuestionRequest(BaseModel):
    query: str

@app.on_event("startup")
def startup_event():
    """Server yonganda bazani va modelni avtomatik xotiraga yuklaydi."""
    db_status = rag.initialize_db()
    if db_status:
        rag.initialize_llm()
    else:
        print("DIQQAT: Baza yaratilmadi. PDF fayllar yo'q bo'lishi mumkin.")

@app.get("/")
def read_root():
    return {"status": "success", "message": "RAG API Server ishlamoqda."}

@app.post("/ask")
def ask_question(request: QuestionRequest):
    try:
        javob = rag.ask(request.query)
        return {
            "query": request.query,
            "response": javob
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))