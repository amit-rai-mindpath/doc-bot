from fastapi import APIRouter, Query, HTTPException
from app.services.openai_service import query_document

router = APIRouter()

@router.get("/")
async def ask_question(q: str = Query(..., description="Your question about the uploaded document")):
    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    # Use embeddings + Chroma to search and then ask GPT
    answer = query_document(q)
    return {"question": q, "answer": answer}
