from fastapi import APIRouter, UploadFile, File, HTTPException
import os
import shutil
import pandas as pd 
from pathlib import Path
from app.services.openai_service import store_document  # ✅ use embedding + Chroma

router = APIRouter()

UPLOAD_DIR = "data/uploads"
DOC_STORE = "data/latest_doc.txt"  

os.makedirs(UPLOAD_DIR, exist_ok=True)

@router.post("/")
async def upload_document(file: UploadFile = File(...)):
    try:
        file_path = os.path.join(UPLOAD_DIR, file.filename)

        # Save raw file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        text = ""

        # ✅ Handle TXT
        if file.filename.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()

        # ✅ Handle CSV
        elif file.filename.endswith(".csv"):
            df = pd.read_csv(file_path)
            text = df.to_string(index=False)

        else:
            raise HTTPException(
                status_code=400,
                detail="Only .txt and .csv files are supported right now"
            )

        # Save latest raw text
        Path(DOC_STORE).write_text(text, encoding="utf-8")

        # ✅ Store document into Chroma embeddings
        store_document(file.filename, text)

        return {
            "filename": file.filename,
            "status": "uploaded, processed, and stored in vector DB"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")
