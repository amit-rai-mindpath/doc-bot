from fastapi import FastAPI
from app.api import upload, query
from dotenv import load_dotenv


load_dotenv()
app = FastAPI(title="Doc Bot API")



app.include_router(upload.router, prefix="/upload", tags=["Upload"])
app.include_router(query.router, prefix="/query", tags=["Query"])

@app.get("/")
def root():
    return {"message": "Welcome to Doc Bot API"}
