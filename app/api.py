"""HTTP API for the forecasting copilot. Run `make pipeline` first to create the data files."""
from functools import lru_cache

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent.agent import ask
from src.agent.tools import Toolbox

load_dotenv()
app = FastAPI(title="Demand Forecasting Copilot")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


@lru_cache
def toolbox() -> Toolbox:
    return Toolbox.load()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask")
def ask_endpoint(body: Question) -> dict:
    try:
        box = toolbox()
    except FileNotFoundError as err:
        raise HTTPException(
            status_code=503,
            detail="Data files are missing. Run `make pipeline` first.",
        ) from err
    return ask(body.question, box)
