from functools import lru_cache

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel

from src.agent.agent import ask
from src.agent.tools import Toolbox

load_dotenv()
app = FastAPI(title="Demand Forecasting Copilot")


class Question(BaseModel):
    question: str


@lru_cache
def toolbox() -> Toolbox:
    return Toolbox.load()


@app.post("/ask")
def ask_endpoint(body: Question) -> dict:
    return ask(body.question, toolbox())
