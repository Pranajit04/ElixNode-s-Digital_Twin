from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agent.core_agent import IndustrialAIAgent


app = FastAPI(title="ElixNode's Digital_Twin")
agent = None
agent_init_error = None


class SensorData(BaseModel):
    vibration: float
    bearing_temp: float
    load: float
    current: float
    acoustic: float


@app.on_event("startup")
def load_agent() -> None:
    global agent, agent_init_error
    try:
        agent = IndustrialAIAgent()
        agent_init_error = None
    except Exception as exc:  # pragma: no cover - startup guard
        agent = None
        agent_init_error = str(exc)


@app.get("/")
async def health() -> dict:
    return {
        "service": "ElixNode's Digital_Twin",
        "ready": agent is not None,
        "detail": agent_init_error or "Agent loaded",
    }


@app.post("/predict")
async def predict(data: SensorData) -> dict:
    if agent is None:
        raise HTTPException(status_code=503, detail=agent_init_error or "Agent not loaded")
    return agent.process_data(data.model_dump())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
