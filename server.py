"""FastAPI server for SRE Incident Debugging Environment."""

import os
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

from sre_env import SREEnv


app = FastAPI(title="SRE Incident Debugging Environment", version="1.0.0")
env: Optional[SREEnv] = None


class ResetRequest(BaseModel):
    task: Optional[str] = None
    seed: Optional[int] = None


class StepRequest(BaseModel):
    action: str


class StateResponse(BaseModel):
    task: Optional[str] = None
    description: Optional[str] = None
    step: int = 0
    symptom: Optional[str] = None
    root_cause: Optional[str] = None
    logs: List[str] = []
    service_status: str = "unknown"
    metrics: Dict[str, Any] = {}
    last_action: Optional[str] = None
    action_history: List[str] = []
    done: bool = False
    available_actions: List[str] = []


class StepResponse(BaseModel):
    observation: Dict[str, Any]
    reward: float
    done: bool
    info: Dict[str, Any]
    score: float


@app.on_event("startup")
async def startup_event():
    global env
    env = SREEnv()


@app.get("/")
async def root():
    return {
        "name": "SRE Incident Debugging Environment",
        "version": "1.0.0",
        "endpoints": ["/reset", "/step", "/state", "/health"],
    }


@app.post("/reset", response_model=StateResponse)
async def reset(request: Optional[ResetRequest] = None):
    global env

    if env is None:
        env = SREEnv()

    task = request.task if request else None

    if task and task not in env.get_available_tasks():
        raise HTTPException(
            status_code=400,
            detail=f"Invalid task. Available: {env.get_available_tasks()}",
        )

    state = env.reset(task_name=task)

    return StateResponse(
        task=state.get("task"),
        description=state.get("description"),
        step=state.get("step", 0),
        symptom=state.get("symptom"),
        root_cause=state.get("root_cause"),
        logs=state.get("logs", []),
        service_status=state.get("service_status", "unknown"),
        metrics=state.get("metrics", {}),
        last_action=state.get("last_action"),
        action_history=state.get("action_history", []),
        done=state.get("done", False),
        available_actions=env.get_action_space(),
    )


@app.post("/step", response_model=StepResponse)
async def step(request: StepRequest):
    global env

    if env is None:
        raise HTTPException(
            status_code=400, detail="Environment not initialized. Call /reset first."
        )

    valid_actions = env.get_action_space()
    if request.action not in valid_actions:
        raise HTTPException(
            status_code=400, detail=f"Invalid action. Available: {valid_actions}"
        )

    observation, reward, done, info = env.step(request.action)
    score = env.get_score()

    return StepResponse(
        observation=observation,
        reward=round(reward, 2),
        done=done,
        info=info,
        score=round(score, 2),
    )


@app.get("/state", response_model=StateResponse)
async def get_state():
    global env

    if env is None:
        raise HTTPException(
            status_code=400, detail="Environment not initialized. Call /reset first."
        )

    state = env._get_observation()

    return StateResponse(
        task=state.get("task"),
        description=state.get("description"),
        step=state.get("step", 0),
        symptom=state.get("symptom"),
        root_cause=state.get("root_cause"),
        logs=state.get("logs", []),
        service_status=state.get("service_status", "unknown"),
        metrics=state.get("metrics", {}),
        last_action=state.get("last_action"),
        action_history=state.get("action_history", []),
        done=state.get("done", False),
        available_actions=env.get_action_space(),
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/metrics")
async def metrics():
    global env

    if env is None:
        return {"current_task": None, "score": 0.0, "success": False}

    return {
        "current_task": env.current_task.name if env.current_task else None,
        "step": env.step_count,
        "score": env.get_score(),
        "success": env.success,
    }


def main():
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 7860))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
