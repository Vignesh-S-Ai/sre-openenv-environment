"""FastAPI server for SRE Incident Debugging Environment."""

import os
import json
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn

from sre_env import SREEnv


app = FastAPI(title="SRE Incident Debugging Environment", version="1.0.0")

env: Optional[SREEnv] = None


class ResetRequest(BaseModel):
    task: Optional[str] = Field(None, description="Task to run (optional)")
    seed: Optional[int] = Field(None, description="Random seed (optional)")


class StepRequest(BaseModel):
    action: str = Field(..., description="Action to execute")


class StateResponse(BaseModel):
    task: Optional[str] = None
    description: Optional[str] = None
    step: int = 0
    symptom: Optional[str] = None
    root_cause: Optional[str] = None
    logs: list = []
    service_status: str = "unknown"
    metrics: Dict[str, Any] = {}
    last_action: Optional[str] = None
    action_history: list = []
    done: bool = False
    available_actions: list = []


class StepResponse(BaseModel):
    observation: Dict[str, Any]
    reward: float
    done: bool
    info: Dict[str, Any]
    score: float


@app.on_event("startup")
async def startup_event():
    """Initialize environment on startup."""
    global env
    env = SREEnv()


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "SRE Incident Debugging Environment",
        "version": "1.0.0",
        "endpoints": ["/reset", "/step", "/state"],
    }


@app.post("/reset", response_model=StateResponse)
async def reset(request: Optional[ResetRequest] = None):
    """Reset the environment."""
    global env

    if env is None:
        env = SREEnv()

    task = request.task if request else None
    seed = request.seed if request else None

    if task and task not in ["easy_bad_env_var", "medium_cascade", "hard_phantom_leak"]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid task. Available: {['easy_bad_env_var', 'medium_cascade', 'hard_phantom_leak']}",
        )

    state = env.reset(task=task)

    response = StateResponse(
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

    return response


@app.post("/step", response_model=StepResponse)
async def step(request: StepRequest):
    """Execute an action in the environment."""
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

    response = StepResponse(
        observation={
            "task": observation.get("task"),
            "step": observation.get("step"),
            "symptom": observation.get("symptom"),
            "logs": observation.get("logs", []),
            "service_status": observation.get("service_status"),
            "metrics": observation.get("metrics", {}),
            "last_action": observation.get("last_action"),
            "action_history": observation.get("action_history", []),
            "done": observation.get("done", done),
            "available_actions": valid_actions,
        },
        reward=round(reward, 2),
        done=done,
        info={
            "task": info.get("task"),
            "step": info.get("step"),
            "action": info.get("action"),
            "reward": round(info.get("reward", 0.0), 2),
            "max_steps": info.get("max_steps"),
        },
        score=round(score, 2),
    )

    return response


@app.get("/state", response_model=StateResponse)
async def get_state():
    """Get current environment state."""
    global env

    if env is None:
        raise HTTPException(
            status_code=400, detail="Environment not initialized. Call /reset first."
        )

    state = env.state()
    valid_actions = env.get_action_space()

    response = StateResponse(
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
        available_actions=valid_actions,
    )

    return response


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/metrics")
async def metrics():
    """Get environment metrics."""
    global env

    if env is None:
        return {"total_tasks": 0, "episodes_completed": 0}

    return {
        "current_task": env.task_name,
        "current_step": env.current_step,
        "score": env.get_score(),
        "is_success": env.is_success(),
    }


def main():
    """Run the FastAPI server."""
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "7860"))

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
