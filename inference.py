"""Inference script for SRE Incident Debugging Environment using OpenAI client."""

import os
import json
import sys
from typing import Dict, Any, List
from openai import OpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sre_env import SREEnv


# ------------------ OpenAI Setup ------------------

def get_openai_client() -> OpenAI:
    api_base = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
    hf_token = os.getenv("HF_TOKEN")

    api_key = hf_token if hf_token else os.getenv("OPENAI_API_KEY", "dummy")

    return OpenAI(
        api_key=api_key,
        base_url=api_base,
    )


def get_model_name() -> str:
    return os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")


# ------------------ Decision Logic ------------------

def decide_action(client: OpenAI, model: str, state: Dict[str, Any]) -> str:
    action_space = state.get(
        "action_space",
        [
            "check_logs",
            "fix_env_variable",
            "restart_service",
            "scale_service",
            "rollback_deployment",
        ],
    )

    symptom = state.get("symptom", "Unknown")
    logs = state.get("logs", [])
    metrics = state.get("metrics", {})
    description = state.get("description", "")

    prompt = f"""You are an SRE debugging an incident.

    IMPORTANT:
    - Do NOT repeat the same action unnecessarily.
    - Progress toward resolving the issue.
    - If logs are already checked, take corrective action.

    Task: {description}
    Symptom: {symptom}
    Metrics: {json.dumps(metrics)}

    Logs:
    {chr(10).join(logs[-5:])}

    Available Actions: {", ".join(action_space)}

    Return ONLY the best NEXT action that moves toward fixing the issue.
    """

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert SRE."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=20,
            temperature=0.0,
        )

        action = (response.choices[0].message.content or "").strip().lower()

        for valid_action in action_space:
            if valid_action in action or action in valid_action:
                return valid_action

        return action_space[0]

    except Exception:
        return action_space[0]


# ------------------ Inference Runner ------------------

def run_inference(task: str) -> Dict[str, Any]:
    env = SREEnv(task=task)
    client = get_openai_client()
    model = get_model_name()

    # REQUIRED START LOG
    print(f"[START] task={task} env=sre_env model={model}", flush=True)

    state = env.reset(task=task)

    done = False
    step_num = 0
    rewards: List[float] = []

    try:
        while not done and step_num < 10:
            step_num += 1

            action = decide_action(
                client,
                model,
                {
                    "action_space": env.get_action_space(),
                    "symptom": state.get("symptom"),
                    "logs": state.get("logs", []),
                    "metrics": state.get("metrics", {}),
                    "description": state.get("description"),
                },
            )

            state, reward, done, info = env.step(action)
            rewards.append(reward)

            error = info.get("error", None) if isinstance(info, dict) else None
            error_val = error if error else "null"

            # REQUIRED STEP LOG
            print(
                f"[STEP] step={step_num} action={action} reward={reward:.2f} done={str(done).lower()} error={error_val}",
                flush=True,
            )

            if done:
                break

        score = env.get_score()
        success = env.is_success()

    except Exception as e:
        score = 0.0
        success = False
        print(f"[STEP] step={step_num} action=error reward=0.00 done=true error={str(e)}", flush=True)

    finally:
        rewards_str = ",".join(f"{r:.2f}" for r in rewards)
        print(
            f"[END] success={str(success).lower()} steps={step_num} score={score:.3f} rewards={rewards_str}",
            flush=True,
        )

    return {
        "task": task,
        "success": success,
        "steps": step_num,
        "score": score,
        "rewards": rewards,
    }


# ------------------ Entry Point ------------------

def main():
    task = os.getenv("TASK", "easy_bad_env_var")
    run_inference(task)


if __name__ == "__main__":
    main()