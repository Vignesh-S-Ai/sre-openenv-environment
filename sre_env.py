"""SRE Incident Debugging Environment for OpenEnv"""

import numpy as np
from typing import Dict, Any, Tuple, List, Optional
from dataclasses import dataclass, field


@dataclass
class TaskConfig:
    name: str
    description: str
    correct_action: str
    partial_actions: List[str]
    symptom: str
    root_cause: str
    solution: str
    max_steps: int = 5


TASKS = {
    "easy_bad_env_var": TaskConfig(
        name="easy_bad_env_var",
        description="Environment variable misconfiguration causing service failure",
        correct_action="fix_env_variable",
        partial_actions=["check_logs"],
        symptom="Service returning 500 errors",
        root_cause="DATABASE_URL points to wrong endpoint",
        solution="Fix DATABASE_URL to correct value",
        max_steps=5,
    ),
    "medium_cascade": TaskConfig(
        name="medium_cascade",
        description="Cascading failure from overloaded service",
        correct_action="scale_service",
        partial_actions=["check_logs", "restart_service"],
        symptom="High latency and timeouts across services",
        root_cause="Service pods at 100% CPU utilization",
        solution="Scale up service replicas",
        max_steps=5,
    ),
    "hard_phantom_leak": TaskConfig(
        name="hard_phantom_leak",
        description="Memory leak requiring deployment rollback",
        correct_action="rollback_deployment",
        partial_actions=["check_logs", "restart_service"],
        symptom="Gradual memory increase leading to OOM kills",
        root_cause="Memory leak introduced in latest deployment",
        solution="Rollback to previous stable deployment",
        max_steps=5,
    ),
}


class SREEnv:
    """SRE Incident Debugging Environment for OpenEnv compatibility."""

    metadata = {
        "name": "sre_incident_debugging",
        "version": "1.0.0",
        "action_space": [
            "check_logs",
            "fix_env_variable",
            "restart_service",
            "scale_service",
            "rollback_deployment",
        ],
        "observation_space": [
            "task",
            "step",
            "symptom",
            "logs",
            "service_status",
            "metrics",
        ],
    }

    def __init__(self, task: Optional[str] = None, seed: Optional[int] = None):
        self.task_name = task
        self._rng = np.random.default_rng(seed)
        self.current_task: Optional[TaskConfig] = None
        self.current_step = 0
        self.action_history: List[str] = []
        self.reward_history: List[float] = []
        self._state: Dict[str, Any] = {}
        self._done = False

    def reset(self, task: Optional[str] = None) -> Dict[str, Any]:
        """Reset environment and optionally set a new task."""
        if task is not None:
            self.task_name = task

        if self.task_name is None:
            self.task_name = self._rng.choice(list(TASKS.keys()))

        if self.task_name not in TASKS:
            raise ValueError(
                f"Unknown task: {self.task_name}. Available: {list(TASKS.keys())}"
            )

        self.current_task = TASKS[self.task_name]
        self.current_step = 0
        self.action_history = []
        self.reward_history = []
        self._done = False

        self._state = self._generate_initial_state()
        return self.state()

    def step(self, action: str) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Execute an action and return (observation, reward, done, info)."""
        if self._done:
            return self.state(), 0.0, True, {"error": "Episode already done"}

        if self.current_task is None:
            return (
                self.state(),
                0.0,
                True,
                {"error": "Environment not initialized. Call reset() first."},
            )

        self.current_step += 1
        self.action_history.append(action)

        reward = self._calculate_reward(action)
        self.reward_history.append(reward)

        self._update_state(action)

        if self.current_step >= self.current_task.max_steps:
            self._done = True

        info = {
            "task": self.task_name,
            "step": self.current_step,
            "action": action,
            "reward": reward,
            "max_steps": self.current_task.max_steps,
        }

        return self.state(), reward, self._done, info

    def state(self) -> Dict[str, Any]:
        """Return current state/observation."""
        return self._state.copy() if self._state else {}

    def _generate_initial_state(self) -> Dict[str, Any]:
        """Generate initial state for the current task."""
        task = self.current_task

        logs = self._generate_logs()

        return {
            "task": task.name,
            "description": task.description,
            "step": 0,
            "symptom": task.symptom,
            "root_cause": task.root_cause,
            "logs": logs,
            "service_status": "degraded",
            "metrics": {
                "cpu_percent": 85,
                "memory_percent": 70,
                "error_rate": 15.5,
                "latency_p99_ms": 2500,
            },
            "last_action": None,
            "action_history": [],
            "done": False,
        }

    def _generate_logs(self) -> List[str]:
        """Generate simulated log entries based on task."""
        logs = [
            f"[{self._timestamp()}] INFO: Service started",
            f"[{self._timestamp()}] WARN: Health check failed",
            f"[{self._timestamp()}] ERROR: Connection timeout",
        ]

        if self.task_name == "easy_bad_env_var":
            logs.append(f"[{self._timestamp()}] ERROR: Failed to connect to database")
            logs.append(
                f"[{self._timestamp()}] ERROR: DATABASE_URL={self._get_env_var()}"
            )
        elif self.task_name == "medium_cascade":
            logs.append(f"[{self._timestamp()}] WARN: High CPU usage detected")
            logs.append(f"[{self._timestamp()}] ERROR: Request queue full")
        elif self.task_name == "hard_phantom_leak":
            logs.append(f"[{self._timestamp()}] WARN: Memory usage increasing")
            logs.append(f"[{self._timestamp()}] ERROR: OOM killer invoked")

        return logs

    def _timestamp(self) -> str:
        """Generate a fake timestamp."""
        hours = self._rng.integers(10, 14)
        mins = self._rng.integers(0, 60)
        secs = self._rng.integers(0, 60)
        return f"2026-04-08 {hours:02d}:{mins:02d}:{secs:02d}"

    def _get_env_var(self) -> str:
        """Get the problematic environment variable."""
        if self.task_name == "easy_bad_env_var":
            return "postgresql://wrong-host:5432/db"
        return "unknown"

    def _calculate_reward(self, action: str) -> float:
        """Calculate reward based on action correctness."""
        task = self.current_task

        if action == task.correct_action:
            return 1.0

        if action in task.partial_actions:
            return 0.5

        return 0.0

    def _update_state(self, action: str) -> None:
        """Update state after an action."""
        self._state["step"] = self.current_step
        self._state["last_action"] = action
        self._state["action_history"] = self.action_history.copy()
        self._state["done"] = self._done

        if action == "check_logs":
            self._state["logs"].append(
                f"[{self._timestamp()}] INFO: Log analysis requested"
            )
            self._state["logs"].append(
                f"[{self._timestamp()}] INFO: Found relevant entries"
            )

        elif action == "fix_env_variable":
            if self.task_name == "easy_bad_env_var":
                self._state["service_status"] = "healthy"
                self._state["metrics"]["error_rate"] = 0.1
                self._state["logs"].append(
                    f"[{self._timestamp()}] INFO: Environment variable fixed"
                )
            else:
                self._state["logs"].append(
                    f"[{self._timestamp()}] WARN: Env var not relevant to issue"
                )

        elif action == "restart_service":
            self._state["metrics"]["cpu_percent"] = max(
                20, self._state["metrics"]["cpu_percent"] - 30
            )
            self._state["logs"].append(f"[{self._timestamp()}] INFO: Service restarted")
            if self.task_name == "hard_phantom_leak":
                self._state["metrics"]["memory_percent"] = 50
                self._state["logs"].append(
                    f"[{self._timestamp()}] WARN: Memory reset but leak persists"
                )

        elif action == "scale_service":
            if self.task_name == "medium_cascade":
                self._state["service_status"] = "healthy"
                self._state["metrics"]["cpu_percent"] = 40
                self._state["metrics"]["latency_p99_ms"] = 150
                self._state["logs"].append(
                    f"[{self._timestamp()}] INFO: Service scaled up"
                )
            else:
                self._state["logs"].append(
                    f"[{self._timestamp()}] WARN: Scaling not needed"
                )

        elif action == "rollback_deployment":
            if self.task_name == "hard_phantom_leak":
                self._state["service_status"] = "healthy"
                self._state["metrics"]["memory_percent"] = 45
                self._state["logs"].append(
                    f"[{self._timestamp()}] INFO: Deployment rolled back"
                )
            else:
                self._state["logs"].append(
                    f"[{self._timestamp()}] WARN: Rollback not necessary"
                )

    def get_action_space(self) -> List[str]:
        """Return available actions."""
        return self.metadata["action_space"].copy()

    def get_observation_space(self) -> List[str]:
        """Return observation keys."""
        return self.metadata["observation_space"].copy()

    def get_score(self) -> float:
        """Calculate normalized score [0, 1]."""
        if not self.reward_history:
            return 0.0

        total_possible = len(self.reward_history) * 1.0
        if total_possible == 0:
            return 0.0

        earned = sum(self.reward_history)
        max_earned = len(self.reward_history)

        return earned / max_earned if max_earned > 0 else 0.0

    def is_success(self) -> bool:
        """Check if episode was successful (got correct action at some point)."""
        return 1.0 in self.reward_history

    def render(self) -> str:
        """Render current state as string."""
        return f"Task: {self.task_name}, Step: {self.current_step}, Status: {self._state.get('service_status', 'unknown')}"
