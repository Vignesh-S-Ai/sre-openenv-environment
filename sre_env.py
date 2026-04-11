"""SRE Incident Debugging Environment for OpenEnv - Schema Alignment Upgrade"""

import numpy as np
import random
from typing import Dict, Any, Tuple, List, Optional
from dataclasses import dataclass


@dataclass
class TaskConfig:
    name: str
    symptom: str
    root_cause: str
    correct_action: str
    partial_actions: List[str]
    description: str


AVAILABLE_TASKS = [
    TaskConfig(
        name="db_host_mismatch",
        symptom="Service 500 errors, 'Connection refused' in logs",
        root_cause="DB_HOST env var points to staging instead of production",
        correct_action="fix_env_variable",
        partial_actions=["check_logs", "check_metrics"],
        description="Database connection failure due to misconfiguration"
    ),
    TaskConfig(
        name="cpu_saturation",
        symptom="P99 latency > 5s, high CPU usage metrics",
        root_cause="Traffic spike exceeding single-node capacity",
        correct_action="scale_service",
        partial_actions=["check_metrics", "restart_service"],
        description="Performance degradation under heavy load"
    ),
    TaskConfig(
        name="memory_leak_v2",
        symptom="Gradual RAM increase, eventual OOMKills",
        root_cause="New release introduced a non-closing file handle leak",
        correct_action="rollback_deployment",
        partial_actions=["check_logs", "restart_service"],
        description="Memory leak in latest deployment"
    ),
    TaskConfig(
        name="disk_exhaustion",
        symptom="Cannot write to /var/log, 100% disk usage",
        root_cause="Log rotation failed, filling up the root partition",
        correct_action="cleanup_disk",
        partial_actions=["check_logs", "check_metrics"],
        description="Disk space exhaustion preventing operations"
    ),
    TaskConfig(
        name="expired_cert",
        symptom="HTTPS handshake failures, client timeouts",
        root_cause="Let's Encrypt certificate expired 2 hours ago",
        correct_action="renew_certificate",
        partial_actions=["check_logs", "fix_config"],
        description="SSL/TLS certificate expiration"
    ),
    TaskConfig(
        name="firewall_block",
        symptom="Internal services cannot reach the Auth service",
        root_cause="Security group rule deleted by mistake",
        correct_action="update_firewall",
        partial_actions=["check_logs", "fix_config"],
        description="Network connectivity blocked by firewall"
    ),
    TaskConfig(
        name="db_pool_exhaustion",
        symptom="Timeout waiting for connection from pool",
        root_cause="Connection pool size (10) too small for 100 threads",
        correct_action="increase_resources",
        partial_actions=["check_metrics", "restart_service"],
        description="Database connection pool starvation"
    ),
    TaskConfig(
        name="config_syntax_error",
        symptom="Service crashes on startup (CrashLoopBackOff)",
        root_cause="Invalid YAML syntax in application.yaml",
        correct_action="fix_config",
        partial_actions=["check_logs", "rollback_deployment"],
        description="Malformed configuration file"
    ),
    TaskConfig(
        name="redis_eviction_storm",
        symptom="High cache miss rate, DB load spiking",
        root_cause="Redis maxmemory reached with 'noeviction' policy",
        correct_action="clear_cache",
        partial_actions=["check_metrics", "increase_resources"],
        description="Redis memory full causing cascading failure"
    ),
    TaskConfig(
        name="k8s_cpu_throttling",
        symptom="Periodic latency spikes, CPU usage at limit",
        root_cause="K8s CPU limit set too low for bursty workloads",
        correct_action="increase_resources",
        partial_actions=["check_metrics", "fix_config"],
        description="Kubernetes resource throttling"
    ),
    TaskConfig(
        name="zombie_threads",
        symptom="Service becomes unresponsive but process is alive",
        root_cause="Thread leak in background task processor",
        correct_action="restart_service",
        partial_actions=["check_logs", "check_metrics"],
        description="Unresponsive service due to thread exhaustion"
    ),
    TaskConfig(
        name="upstream_latency",
        symptom="Slow response times from payment gateway",
        root_cause="Third-party API experiencing degradation",
        correct_action="fix_config",
        partial_actions=["check_logs", "scale_service"],
        description="Upstream dependency performance issue"
    ),
    TaskConfig(
        name="iam_perm_denied",
        symptom="403 Forbidden when accessing S3 buckets",
        root_cause="Service account missing 's3:GetItem' permission",
        correct_action="fix_config",
        partial_actions=["check_logs", "fix_env_variable"],
        description="Cloud permission/IAM misconfiguration"
    ),
    TaskConfig(
        name="kafka_consumer_lag",
        symptom="Data appearing in dashboard with 30m delay",
        root_cause="Consumer group lag increasing on 'orders' topic",
        correct_action="scale_service",
        partial_actions=["check_metrics", "restart_service"],
        description="Message queue processing delay"
    ),
    TaskConfig(
        name="logic_bug_deployment",
        symptom="User orders being processed with zero price",
        root_cause="Bug in pricing service logic in v1.2.4",
        correct_action="rollback_deployment",
        partial_actions=["check_logs", "fix_config"],
        description="Critical logic bug in new deployment"
    ),
    TaskConfig(
        name="wrong_image_tag",
        symptom="Service fails to pull image: 'manifest not found'",
        root_cause="Deployment using ':latest' instead of ':stable'",
        correct_action="rollback_deployment",
        partial_actions=["check_logs", "fix_config"],
        description="Container image pull failure"
    ),
    TaskConfig(
        name="db_missing_index",
        symptom="Slow queries on 'users' table during login",
        root_cause="Missing index on email column after migration",
        correct_action="optimize_db",
        partial_actions=["check_metrics", "check_logs"],
        description="Database performance bottleneck"
    ),
    TaskConfig(
        name="nginx_conn_limit",
        symptom="502 Bad Gateway during peak hours",
        root_cause="Nginx worker_connections limit (1024) reached",
        correct_action="increase_resources",
        partial_actions=["check_metrics", "fix_config"],
        description="Reverse proxy connection limit reached"
    ),
    TaskConfig(
        name="secret_mount_fail",
        symptom="Env variable 'API_KEY' is empty",
        root_cause="Kubernetes Secret not mounted to the pod",
        correct_action="fix_config",
        partial_actions=["check_logs", "fix_env_variable"],
        description="Security credential mounting failure"
    ),
    TaskConfig(
        name="dns_lookup_fail",
        symptom="Error: 'Temporary failure in name resolution'",
        root_cause="Incorrect nameserver entry in resolv.conf",
        correct_action="fix_config",
        partial_actions=["check_logs", "restart_service"],
        description="DNS resolution failure"
    ),
]


class SREEnv:
    """SRE Incident Debugging Environment compatible with OpenEnv evaluation."""

    def __init__(self):
        self.action_space = [
            "check_logs",
            "check_metrics",
            "fix_env_variable",
            "fix_config",
            "restart_service",
            "scale_service",
            "rollback_deployment",
            "cleanup_disk",
            "renew_certificate",
            "update_firewall",
            "increase_resources",
            "clear_cache",
            "optimize_db"
        ]
        self.tasks = {t.name: t for t in AVAILABLE_TASKS}
        self.reset()

    def reset(self, task_name: Optional[str] = None) -> Dict[str, Any]:
        """Initialize or reset the environment with a specific or random task."""
        if task_name and task_name in self.tasks:
            self.current_task = self.tasks[task_name]
        else:
            self.current_task = random.choice(AVAILABLE_TASKS)

        self.step_count = 0
        self.max_steps = 10
        self.action_history = []
        self.done = False
        self.success = False
        
        return self._get_observation()

    def step(self, action: str) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Execute a debugging action."""
        if self.done:
            return self._get_observation(), 0.0, True, {"msg": "Task already completed"}

        if action not in self.action_space:
            return self._get_observation(), 0.1, False, {"msg": "Invalid action"}

        self.step_count += 1
        self.action_history.append(action)

        reward = 0.2 
        if action == self.current_task.correct_action:
            self.success = True
            self.done = True
            reward = 0.9
        elif action in self.current_task.partial_actions:
            reward = 0.5
        
        if self.step_count >= self.max_steps:
            self.done = True

        return self._get_observation(), reward, self.done, {
            "task": self.current_task.name,
            "success": self.success
        }

    def _get_observation(self) -> Dict[str, Any]:
        """Generate observation matching OpenEnv schema."""
        # Dynamic log generation
        logs = [f"System status: {self.current_task.symptom}"]
        if "check_logs" in self.action_history:
            logs.append(f"Diagnostic Info: {self.current_task.description}")
        if self.success:
            logs.append(f"Resolution successful: {self.current_task.correct_action} applied.")

        # Simulated metrics
        cpu = 25 if self.success else random.randint(70, 95)
        mem = 30 if self.success else random.randint(60, 90)

        return {
            "task": self.current_task.name,
            "description": self.current_task.description,
            "symptom": self.current_task.symptom,
            "root_cause": self.current_task.root_cause,
            "logs": logs,
            "metrics": {
                "cpu_percent": cpu,
                "memory_percent": mem,
                "latency_ms": 150 if self.success else random.randint(2000, 5000)
            },
            "service_status": "healthy" if self.success else "degraded",
            "last_action": self.action_history[-1] if self.action_history else None,
            "action_history": self.action_history,
            "step": self.step_count,
            "done": self.done,
            "available_actions": self.action_space
        }

    def get_action_space(self) -> List[str]:
        """Return the standard set of debugging actions."""
        return self.action_space

    def get_score(self) -> float:
        """Return a score strictly between 0 and 1 based on resolution quality."""
        if self.success:
            step_penalty = min(0.05, self.step_count * 0.005)
            return 0.9 - step_penalty
        
        has_partial = any(a in self.current_task.partial_actions for a in self.action_history)
        if has_partial:
            return 0.5 + random.uniform(-0.05, 0.05)
        
        return 0.2 + random.uniform(-0.05, 0.05)

    def state(self) -> Dict[str, Any]:
        """Alias for _get_observation to maintain compatibility with standard wrappers."""
        return self._get_observation()
