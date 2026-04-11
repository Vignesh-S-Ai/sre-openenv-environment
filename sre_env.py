"""SRE Incident Debugging Environment for OpenEnv - Phase 2 Optimization"""

import random
import uuid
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
    base_cpu: float = 85.0
    base_mem: float = 80.0
    base_latency: float = 2500.0


AVAILABLE_TASKS = [
    TaskConfig("db_host_mismatch", "Service 500 errors, 'Connection refused' in logs", "DB_HOST env var points to staging instead of production", "fix_env_variable", ["check_logs", "check_metrics"], "Database connection failure due to misconfiguration", 45.0, 50.0, 5000.0),
    TaskConfig("cpu_saturation", "P99 latency > 5s, high CPU usage metrics", "Traffic spike exceeding single-node capacity", "scale_service", ["check_metrics", "restart_service"], "Performance degradation under heavy load", 98.0, 60.0, 6000.0),
    TaskConfig("memory_leak_v2", "Gradual RAM increase, eventual OOMKills", "New release introduced a non-closing file handle leak", "rollback_deployment", ["check_logs", "restart_service"], "Memory leak in latest deployment", 40.0, 95.0, 1200.0),
    TaskConfig("disk_exhaustion", "Cannot write to /var/log, 100% disk usage", "Log rotation failed, filling up the root partition", "cleanup_disk", ["check_logs", "check_metrics"], "Disk space exhaustion preventing operations", 30.0, 40.0, 3000.0),
    TaskConfig("expired_cert", "HTTPS handshake failures, client timeouts", "Let's Encrypt certificate expired 2 hours ago", "renew_certificate", ["check_logs", "fix_config"], "SSL/TLS certificate expiration", 20.0, 20.0, 400.0),
    TaskConfig("firewall_block", "Internal services cannot reach the Auth service", "Security group rule deleted by mistake", "update_firewall", ["check_logs", "fix_config"], "Network connectivity blocked by firewall", 15.0, 25.0, 8000.0),
    TaskConfig("db_pool_exhaustion", "Timeout waiting for connection from pool", "Connection pool size (10) too small for 100 threads", "increase_resources", ["check_metrics", "restart_service"], "Database connection pool starvation", 70.0, 55.0, 4500.0),
    TaskConfig("config_syntax_error", "Service crashes on startup (CrashLoopBackOff)", "Invalid YAML syntax in application.yaml", "fix_config", ["check_logs", "rollback_deployment"], "Malformed configuration file", 10.0, 15.0, 0.0),
    TaskConfig("redis_eviction_storm", "High cache miss rate, DB load spiking", "Redis maxmemory reached with 'noeviction' policy", "clear_cache", ["check_metrics", "increase_resources"], "Redis memory full causing cascading failure", 85.0, 99.0, 3500.0),
    TaskConfig("k8s_cpu_throttling", "Periodic latency spikes, CPU usage at limit", "K8s CPU limit set too low for bursty workloads", "increase_resources", ["check_metrics", "fix_config"], "Kubernetes resource throttling", 99.0, 40.0, 2800.0),
    TaskConfig("zombie_threads", "Service becomes unresponsive but process is alive", "Thread leak in background task processor", "restart_service", ["check_logs", "check_metrics"], "Unresponsive service due to thread exhaustion", 60.0, 75.0, 9000.0),
    TaskConfig("upstream_latency", "Slow response times from payment gateway", "Third-party API experiencing degradation", "fix_config", ["check_logs", "scale_service"], "Upstream dependency performance issue", 35.0, 30.0, 7500.0),
    TaskConfig("iam_perm_denied", "403 Forbidden when accessing S3 buckets", "Service account missing 's3:GetItem' permission", "fix_config", ["check_logs", "fix_env_variable"], "Cloud permission/IAM misconfiguration", 25.0, 25.0, 800.0),
    TaskConfig("kafka_consumer_lag", "Data appearing in dashboard with 30m delay", "Consumer group lag increasing on 'orders' topic", "scale_service", ["check_metrics", "restart_service"], "Message queue processing delay", 80.0, 65.0, 1500.0),
    TaskConfig("logic_bug_deployment", "User orders being processed with zero price", "Bug in pricing service logic in v1.2.4", "rollback_deployment", ["check_logs", "fix_config"], "Critical logic bug in new deployment", 30.0, 35.0, 150.0),
    TaskConfig("wrong_image_tag", "Service fails to pull image: 'manifest not found'", "Deployment using ':latest' instead of ':stable'", "rollback_deployment", ["check_logs", "fix_config"], "Container image pull failure", 5.0, 10.0, 0.0),
    TaskConfig("db_missing_index", "Slow queries on 'users' table during login", "Missing index on email column after migration", "optimize_db", ["check_metrics", "check_logs"], "Database performance bottleneck", 90.0, 45.0, 4000.0),
    TaskConfig("nginx_conn_limit", "502 Bad Gateway during peak hours", "Nginx worker_connections limit (1024) reached", "increase_resources", ["check_metrics", "fix_config"], "Reverse proxy connection limit reached", 75.0, 40.0, 5000.0),
    TaskConfig("secret_mount_fail", "Env variable 'API_KEY' is empty", "Kubernetes Secret not mounted to the pod", "fix_config", ["check_logs", "fix_env_variable"], "Security credential mounting failure", 15.0, 20.0, 100.0),
    TaskConfig("dns_lookup_fail", "Error: 'Temporary failure in name resolution'", "Incorrect nameserver entry in resolv.conf", "fix_config", ["check_logs", "restart_service"], "DNS resolution failure", 10.0, 15.0, 3000.0),
]


class SREEnv:
    """Production-Grade SRE Incident Debugging Environment for OpenEnv evaluation."""

    def __init__(self):
        self.diagnostic_actions = ["check_logs", "check_metrics"]
        self.remediation_actions = [
            "fix_env_variable", "fix_config", "restart_service", "scale_service",
            "rollback_deployment", "cleanup_disk", "renew_certificate", "update_firewall",
            "increase_resources", "clear_cache", "optimize_db"
        ]
        self.action_space = self.diagnostic_actions + self.remediation_actions
        self.tasks = {t.name: t for t in AVAILABLE_TASKS}
        self.session_id = str(uuid.uuid4())[:8]
        self.reset()

    def reset(self, task_name: Optional[str] = None) -> Dict[str, Any]:
        if task_name and task_name in self.tasks:
            self.current_task = self.tasks[task_name]
        else:
            self.current_task = random.choice(AVAILABLE_TASKS)

        self.step_count = 0
        self.max_steps = 12
        self.action_history = []
        self.done = False
        self.success = False
        
        # Agents must start with diagnostics to unlock remediations
        self.current_available_actions = list(self.diagnostic_actions)
        
        return self._get_observation()

    def step(self, action: str) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        if self.done:
            return self._get_observation(), 0.0, True, {"msg": "Task already completed"}

        if action not in self.current_available_actions:
            # Penalize agent for trying to guess remediations before diagnosing
            return self._get_observation(), 0.0, False, {"msg": "Action blocked. Required diagnostics not met."}

        self.step_count += 1
        self.action_history.append(action)

        # Unlock remediation actions if diagnostics are run
        if action in self.diagnostic_actions and len(self.current_available_actions) == len(self.diagnostic_actions):
            self.current_available_actions = self.action_space

        if action == self.current_task.correct_action:
            self.success = True
            self.done = True
        elif self.step_count >= self.max_steps:
            self.done = True

        return self._get_observation(), self.get_score(), self.done, {
            "task": self.current_task.name,
            "success": self.success
        }

    def _get_observation(self) -> Dict[str, Any]:
        """Generate schema-strict observation with realistic noise and cascading states."""
        
        # Layered logs
        logs = [f"[WARN] [Trace:{self.session_id}] System Alert: {self.current_task.symptom}"]
        if "check_logs" in self.action_history:
            logs.append(f"[DEBUG] [Trace:{self.session_id}] Diagnostics: {self.current_task.description}")
        if self.success:
            logs.append(f"[INFO] [Trace:{self.session_id}] Resolution applied: {self.current_task.correct_action}. System recovering.")
        elif self.step_count > 4:
            logs.append(f"[ERROR] [Trace:{self.session_id}] Cascading failure detected. SLA breach imminent.")

        # Metric Jitter & Cascading Multiplier
        cascade_mult = 1.25 if self.step_count > 4 else 1.0
        jitter = lambda v: max(0, v * random.uniform(0.95, 1.05))

        if self.success:
            cpu, mem, lat = 25.0, 30.0, 150.0
        else:
            cpu = min(99.9, jitter(self.current_task.base_cpu * cascade_mult))
            mem = min(99.9, jitter(self.current_task.base_mem * cascade_mult))
            lat = jitter(self.current_task.base_latency * cascade_mult)

        return {
            "task": self.current_task.name,
            "description": self.current_task.description,
            "symptom": self.current_task.symptom,
            "root_cause": self.current_task.root_cause,
            "logs": logs,
            "metrics": {
                "cpu_percent": round(cpu, 1),
                "memory_percent": round(mem, 1),
                "latency_ms": round(lat, 1)
            },
            "service_status": "healthy" if self.success else ("critical" if self.step_count > 4 else "degraded"),
            "last_action": self.action_history[-1] if self.action_history else None,
            "action_history": self.action_history,
            "step": self.step_count,
            "done": self.done,
            "available_actions": self.current_available_actions
        }

    def get_action_space(self) -> List[str]:
        return self.action_space

    def get_score(self) -> float:
        """Calculates final score using an efficiency step-decay model."""
        if not self.done and not self.success:
            return 0.0 # Return 0 for intermediate steps to encourage long-term planning

        base_score = 0.1
        if self.success:
            base_score = 1.0
        elif any(a in self.current_task.partial_actions for a in self.action_history):
            base_score = 0.4 

        # Step decay penalty: Score drops by 5% for every action taken
        efficiency_penalty = (0.95 ** self.step_count)
        final_score = base_score * efficiency_penalty
        
        return round(max(0.0, min(1.0, final_score)), 3)

    def state(self) -> Dict[str, Any]:
        return self._get_observation()