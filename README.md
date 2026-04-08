---
title: SRE OpenEnv Environment
emoji: 🤖
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# SRE Incident Debugging Environment

An OpenEnv-compatible environment for training and evaluating AI agents in Site Reliability Engineering incident debugging scenarios.

## Overview

This environment simulates real-world SRE incidents where an agent must diagnose and resolve service failures. The agent receives observations about the current system state and must choose the correct action to resolve the incident.

## Environment

The environment implements the OpenEnv interface with:

- **3 incident scenarios**: Easy, Medium, and Hard difficulty
- **5 actions**: Different remediation strategies
- **State tracking**: Logs, metrics, service status
- **Reward system**: Correct actions yield higher rewards

## Tasks

### 1. easy_bad_env_var (Easy)
- **Symptom**: Service returning 500 errors
- **Root Cause**: DATABASE_URL environment variable misconfigured
- **Correct Action**: `fix_env_variable`

### 2. medium_cascade (Medium)
- **Symptom**: High latency and timeouts
- **Root Cause**: Service pods at 100% CPU utilization
- **Correct Action**: `scale_service`

### 3. hard_phantom_leak (Hard)
- **Symptom**: Gradual memory increase leading to OOM kills
- **Root Cause**: Memory leak introduced in latest deployment
- **Correct Action**: `rollback_deployment`

## Actions

| Action | Description | Applicable Tasks |
|--------|-------------|------------------|
| `check_logs` | Analyze service logs for errors | All (partial reward) |
| `fix_env_variable` | Fix environment variable config | easy_bad_env_var |
| `restart_service` | Restart the affected service | All (partial reward) |
| `scale_service` | Scale up/down service replicas | medium_cascade |
| `rollback_deployment` | Rollback to previous version | hard_phantom_leak |

## States

The environment returns the following observation keys:

- `task`: Task identifier
- `description`: Detailed task description
- `step`: Current step number
- `symptom`: Observed symptom
- `root_cause`: Root cause of the issue
- `logs`: List of log entries
- `service_status`: Current service health status
- `metrics`: System metrics (CPU, memory, error rate, latency)
- `last_action`: Last action taken
- `action_history`: List of all actions taken
- `done`: Whether episode is complete

## Reward System

- **Correct Action**: 1.0
- **Partial Action**: 0.5
- **Wrong Action**: 0.0
- **Score**: Normalized to [0, 1] range

## Installation

```bash
pip install -r requirements.txt
```

## Running

### Start the API Server

```bash
python server.py
```

The server starts on `http://0.0.0.0:8000` by default.

### Run Inference

```bash
# Set environment variables
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"
export HF_TOKEN="your-token"

# Run inference on all tasks
python inference.py

# Run on specific task
TASK=easy_bad_env_var python inference.py
```

## API Endpoints

### POST /reset

Reset the environment and optionally select a task.

```bash
curl -X POST http://localhost:8000/reset \
  -H "Content-Type: application/json" \
  -d '{"task": "easy_bad_env_var"}'
```

### POST /step

Execute an action.

```bash
curl -X POST http://localhost:8000/step \
  -H "Content-Type: application/json" \
  -d '{"action": "fix_env_variable"}'
```

### GET /state

Get current environment state.

```bash
curl http://localhost:8000/state
```

## Docker

### Build

```bash
docker build -t sre-env .
```

### Run

```bash
docker run -p 8000:8000 \
  -e API_BASE_URL="https://api.openai.com/v1" \
  -e MODEL_NAME="gpt-4o-mini" \
  -e HF_TOKEN="your-token" \
  sre-env
```

## Testing

```bash
pytest
```

## OpenEnv Validation

To validate the environment with OpenEnv:

```bash
openenv validate
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `API_BASE_URL` | OpenAI API base URL | `https://api.openai.com/v1` |
| `MODEL_NAME` | Model to use for inference | `gpt-4o-mini` |
| `HF_TOKEN` | HuggingFace/OpenAI API token | - |
| `HOST` | Server host | `0.0.0.0` |
| `PORT` | Server port | `8000` |
| `TASK` | Task to run in inference mode | - |

## Performance Requirements

- **CPU**: 2 cores maximum
- **Memory**: 8GB maximum
- **Response Time**: < 2 seconds per request
