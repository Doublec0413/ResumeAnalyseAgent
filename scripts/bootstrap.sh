#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

MODE="${1:-local}"
VENV_DIR="${VENV_DIR:-.venv-linux}"
RUN_DIR="$PROJECT_ROOT/data/run"
LOG_DIR="$PROJECT_ROOT/data/logs"
API_URL="http://127.0.0.1:8000"
UI_URL="http://127.0.0.1:8501"
if [[ -x "$VENV_DIR/bin/python" ]]; then
  BOOTSTRAP_PYTHON="$VENV_DIR/bin/python"
else
  BOOTSTRAP_PYTHON="$(command -v python3 || true)"
fi

usage() {
  cat <<'EOF'
Usage: bash ./scripts/bootstrap.sh [local|restart|stop|docker]

  local    Prepare the local environment and start SQLite API/UI (default)
  restart  Stop processes previously started by this script, then start them
  stop     Stop processes previously started by this script
  docker   Start the optional PostgreSQL/pgvector Docker Compose environment
EOF
}

if [[ "$MODE" == "-h" || "$MODE" == "--help" ]]; then
  usage
  exit 0
fi
if [[ "$MODE" != "local" && "$MODE" != "restart" && "$MODE" != "stop" && "$MODE" != "docker" ]]; then
  usage >&2
  exit 2
fi

if [[ -z "$BOOTSTRAP_PYTHON" ]]; then
  echo "Python is unavailable; install a version compatible with pyproject.toml." >&2
  exit 1
fi
"$BOOTSTRAP_PYTHON" -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ required"'
mkdir -p data data/uploads data/schemas "$RUN_DIR" "$LOG_DIR"
chmod 0700 data data/uploads data/schemas "$RUN_DIR" "$LOG_DIR"
if [[ ! -f .env ]]; then
  cp .env.example .env
  chmod 0600 .env
fi

is_healthy() {
  curl --fail --silent --show-error --max-time 2 "$1" >/dev/null 2>&1
}

port_is_busy() {
  "$BOOTSTRAP_PYTHON" - "$1" <<'PY'
import socket
import sys

with socket.socket() as sock:
    sock.settimeout(0.5)
    raise SystemExit(0 if sock.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)
PY
}

wait_for_health() {
  local url="$1"
  local label="$2"
  for _ in $(seq 1 60); do
    if is_healthy "$url"; then
      return 0
    fi
    sleep 0.5
  done
  echo "$label healthcheck timed out; inspect $LOG_DIR" >&2
  return 1
}

stop_owned_process() {
  local name="$1"
  local expected="$2"
  local pid_file="$RUN_DIR/$name.pid"
  [[ -f "$pid_file" ]] || return 0

  local pid
  pid="$(tr -cd '0-9' < "$pid_file")"
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$pid_file"
    return 0
  fi

  local process_cwd=""
  local process_args=""
  process_cwd="$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)"
  process_args="$(ps -p "$pid" -o args= 2>/dev/null || true)"
  if [[ "$process_cwd" != "$PROJECT_ROOT" || "$process_args" != *"$expected"* ]]; then
    echo "Refusing to stop PID $pid: it is not the recorded $name process for this project." >&2
    return 1
  fi

  kill "$pid"
  for _ in $(seq 1 40); do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$pid_file"
      return 0
    fi
    sleep 0.25
  done
  echo "$name did not stop within 10 seconds (PID $pid)." >&2
  return 1
}

stop_local() {
  stop_owned_process ui "streamlit run app.py"
  stop_owned_process api "uvicorn api_main:app"
}

prepare_local_environment() {
  local uv_version
  uv_version="$("$BOOTSTRAP_PYTHON" - <<'PY'
import tomllib

with open("pyproject.toml", "rb") as handle:
    dependencies = tomllib.load(handle)["project"]["dependencies"]
matches = [item.removeprefix("uv==") for item in dependencies if item.startswith("uv==")]
if len(matches) != 1:
    raise SystemExit("pyproject.toml must contain exactly one pinned uv dependency")
print(matches[0])
PY
)"

  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    "$BOOTSTRAP_PYTHON" -m venv "$VENV_DIR"
  fi
  if [[ ! -x "$VENV_DIR/bin/uv" ]] || [[ "$("$VENV_DIR/bin/uv" --version 2>/dev/null || true)" != "uv $uv_version" ]]; then
    echo "Installing project-local uv $uv_version into $VENV_DIR ..."
    "$VENV_DIR/bin/python" -m pip install --disable-pip-version-check "uv==$uv_version"
  fi

  export UV_PROJECT_ENVIRONMENT="$VENV_DIR"
  "$VENV_DIR/bin/uv" sync --frozen
  "$VENV_DIR/bin/python" scripts/export_schemas.py
}

start_local() {
  prepare_local_environment

  if ! is_healthy "$API_URL/health"; then
    if port_is_busy 8000; then
      echo "Port 8000 is occupied by a service that does not pass this project's healthcheck." >&2
      exit 1
    fi
    nohup "$VENV_DIR/bin/uvicorn" api_main:app --host 127.0.0.1 --port 8000 \
      >"$LOG_DIR/api.log" 2>&1 &
    echo "$!" > "$RUN_DIR/api.pid"
    wait_for_health "$API_URL/health" API
  fi

  if ! is_healthy "$UI_URL/_stcore/health"; then
    if port_is_busy 8501; then
      echo "Port 8501 is occupied by a service that is not a healthy Streamlit UI." >&2
      exit 1
    fi
    nohup env API_BASE_URL="$API_URL" "$VENV_DIR/bin/streamlit" run app.py \
      --server.address 127.0.0.1 --server.port 8501 --server.headless true \
      >"$LOG_DIR/ui.log" 2>&1 &
    echo "$!" > "$RUN_DIR/ui.pid"
    wait_for_health "$UI_URL/_stcore/health" UI
  fi

  echo "API: $API_URL"
  echo "UI:  $UI_URL"
  echo "Logs: $LOG_DIR"
}

start_docker() {
  if ! command -v docker >/dev/null 2>&1 || ! docker compose version >/dev/null 2>&1; then
    echo "Docker Compose is unavailable. Use the default local mode instead." >&2
    exit 1
  fi
  if port_is_busy 8000 || port_is_busy 8501; then
    echo "Ports 8000/8501 are already occupied. Stop the local services before Docker mode." >&2
    exit 1
  fi
  docker compose up -d --build
  wait_for_health "$API_URL/health" API
  wait_for_health "$UI_URL/_stcore/health" UI
  echo "API: $API_URL"
  echo "UI:  $UI_URL"
}

case "$MODE" in
  local) start_local ;;
  restart) stop_local; start_local ;;
  stop) stop_local; echo "Local services started by this script have stopped." ;;
  docker) start_docker ;;
esac
