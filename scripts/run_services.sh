#!/usr/bin/env bash
set -Eeuo pipefail

# Start / stop the NeuroVision services with nohup, one log + pid file each.
# Usage: bash scripts/run_services.sh {start|stop|restart|status|logs} [mlflow|api|streamlit|airflow|all]
#
# Optional environment variables:
#   MLFLOW_PORT, API_PORT, STREAMLIT_PORT, AIRFLOW_PORT
#   TUNNEL_HOST=bronze-hood-freelance-ons.trycloudflare.com   (adds MLflow host/CORS rules)
#   PROJECT_PYTHON=/venv/main/bin/python                      (env with torch/ultralytics)

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/requirements.txt" ]]; then
  PROJECT_DIR="$SCRIPT_DIR"
elif [[ -f "$SCRIPT_DIR/../requirements.txt" ]]; then
  PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
else
  echo "ERROR: cannot find project root from $SCRIPT_DIR" >&2
  exit 1
fi
cd "$PROJECT_DIR"

if [[ -f "$PROJECT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$PROJECT_DIR/.env"
  set +a
fi

LOG_DIR="$PROJECT_DIR/logs"
mkdir -p "$LOG_DIR"

export PROJECT_ROOT="$PROJECT_DIR"

# Find the Python that actually has mlflow/uvicorn/streamlit installed.
# Vast images commonly use /venv/main/bin/python, which is not always on PATH.
if [[ -z "${PROJECT_PYTHON:-}" ]]; then
  for candidate in /venv/main/bin/python "$PROJECT_DIR/.venv/bin/python" "$(command -v python3)"; do
    if [[ -x "$candidate" ]] && "$candidate" -c 'import mlflow' > /dev/null 2>&1; then
      PROJECT_PYTHON="$candidate"
      break
    fi
  done
fi
export PROJECT_PYTHON="${PROJECT_PYTHON:-$(command -v python3)}"
echo "Using Python: $PROJECT_PYTHON"
export AIRFLOW_HOME="${AIRFLOW_HOME:-$PROJECT_DIR/.airflow}"
export AIRFLOW__CORE__LOAD_EXAMPLES="${AIRFLOW__CORE__LOAD_EXAMPLES:-False}"

MLFLOW_PORT="${MLFLOW_PORT:-5000}"
API_PORT="${API_PORT:-8000}"  
STREAMLIT_PORT="${STREAMLIT_PORT:-8501}"
AIRFLOW_PORT="${AIRFLOW_PORT:-8081}"
TUNNEL_HOST="${TUNNEL_HOST:-}"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:$MLFLOW_PORT}"
export AIRFLOW__WEBSERVER__BASE_URL="${AIRFLOW_BASE_URL:-http://localhost:$AIRFLOW_PORT}"

if [[ "$MLFLOW_TRACKING_URI" != *":$MLFLOW_PORT"* ]]; then
  echo "WARNING: MLFLOW_TRACKING_URI=$MLFLOW_TRACKING_URI but MLFLOW_PORT=$MLFLOW_PORT" >&2
  echo "         Set MLFLOW_PORT to match, or edit .env." >&2
fi

usage() {
  cat <<'USAGE'
Usage: bash scripts/run_services.sh {start|stop|restart|status|logs} [service]

Services: mlflow | api | streamlit | airflow | all (default: all)

Examples:
  TUNNEL_HOST=bronze-hood-freelance-ons.trycloudflare.com bash scripts/run_services.sh start
  bash scripts/run_services.sh status
  bash scripts/run_services.sh logs streamlit
  bash scripts/run_services.sh stop all
USAGE
}

running() {
  local pidfile="$1"
  [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null
}

launch() {
  local name="$1" pidfile="$2"
  shift 2
  if running "$pidfile"; then
    echo "SKIP  $name already running (pid $(cat "$pidfile"))"
    return 0
  fi
  nohup "$@" < /dev/null > "$LOG_DIR/$name.log" 2>&1 &
  echo $! > "$pidfile"
  sleep 1
  if ! running "$pidfile"; then
    echo "ERROR: $name failed to start. Last lines of $LOG_DIR/$name.log:" >&2
    tail -n 20 "$LOG_DIR/$name.log" >&2 || true
    return 1
  fi
  echo "START $name (pid $(cat "$pidfile")) -> $LOG_DIR/$name.log"
}

stop_one() {
  local name="$1" pidfile="$LOG_DIR/$1.pid"
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    kill "$(cat "$pidfile")"
    echo "STOP  $name (pid $(cat "$pidfile"))"
  else
    echo "SKIP  $name not running"
  fi
  rm -f "$pidfile"
}

status_one() {
  local name="$1" url="$2" pidfile="$LOG_DIR/$1.pid"
  if running "$pidfile"; then
    echo "UP    $name  pid=$(cat "$pidfile")  $url"
  else
    echo "DOWN  $name"
  fi
}

wait_for_url() {
  local url="$1" tries="${2:-30}"
  for ((i = 0; i < tries; i++)); do
    if curl -fsS "$url" > /dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  return 1
}

start_mlflow() {
  # Cloudflare Quick Tunnel generates a new random hostname every restart,
  # so allow the whole trycloudflare.com suffix instead of one fixed name.
  local allowed="localhost,localhost:*,127.0.0.1,127.0.0.1:*,*.trycloudflare.com,*.trycloudflare.com:*"
  if [[ -n "$TUNNEL_HOST" ]]; then
    allowed+=",$TUNNEL_HOST,$TUNNEL_HOST:*"
  fi
  launch mlflow "$LOG_DIR/mlflow.pid" "$PROJECT_PYTHON" -m mlflow server \
    --host 0.0.0.0 \
    --port "$MLFLOW_PORT" \
    --backend-store-uri "sqlite:///$PROJECT_DIR/mlflow.db" \
    --default-artifact-root "$PROJECT_DIR/mlartifacts" \
    --allowed-hosts "$allowed" \
    --cors-allowed-origins "https://*.trycloudflare.com${TUNNEL_HOST:+,https://$TUNNEL_HOST}"
}

start_api() {
  # The API loads the champion model once at startup, so MLflow must be ready first.
  if ! wait_for_url "http://127.0.0.1:$MLFLOW_PORT/health" 30; then
    echo "WARNING: MLflow not reachable on port $MLFLOW_PORT; API may start with no model." >&2
  fi
  launch api "$LOG_DIR/api.pid" "$PROJECT_PYTHON" -m uvicorn api.main:app \
    --host 0.0.0.0 --port "$API_PORT"
}

start_streamlit() {
  launch streamlit "$LOG_DIR/streamlit.pid" "$PROJECT_PYTHON" -m streamlit run app/streamlit_app.py \
    --server.address 0.0.0.0 \
    --server.port "$STREAMLIT_PORT" \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false \
    --server.headless=true
}

start_airflow() {
  if [[ ! -x "$PROJECT_DIR/.venv-airflow/bin/airflow" ]]; then
    echo "ERROR: Airflow venv missing. Run: bash scripts/setup.sh --no-airflow" >&2
    return 1
  fi
  mkdir -p "$AIRFLOW_HOME/dags"
  ln -sfn "$PROJECT_DIR/dags/neurovision_dag.py" "$AIRFLOW_HOME/dags/neurovision_dag.py"

  # shellcheck disable=SC1091
  source "$PROJECT_DIR/.venv-airflow/bin/activate"
  airflow db migrate
  airflow users create \
    --username admin --password admin \
    --firstname Admin --lastname User \
    --role Admin --email admin@example.com > /dev/null 2>&1 || true

  launch airflow-scheduler "$LOG_DIR/airflow-scheduler.pid" airflow scheduler
  launch airflow-webserver "$LOG_DIR/airflow-webserver.pid" airflow webserver --port "$AIRFLOW_PORT"
}

do_start() {
  case "$1" in
    mlflow)    start_mlflow ;;
    api)       start_api ;;
    streamlit) start_streamlit ;;
    airflow)   start_airflow ;;
    all)
      start_mlflow
      start_api
      start_streamlit
      start_airflow
      echo "URLs: MLflow http://localhost:$MLFLOW_PORT | API http://localhost:$API_PORT/docs | Streamlit http://localhost:$STREAMLIT_PORT | Airflow http://localhost:$AIRFLOW_PORT"
      ;;
    *) echo "Unknown service: $1" >&2; usage; exit 2 ;;
  esac
}

do_stop() {
  case "$1" in
    mlflow)    stop_one mlflow ;;
    api)       stop_one api ;;
    streamlit) stop_one streamlit ;;
    airflow)   stop_one airflow-scheduler; stop_one airflow-webserver ;;
    all)       do_stop mlflow; do_stop api; do_stop streamlit; do_stop airflow ;;
    *) echo "Unknown service: $1" >&2; usage; exit 2 ;;
  esac
}

do_status() {
  case "$1" in
    mlflow)    status_one mlflow "http://localhost:$MLFLOW_PORT" ;;
    api)       status_one api "http://localhost:$API_PORT/docs" ;;
    streamlit) status_one streamlit "http://localhost:$STREAMLIT_PORT" ;;
    airflow)   status_one airflow-scheduler ""; status_one airflow-webserver "http://localhost:$AIRFLOW_PORT" ;;
    all)       do_status mlflow; do_status api; do_status streamlit; do_status airflow ;;
    *) echo "Unknown service: $1" >&2; usage; exit 2 ;;
  esac
}

do_logs() {
  case "$1" in
    all) tail -f "$LOG_DIR"/*.log ;;
    mlflow|api|streamlit|airflow-scheduler|airflow-webserver) tail -f "$LOG_DIR/$1.log" ;;
    airflow) tail -f "$LOG_DIR"/airflow-*.log ;;
    *) echo "Unknown service: $1" >&2; usage; exit 2 ;;
  esac
}

ACTION="${1:-status}"
SERVICE="${2:-all}"
ACTION="${ACTION,,}"
SERVICE="${SERVICE,,}"

case "$ACTION" in
  start)   do_start "$SERVICE" ;;
  stop)    do_stop "$SERVICE" ;;
  restart) do_stop "$SERVICE"; do_start "$SERVICE" ;;
  status)  do_status "$SERVICE" ;;
  logs)    do_logs "$SERVICE" ;;
  -h|--help|help) usage ;;
  *) echo "Unknown action: $ACTION" >&2; usage; exit 2 ;;
esac
