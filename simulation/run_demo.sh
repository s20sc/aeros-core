#!/usr/bin/env bash
# Launch Gazebo kitchen simulation + AEROS agent.
#
# Usage:
#   ./simulation/run_demo.sh              # headless Gazebo + agent prompt
#   ./simulation/run_demo.sh --gui        # with Gazebo GUI
#   ./simulation/run_demo.sh --no-agent   # Gazebo only, skip AEROS agent
#
# Requirements:
#   - ROS 2 Humble or newer (sourced: source /opt/ros/<distro>/setup.bash)
#   - Gazebo 11+ (Gazebo Classic) or Gazebo Harmonic
#   - AEROS Python package installed (pip install -e .)
#
set -euo pipefail

# --------------------------------------------------------------------------- #
# Parse arguments
# --------------------------------------------------------------------------- #
GUI="false"
RUN_AGENT="true"
TASK="pick up the cup and place it in the bowl"

for arg in "$@"; do
  case "$arg" in
    --gui)        GUI="true"       ;;
    --no-agent)   RUN_AGENT="false" ;;
    --task=*)     TASK="${arg#*=}" ;;
    -h|--help)
      echo "Usage: $0 [--gui] [--no-agent] [--task='<instruction>']"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg  (use --help for usage)"
      exit 1
      ;;
  esac
done

# --------------------------------------------------------------------------- #
# Colour helpers
# --------------------------------------------------------------------------- #
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'  # No colour

echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}  AEROS Kitchen Demo${NC}"
echo -e "${GREEN}============================================${NC}"

# --------------------------------------------------------------------------- #
# Check ROS 2 environment
# --------------------------------------------------------------------------- #
if [[ -z "${ROS_DISTRO:-}" ]]; then
  echo -e "${YELLOW}[WARN] ROS_DISTRO is not set. Source your ROS 2 setup first:${NC}"
  echo "       source /opt/ros/<distro>/setup.bash"
  echo ""
  echo -e "${YELLOW}Continuing anyway — Gazebo may fail if ROS 2 is not sourced.${NC}"
fi

# --------------------------------------------------------------------------- #
# Resolve paths relative to this script's location
# --------------------------------------------------------------------------- #
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCH_FILE="${SCRIPT_DIR}/launch/kitchen_sim.launch.py"

# --------------------------------------------------------------------------- #
# Step 1: Launch Gazebo
# --------------------------------------------------------------------------- #
echo ""
echo -e "${CYAN}[1/2] Launching Gazebo kitchen simulation...${NC}"
echo "      World : kitchen_simple.world"
echo "      GUI   : ${GUI}"
echo "      Launch: ${LAUNCH_FILE}"
echo ""

if command -v ros2 &>/dev/null; then
  # Run Gazebo in background so the agent can also start
  ros2 launch "${LAUNCH_FILE}" gui:="${GUI}" &
  GAZEBO_PID=$!
  echo "      Gazebo PID: ${GAZEBO_PID}"

  # Give Gazebo a moment to load the world
  echo "      Waiting 3 s for Gazebo to initialise..."
  sleep 3
else
  echo -e "${YELLOW}[WARN] ros2 not found on PATH — skipping Gazebo launch.${NC}"
  echo "       Install ROS 2 and source the setup script, then re-run."
  GAZEBO_PID=""
fi

# --------------------------------------------------------------------------- #
# Step 2: Run AEROS agent
# --------------------------------------------------------------------------- #
echo ""
echo -e "${CYAN}[2/2] Starting AEROS Agent...${NC}"
echo "      Task  : \"${TASK}\""
echo "      Robot : ros2"
echo ""

if [[ "${RUN_AGENT}" == "true" ]]; then
  if command -v aeros &>/dev/null; then
    aeros "${TASK}" --robot ros2
  else
    echo -e "${YELLOW}[WARN] 'aeros' command not found. Install with:${NC}"
    echo "       pip install -e ."
    echo ""
    echo "  Once installed, run:"
    echo "    aeros \"${TASK}\" --robot ros2"
  fi
else
  echo "  Agent skipped (--no-agent flag set)."
  echo "  Gazebo is running in the background (PID: ${GAZEBO_PID:-N/A})."
  echo "  Press Ctrl-C to stop."
  # Wait for Gazebo if running in foreground-ish mode
  if [[ -n "${GAZEBO_PID:-}" ]]; then
    wait "${GAZEBO_PID}"
  fi
fi

echo ""
echo -e "${GREEN}Demo finished.${NC}"
