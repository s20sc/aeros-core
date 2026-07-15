# AEROS-runtime developer convenience targets.
# Most targets assume `.venv/` is set up via `make setup`.

PYTHON      := .venv/bin/python
PIP         := .venv/bin/pip
PYTEST      := .venv/bin/pytest
UVICORN     := .venv/bin/uvicorn
BRIDGE_HOST := 127.0.0.1
BRIDGE_PORT := 8000
BRIDGE_URL  := http://$(BRIDGE_HOST):$(BRIDGE_PORT)
SERVICE     := aeros-bridge.service
LOG_FILE    := /tmp/aeros-bridge.log
RERUN_GRPC_PORT := 9876

# Color palette.
# Honour the NO_COLOR convention (https://no-color.org): any non-empty
# value disables ANSI styling, leaving the dashboard plain-text clean.
ifneq ($(strip $(NO_COLOR)),)
C_RESET   :=
C_BOLD    :=
C_DIM     :=
C_GREEN   :=
C_YELLOW  :=
C_BLUE    :=
C_MAGENTA :=
C_CYAN    :=
else
C_RESET   := \033[0m
C_BOLD    := \033[1m
C_DIM     := \033[2m
C_GREEN   := \033[32m
C_YELLOW  := \033[33m
C_BLUE    := \033[34m
C_MAGENTA := \033[35m
C_CYAN    := \033[36m
endif

.DEFAULT_GOAL := help

.PHONY: help setup test test-fast license-check bridge-up bridge-down bridge-status bridge-logs bridge-logs-clean bridge-foreground service-install service-enable service-disable smoke-mcp viewer backend-franka backend-go2 clean -y

# Operator dashboard — what to do next, grouped by surface. Designed to
# fit a 30-line terminal so a first-touch operator sees every entry
# point without scrolling. `make` with no args lands here.
help:
	@printf "$(C_GREEN)🚀 Get started$(C_RESET)\n"
	@printf "  $(C_BOLD)setup$(C_RESET)              Create .venv + install runtime/dev/bridge/mcp deps\n"
	@printf "  $(C_BOLD)bridge-up$(C_RESET)          Start the bridge as a systemd-user service\n"
	@printf "  $(C_BOLD)viewer$(C_RESET)             Native Rerun viewer for the running bridge\n"
	@printf "\n"
	@printf "$(C_BLUE)🛠 Bridge lifecycle$(C_RESET)\n"
	@printf "  $(C_BOLD)bridge-up / bridge-down$(C_RESET)    Start / stop the systemd-user service\n"
	@printf "  $(C_BOLD)bridge-status$(C_RESET)              systemctl + curl /api/capabilities readiness\n"
	@printf "  $(C_BOLD)bridge-logs$(C_RESET)                Tail $(LOG_FILE) $(C_DIM)(10 MB x 3 rotation)$(C_RESET)\n"
	@printf "  $(C_BOLD)bridge-logs-clean$(C_RESET)          Truncate active + rotated bridge logs\n"
	@printf "  $(C_BOLD)bridge-foreground$(C_RESET)          Run uvicorn here $(C_DIM)(Ctrl-C to stop)$(C_RESET)\n"
	@printf "\n"
	@printf "$(C_YELLOW)🧪 Tests$(C_RESET)\n"
	@printf "  $(C_BOLD)test / test-fast$(C_RESET)           Full pytest / minus integration tests\n"
	@printf "  $(C_BOLD)license-check$(C_RESET)              Assert no AGPL in resolved deps $(C_DIM)(dependency license gate)$(C_RESET)\n"
	@printf "  $(C_BOLD)smoke-mcp$(C_RESET)                  MCP stdio handshake against the bridge\n"
	@printf "\n"
	@printf "$(C_CYAN)🤖 Backends$(C_RESET)\n"
	@printf "  $(C_BOLD)backend-franka$(C_RESET)             Switch the bridge to the Franka arm\n"
	@printf "  $(C_BOLD)backend-go2$(C_RESET)                Switch the bridge to the Go2 quadruped\n"
	@printf "\n"
	@printf "$(C_DIM)⚙ One-time setup$(C_RESET)\n"
	@printf "  $(C_BOLD)service-install / -enable$(C_RESET)  Reload systemd units / enable bridge on login\n"

# ----- setup ----- #

setup:
	python3 -m venv .venv
	$(PIP) install --quiet --upgrade pip
	$(PIP) install -e ".[dev,providers,bridge,mcp]"

# ----- tests ----- #

test:
	$(PYTEST) tests bridge/tests --tb=short

test-fast:
	$(PYTEST) tests/ bridge/tests/bridge/ --tb=short -q

# Dependency license gate. AEROS is dual-licensed (AGPL-3.0 for the
# open release, commercial licenses available), so every runtime
# dependency must stay permissively licensed — an AGPL dependency would
# bind the commercial edition too. Two layers, both run against the
# currently active venv:
#
#   1. `pipdeptree | grep -i agpl` — a name-level sweep of the resolved
#      dependency tree. `grep` exits 1 on no-match, which is the success
#      case for us; `! grep` inverts so the recipe fails iff a match is
#      found.
#   2. The pytest scanner — walks `importlib.metadata` for every
#      installed dist and checks Name / License / License-Expression /
#      classifiers. Catches AGPL hits that pipdeptree's name-only view
#      misses (a BSD-named package licensed AGPL would slip past grep).
#
# The CI `license-gate` job calls this same target after installing the
# production extras, so local and CI exercise the identical contract on
# the same dependency closure.
license-check:
	@command -v $(PYTHON) >/dev/null 2>&1 || { echo "$(PYTHON) not found — run 'make setup' first" >&2; exit 1; }
	@echo "[license-check] step 1/2: pipdeptree | grep -i agpl"
	@$(PYTHON) -m pip show pipdeptree >/dev/null 2>&1 || $(PIP) install --quiet pipdeptree
	@! $(PYTHON) -m pipdeptree --warn silence | grep -i agpl || { echo "AGPL hit in pipdeptree output — dependency license gate violation" >&2; exit 1; }
	@echo "[license-check] step 2/2: importlib.metadata scan (license metadata)"
	$(PYTEST) tests/governance/test_no_agpl_dependencies.py --tb=short -q
	@echo "[license-check] OK — no AGPL in the resolved import graph."

smoke-mcp:
	$(PYTHON) -m bridge.mcp.test_mcp_smoke
	@printf "$(C_CYAN)[smoke-mcp]$(C_RESET) aeros mcp ping → $(BRIDGE_URL)\n"
	$(PYTHON) -m aeros mcp ping --bridge-url $(BRIDGE_URL)

# Native Rerun viewer (faster + more stable than a browser tab).
# Connects to whatever bridge backend is currently running.
viewer:
	$(PYTHON) -m rerun --connect rerun+http://127.0.0.1:9876/proxy

# Bridge backend swap helpers — write a systemd drop-in override for
# AEROS_ROBOT_BACKEND and restart. Identity_hash is preserved across swaps
# (Belief 5: any backend, same agent). Visual proof in Rerun.
SYSTEMD_USER_DIR := $(HOME)/.config/systemd/user/aeros-bridge.service.d

define wait_bridge_ports_free
	@for port in $(BRIDGE_PORT) $(RERUN_GRPC_PORT); do \
		for i in $$(seq 1 30); do \
			if ! ss -ltn 2>/dev/null | grep -q ":$$port"; then break; fi; \
			sleep 0.5; \
		done; \
		if ss -ltn 2>/dev/null | grep -q ":$$port"; then \
			if [ "$$port" = "$(RERUN_GRPC_PORT)" ]; then \
				echo "Port $$port still held after 15s; cleaning up stale rerun viewer" >&2; \
				bash scripts/cleanup_rerun_port.sh term "$$port"; \
				for i in $$(seq 1 6); do \
					if ! ss -ltn 2>/dev/null | grep -q ":$$port"; then break; fi; \
					sleep 0.5; \
				done; \
				if ss -ltn 2>/dev/null | grep -q ":$$port"; then \
					bash scripts/cleanup_rerun_port.sh kill "$$port"; \
					sleep 1; \
				fi; \
			fi; \
			if ss -ltn 2>/dev/null | grep -q ":$$port"; then \
				echo "Port $$port is still in use after 15s; check make bridge-logs" >&2; \
				exit 1; \
			fi; \
		fi; \
	done
endef

# Cold sim startup is bounded by RerunBridge.serve_grpc — the rerun-sdk
# gRPC server is *usually* ~30ms but on systemd-managed launches can
# stall up to ~3 minutes (observed on a systemd-managed launch).
# The threaded 10s wrapper inside aeros.sim.rerun_bridge does not
# always release the join — likely a CPython threading.join + GIL
# quirk against rerun's Rust extension. 240s here covers the worst
# observed wait without making warm restarts feel slow (wins on the
# first successful curl).
define wait_bridge_ready
	@for i in $$(seq 1 240); do \
		if curl -sf $(BRIDGE_URL)/api/agent/identity > /dev/null 2>&1; then \
			echo "Bridge ready$(if $(strip $(1)), ($(1) backend),)"; exit 0; \
		fi; \
		sleep 1; \
	done; \
	echo "Bridge did not become ready within 240s; check make bridge-logs" >&2; exit 1
endef

define clear_backend_override
	@if [ -f $(SYSTEMD_USER_DIR)/backend.conf ]; then \
		rm -f $(SYSTEMD_USER_DIR)/backend.conf; \
		systemctl --user daemon-reload; \
	fi
endef

# stop → wait for port 9876 to release → start. Without the wait, Rerun's
# gRPC server holds the port a few seconds after SIGTERM, and the new
# bridge process hangs on "Address already in use" inside RerunBridge.start.
define backend_swap
	@mkdir -p $(SYSTEMD_USER_DIR)
	@printf "[Service]\nEnvironment=AEROS_ROBOT_BACKEND=$(1)\n" > $(SYSTEMD_USER_DIR)/backend.conf
	systemctl --user daemon-reload
	systemctl --user stop aeros-bridge.service
	$(call wait_bridge_ports_free)
	systemctl --user start aeros-bridge.service
	@echo "Bridge restarting with $(1) backend"
	$(call wait_bridge_ready,$(1))
endef

backend-franka:
	$(call backend_swap,franka)

backend-go2:
	$(call backend_swap,go2)

# ----- foreground bridge ----- #

bridge-foreground:
	$(UVICORN) bridge.app.main:app --host $(BRIDGE_HOST) --port $(BRIDGE_PORT) --reload

# ----- systemd-user service ----- #

service-install:
	systemctl --user daemon-reload
	@echo "Reloaded. Use 'make service-enable' to enable + start, 'make bridge-up' to start ad-hoc."

service-enable:
	systemctl --user enable --now $(SERVICE)

service-disable:
	systemctl --user disable --now $(SERVICE)

bridge-up:
	$(call clear_backend_override)
	systemctl --user start $(SERVICE)
	$(call wait_bridge_ready)
	@$(MAKE) --no-print-directory bridge-status

bridge-down:
	systemctl --user stop $(SERVICE)
	$(call wait_bridge_ports_free)
	@systemctl --user is-active $(SERVICE) || echo "service stopped."

bridge-status:
	@systemctl --user is-active $(SERVICE) | sed 's/^/systemd:  /' || true
	@code=$$(curl -s -o /dev/null -w "%{http_code}" $(BRIDGE_URL)/api/capabilities || echo "---"); \
	  echo "endpoint: GET /api/capabilities → $$code"

bridge-logs:
	@touch $(LOG_FILE)
	tail -f $(LOG_FILE)

bridge-logs-clean:
	@if [ -z "$(Y)$(YES)$(filter -y,$(MAKECMDGOALS))" ]; then \
		printf "Truncate $(LOG_FILE) and rotated backups? [y/N] "; \
		read ans; \
		case "$$ans" in y|Y|yes|YES) ;; *) echo "Aborted."; exit 1 ;; esac; \
	fi
	@: > "$(LOG_FILE)"
	@echo "Truncated $(LOG_FILE)"
	@for file in "$(LOG_FILE)".*; do \
		[ -e "$$file" ] || continue; \
		: > "$$file"; \
		echo "Truncated $$file"; \
	done

-y:
	@:

# ----- housekeeping ----- #

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name .pytest_cache -prune -exec rm -rf {} +
	find . -type d -name .ruff_cache -prune -exec rm -rf {} +
	find . -type d -name "*.egg-info" -prune -exec rm -rf {} +
