# Docker — portable deployment for the AEROS bridge

The day-to-day path for the solo maintainer is the systemd-user service at
`make bridge-up` (see top-level `README.md`). This directory exists for
**portability**: when you sit down at a fresh machine — a CI box, a
collaborator's laptop, a customer demo VM — and want the bridge running in
under five minutes without dealing with Python, nox, or pip caches, this is
the path.

## Two images, two profiles

| Profile  | Image              | Dockerfile               | What's in it                       | When to use                                    |
| -------- | ------------------ | ------------------------ | ---------------------------------- | ---------------------------------------------- |
| `bridge` | `aeros-bridge`     | `Dockerfile.bridge`      | FastAPI bridge, mock robot         | Bench scenarios, governance smoke, CI          |
| `sim`    | `aeros-bridge-sim` | `Dockerfile.bridge-sim`  | bridge + MuJoCo + Rerun            | End-to-end choreography, real sim |

Both images are built **multi-stage**: a `python:3.12` builder produces
wheels for the local `aeros` package and its extras, and a
`python:3.12-slim` runtime installs those wheels with `--no-index` and
drops the build toolchain. The bridge-only image is ~250 MB; the sim
image lands around 2 GB (MuJoCo + Rerun pull a fair bit of native code).

The two profiles are mutually exclusive — both services bind `:8000`, so
only one of them should be running on a host at a time.

## 30-second start

Bridge only:

```bash
cd docker
docker compose --profile bridge up --build -d
sleep 10
curl -s http://localhost:8000/api/agent/identity | jq .backend
# → "MockRobot"
docker compose --profile bridge down
```

Bridge + sim:

```bash
cd docker
docker compose --profile bridge-sim up --build -d
sleep 30
curl -s http://localhost:8000/api/agent/identity | jq .backend
# → "SimulatedFrankaRobot"
# Rerun web viewer:  http://localhost:9090
# Rerun gRPC stream: rerun+http://localhost:9876/proxy
docker compose --profile bridge-sim down
```

## Environment variables

Set these in `docker-compose.yml`'s `environment:` block (or pass via
`-e` if running `docker run` by hand). All are optional unless noted.

| Var                          | Default     | Image       | Purpose                                                          |
| ---------------------------- | ----------- | ----------- | ---------------------------------------------------------------- |
| `AEROS_BRIDGE_HOST`          | `0.0.0.0`   | both        | Uvicorn bind address (leave at 0.0.0.0 inside the container).    |
| `AEROS_BRIDGE_PORT`          | `8000`      | both        | Uvicorn port (change the host:container mapping in compose too). |
| `AEROS_ROBOT_BACKEND`        | unset       | both        | `franka` (default in sim) or `go2`. `real_franka` is unsupported in the image — vendor SDK is host-only. |
| `AEROS_ENABLE_SIM`           | `1` in sim  | sim only    | Already set in `Dockerfile.bridge-sim`. Don't set on the bridge image — `aeros.sim` isn't installed there. |
| `AEROS_SIM_VIEWER_MODE`      | `web`       | sim only    | `web` (default — viewer at :9090), `none` (headless), `connect` (host-side viewer over :9876). |
| `AEROS_EVOLUTION_PIPELINE`   | unset       | both        | When set, swaps the evolution validator for the full evolution pipeline. |
| `AEROS_EVOLUTION_SHADOW_RUNS`| `5`         | both        | Number of shadow rollouts the upgrade validator runs.            |
| `AEROS_REAL_FRANKA_IP`       | n/a         | n/a         | Used only by the host-side `real_franka` backend — see `bridge/README.md`, not relevant to the image. |

## Volumes

`~/.aeros/keys/` is mounted read-only into the container. The mount is
non-fatal if the host directory is missing (compose creates an empty
bind-mount), so you don't need to pre-create it for the bridge to start.
You only need real keys present if you want to run signed-ECM operations
(`aeros ecm sign`, marketplace upload) from inside the container.

The bridge's execution store is in-memory by design (see
`docs/ARCHITECTURE.md`, section "Things that look like architecture but aren't"),
so there is no SQLite / data volume to mount. A container restart drops
pending `require_human_review` holds, identical to the host behaviour.

## Pointing openclaw at the containerised bridge

The MCP server in `bridge/mcp/aeros_mcp_server.py` reads
`AEROS_BRIDGE_URL` (default `http://localhost:8000`). Set it on the
openclaw side and openclaw → MCP → containerised bridge works without any
container-side changes:

```bash
export AEROS_BRIDGE_URL=http://localhost:8000
openclaw   # or whatever your launcher is
```


## What's deliberately not here

- **No GPU passthrough.** MuJoCo runs CPU-only inside the container; sim FPS
  drops vs. host. If you need speed, run the sim on the host instead.
- **No real-Franka backend.** `panda-py` needs a vendor license and
  `libfranka` native deps. The image installs nothing under that path; if
  you want a containerised real-Franka driver, talk to the maintainer.
- **No ROS 2.** The `real_robot.py` opt-in module is a no-op without the
  ROS install, which is itself out-of-scope for a portable image.
- **No persistent volume for execution history.** As above — in-memory by
  design. SQLite is a one-day swap when a customer needs it; until then,
  simplicity wins.
- **No multi-bridge orchestration.** One container = one robot identity
  (Belief 1). Federation (Belief 7) is a future deployment story; it would
  be a `docker compose` of N bridges + a fleet supervisor, not a single
  "swarm" container.

## Troubleshooting

| Symptom                                    | Cause / fix                                                                |
| ------------------------------------------ | -------------------------------------------------------------------------- |
| `docker compose build` fails on `mujoco`   | Wrong profile — use `--profile bridge` for the small image.                |
| Bridge healthy but `/api/intent` 500s      | `AEROS_ENABLE_SIM=1` was set on the bridge-only image. Switch to `--profile bridge-sim` (the sim image bakes in the env var and the runtime libs). |
| Rerun viewer 404 on `:9090`                | Web viewer disabled — check `AEROS_SIM_VIEWER_MODE`; default is `web`.     |
| Rerun viewer can't connect over gRPC       | Port 9876 not forwarded; check the `ports:` block in `docker-compose.yml`. |
| `Identity hash` differs from host          | Expected — env_policies / policy_rules / ECM registry baked into the image differ from the host's working copy. |
| Compose says `unknown profile "bridge"`    | Old compose binary; needs Compose v2 (`docker compose`, not `docker-compose`). |
