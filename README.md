<p align="center">
  <img src="docs/assets/hero.png" alt="AEROS — a runtime governance layer for LLM-driven robots" width="720">
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: AGPL-3.0 + Apache-2.0" src="https://img.shields.io/badge/license-AGPL--3.0%20%2B%20Apache--2.0-0066ff"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-00c2a8">
  <a href="https://aerosbot.com/research"><img alt="Research papers" src="https://img.shields.io/badge/papers-arXiv-0066ff"></a>
  <a href="https://aerosbot.com"><img alt="Website" src="https://img.shields.io/badge/web-aerosbot.com-00c2a8"></a>
  <img alt="Tests" src="https://img.shields.io/badge/tests-2483-0066ff">
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a>
</p>

# AEROS

**A runtime governance layer for LLM-driven robots.** The LLM proposes; AEROS
decides what is admissible in the physical world.

> *Any planner. Any backend. The governance lives in between.*

**Website:** [aerosbot.com](https://aerosbot.com)

AEROS sits between an LLM agent and a physical robot. Every action proposed
by the LLM passes through admission (capability check), policy (env-scoped
rules), contract (versioned ECM compatibility), runtime safety (force /
velocity / workspace bounds), and human override (5 authority modes) before
an actuator moves. Every decision lands in a structured, cause-id-linked
audit trace — and the agent's identity stays byte-stable across capability
upgrades, backend swaps, and deployment migrations.

Sandbox runtimes such as NVIDIA's OpenShell isolate what an agent process
can touch — filesystem, network, processes, inference. AEROS governs the
layer those runtimes are blind to: which *embodied individual* is acting,
under whose authority, within which behavioural envelope, with what
auditable history. **OpenShell governs the infrastructure; AEROS governs
the individual.** The two compose.

**[Try one local agent and a specialist arm](docs/OFFLINE-PICK-PLACE.md)**

The arm accepts the move. A separate measurement puts it 50 mm short of the tray.
See why the core withholds release. Run from this checkout with Python 3.11+
on macOS or Linux. The example uses a rule planner and a fake driver.

```sh
PYTHONPATH=src python3.11 -S -m aeros.offline success
PYTHONPATH=src python3.11 -S -m aeros.offline release-miss
```

The second command deliberately exits with code 1. Inspect the last wrist check.

---

## Architecture at a glance

<p align="center">
  <img src="docs/assets/architecture.png" alt="AEROS architecture: LLM planners → StructuredIntent → AEROS governed runtime (admission, policy, contract, runtime safety, override; ECM protocol, persistent agent, memory, evolution, fleet, marketplace, audit chain) → perception, navigation, VLA loop → robot backends" width="640">
</p>

<details>
<summary>Text version (full detail)</summary>

```
             LLM planners / agent frameworks (OpenClaw, MCP clients, your own)
                  │
                  │  StructuredIntent (boundary protocol, Apache-2.0 schemas)
                  ▼
   ┌───────────────────────────────────────────────────────────────────┐
   │  AEROS governed runtime                                 [in-repo] │
   │                                                                   │
   │   provider SDK ─ mcp server ─ openclaw plugin      (Apache-2.0)   │
   │        │                                                          │
   │        ▼                                                          │
   │   admission → policy → contract → runtime safety → override       │
   │   (governance gates; every verdict lands in the audit chain)      │
   │        │                                                          │
   │   ECM capability protocol (versioned, signed, sandboxed)          │
   │   persistent agent: PersonaCore (frozen) + PersonaAdaptive        │
   │   episodic memory → semantic consolidation → active dreaming      │
   │   evolution: gated upgrades, shadow mode, governed rollback       │
   │   fleet: registry, trust, delegation, recovery                    │
   │   marketplace: capability registry, signing, certification        │
   │   audit: hash-linked chain, Ed25519 signing, migration bundles    │
   │        │                                                          │
   └────────┼──────────────────────────────────────────────────────────┘
            ▼
   perception (RGB-D detection) · navigation (costmap + A*) · VLA loop
   robot backends: MuJoCo sim (Franka, Go2, G1) · ROS 2 / real-robot bring-up
   [in-repo]                       ┆
                                   ┆  benchmark suite, narrated demos
                                   ┆  [roadmap]
```

</details>

## What's in the box

| Capability | Status |
|---|---|
| Governance gates (admission / policy / contract / runtime safety / override) | **in-repo** |
| ECM capability protocol (versioned packages, Ed25519 signing, process sandbox + seccomp) | **in-repo** |
| Audit chain (hash-linked, signed, cause-id provenance) | **in-repo** |
| Persistent agent (frozen `PersonaCore`, adaptive overlay, `identity_hash` invariants) | **in-repo** |
| Episodic memory + semantic consolidation + active dreaming | **in-repo** |
| Capability evolution (validator → shadow → canary pipeline, governed rollback) | **in-repo** |
| Cross-deployment migration (signed bundles, byte-equal identity) | **in-repo** |
| Fleet coordination (registry, trust, delegation, recovery) | **in-repo** |
| Capability marketplace (registry server, certification, billing hooks) | **in-repo** |
| Provider SDK + JSON schemas (`StructuredIntent` boundary protocol) | **in-repo**, Apache-2.0 |
| MCP server (any MCP-aware LLM can drive a governed robot) | **in-repo**, Apache-2.0 |
| OpenClaw plugin (TypeScript) | **in-repo**, Apache-2.0 |
| FastAPI bridge + MuJoCo sim backends (Franka, Unitree Go2, Unitree G1) | **in-repo** |
| ROS 2 / real-robot adapters (locomotion is live; gripper feedback still open-loop — treat as hardware-bring-up scaffolding) | **in-repo** |
| Perception (RGB-D detection, SHA-256-pinned lazy weights) + navigation (costmap + A*), wired end-to-end via bridge ECM executors | **in-repo** |
| Governed VLA loop (sidecar-isolated inference; deterministic stub + SmolVLA backends) | **in-repo** |
| Reproducibility benchmark suite + leaderboard | roadmap |
| Governed CaP-Agent0 integration (code-as-policy agent under AEROS governance) | roadmap, in progress |

## Quick start

```bash
git clone https://github.com/s20sc/aeros-core.git
cd aeros-core
make setup              # venv + runtime/dev/bridge/mcp deps
make test-fast          # smoke the suite
make bridge-foreground  # governed FastAPI bridge, in this terminal
```

See [`docs/QUICKSTART.md`](docs/QUICKSTART.md) for the full walk-through,
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the seven core beliefs
the codebase is organised around, and [`docs/ECM_GUIDE.md`](docs/ECM_GUIDE.md)
to write your first governed capability module.

For a fresh machine (CI box, collaborator's laptop, demo VM):

```bash
cd docker
docker compose --profile bridge     up --build   # bridge only, mock robot
docker compose --profile bridge-sim up --build   # bridge + MuJoCo sim
```

## What's not in this release yet

Kept back on maturity grounds, not licensing ones — each ships when it
meets the bar the in-repo modules already clear:

* **Generated API reference.** The previous hand-written reference
  described a superseded synchronous robot interface; an accurate
  reference generated from the current `aeros.interfaces` follows with
  the docs-site rework.
* **Benchmark suite + leaderboard.** The governance benchmark
  (scenario YAMLs, matrix runner, scoring) is being reworked for
  cross-runtime comparability before it lands publicly.
* **Narrated demos.** The investor/walk-through demo drivers lean on the
  benchmark harness above and follow it.
* **Governed CaP-Agent0** — running a code-as-policy agent inside AEROS
  governance, competence held equal, governance on/off measured — is in
  progress on the roadmap.

The research behind the shipped modules — identity-preserving evolution,
federated single-agent robotics, persistent episodic memory, governed
individuation — is published as a series of AEROS papers; see
[Citation](#citation).

## License

AEROS is dual-licensed:

* **AGPL-3.0-or-later** for the repository as a whole ([LICENSE](LICENSE)) — use
  it, study it, modify it; if you run a modified AEROS as a network
  service, share your changes.
* **Apache-2.0** for the integration surfaces third parties must build
  against: [`src/aeros/interfaces.py`](src/aeros/interfaces.py),
  [`src/aeros/providers/`](src/aeros/providers/),
  [`src/aeros/mcp/`](src/aeros/mcp/), [`bridge/schemas/`](bridge/schemas/),
  [`ecm_library/`](ecm_library/), and
  [`openclaw-plugin/`](openclaw-plugin/) (each carries its own LICENSE).
  Writing a planner adapter, an ECM, or an MCP integration never obligates
  your code.

**Commercial licensing is available** for deployments that cannot adopt
the AGPL — contact the maintainer. External contributions will require a
CLA (to keep dual licensing possible); the process lands with the first
accepted PR.

## Trademark

The AEROS name, logo, and related identity assets are not granted for
unrestricted commercial branding use. Forks and derivative works must not
imply official affiliation with the original AEROS project. See
[TRADEMARK.md](TRADEMARK.md).

## Citation

If you use AEROS in research, please cite the relevant AEROS paper(s) —
the papers are the theoretical foundations, this repository is the
engineering implementation. A [`CITATION.cff`](CITATION.cff) is provided
for citing the codebase itself.
