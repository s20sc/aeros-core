# Hardware integration roadmap (sim → real Franka / Unitree)

This document maps the path from the current sim-only build to a working
real-hardware deployment. It is a planning + due-diligence artifact for
technical advisors who ask "what does it take to put this on a real arm?".
It does not commit to vendors or dates.

For the *why* of the architecture, read [ARCHITECTURE.md](ARCHITECTURE.md)
first. This file picks up where Belief 5 ends ("Boundary protocol, not
API") and shows the seam at which a hardware backend slots in.

---

## 1. Architecture seam

The integration point is the `Robot` ABC at `src/aeros/interfaces.py`. It
is intentionally minimal — six async methods (`move_to`, `grasp`,
`release`, `get_joint_states`, `get_position`, `stop`) plus an
`is_healthy()` probe. Everything above the ABC (governance, audit,
persona, evolution, MCP) is morphology-agnostic and is exercised today by
five separate implementations.

```
+----------------------------------------------------------+
|  Planner   (openclaw / Claude / any MCP-aware LLM)       |
+----------------------------------------------------------+
                       |
              StructuredIntent (canonical schema)
                       v
+----------------------------------------------------------+
|  AEROS bridge — admission / policy / MODIFY / override / |
|  contract / executor / audit + persona + evolution       |
+----------------------------------------------------------+
                       |
               Robot ABC method call
                       v
+----------------------------------------------------------+
|  Backend implementing the Robot ABC                      |
|                                                          |
|  in tree:                                                |
|    runtime/robot.py        MockRobot      (pure Python)  |
|    sim/franka_robot.py     SimulatedFrankaRobot          |
|    sim/go2_robot.py        SimulatedUnitreeGo2Robot      |
|    runtime/ros2_robot.py   ROS2Robot   (stub: cmd_vel)   |
|    runtime/real_robot.py   RealRobot   (stub: Nav2/MoveIt)|
+----------------------------------------------------------+
                       |
                vendor SDK / DDS / EtherCAT
                       v
                    hardware
```

`MockRobot` is the proof that nothing above the ABC depends on simulation:
the full pytest suite + every governance gate works against it. The two
sim backends prove the same point for two morphologies (a Franka Panda
arm and a Unitree Go2 quadruped). The two ROS-based stubs (`ROS2Robot`,
`RealRobot`) lay out the lifecycle a real backend will follow: a
`start()` to bring the rclpy node up, the seven async ABC methods, and a
`shutdown()` that reverses `start()`. Their move / grasp paths today are
deliberately stubbed to publish-Twist-and-sleep so the ABC contract is
exercised but nothing physical happens.

A real-hardware port is therefore a single class. Selection is via the
`AEROS_ROBOT_BACKEND` environment variable read in
`bridge/app/main.py:_build_robot()`; adding a new backend means adding a
branch there and dropping a new file under `src/aeros/runtime/`. Nothing
in `bridge/app/aeros/` (the governance gates) needs to change.

This is not aspirational. The same selection mechanism already chooses
between the Franka arm sim and the Go2 quadruped sim today. Real
hardware is a third option, not a rewrite.

---

## 2. Concrete integrations

What changes between a simulated and a real backend is small and
contained: the ABC implementation file, its SDK dependency, and a few
config knobs. What does **not** change: every file in
`bridge/app/aeros/`, the audit trace, the persona profile, the ECM
contracts, the evolution registry, and every test under
`tests/governance/`.

**Franka Panda arm**

- SDK: `libfranka` (C++; vendor-supplied, governed by Franka's EULA);
  Python via `panda-py` (community wrapper that links libfranka and
  exposes a `panda_py.Panda` controller).
- Real-time path: libfranka's 1 kHz control loop requires a
  `PREEMPT_RT`-patched Linux kernel; control commands stream over the
  Franka Control Interface (FCI) Ethernet link. AEROS's `move_to`
  posts a cartesian goal; libfranka's internal motion generator
  handles trajectory shaping.
- Reused as-is: the DLS IK solver in `src/aeros/sim/ik.py` is a valid
  seed for cartesian-to-joint conversion; libfranka can also be used
  directly with cartesian goals and skip the in-process IK call.
- Risks: (a) FCI license is per-arm and gates redistribution; (b)
  `PREEMPT_RT` is mandatory — a stock kernel cannot meet the 1 kHz
  deadline; (c) the gripper is a separate `franka_gripper` action
  with its own force-control semantics; mapping `grasp(target)` to it
  requires a vision hand-off because libfranka does not know object
  names.

**Unitree Go2 quadruped**

- SDK: `unitree_sdk2_python` (Python bindings over the C++
  `unitree_sdk2`, which talks to the robot via DDS on the wired or
  WiFi link).
- The Go2 ships with vendor locomotion running on its onboard
  computer; AEROS's `move_to` does not need to compute gait. It posts
  a goal pose / velocity to the high-level sport client and reads
  odometry back. Our sim's hand-rolled trot gait is not used in the
  real path.
- Risks: (a) the high-level API is closed-loop — emergency-stop is a
  separate channel and must be wired through the bridge's
  `RuntimeSafety` exit, not only `Robot.stop()`; (b) DDS reliability
  on consumer WiFi is the production failure mode — wired connection
  or a designated 5 GHz channel is needed; (c) firmware updates
  break the SDK contract; the integration must pin a firmware
  version.

**Unitree H1 humanoid**

- Same `unitree_sdk2_python` family; locomotion runs onboard. Adds
  bimanual manipulation, which the ABC does not yet model (current
  semantics are single-arm). H1 will need a new ECM and a small ABC
  extension for the second end-effector.

For all three, the StructuredIntent schema, every governance gate, the
audit chain, persona, evolution, and ECM contract loading are
unchanged. The hardware port is contained to one backend class plus an
extras group (`aeros[hw-franka]`, `aeros[hw-unitree]`) pinning the SDK.

---

## 3. Timeline + prerequisites

Estimates are wall-clock for one engineer, assume hardware on hand, and
explicitly do not include certification time (see section 4).

**Franka Panda arm — 1 to 2 weeks of customer-side bring-up**

What is in tree today (no hardware required):

- `src/aeros/runtime/real_franka.py` — `RealFrankaRobot(Robot)` adapter
  that wraps `panda-py` / `libfranka`. Lazy-imports the SDK so the
  module loads on workstations without a Franka attached. Uses the
  same `Robot` ABC the simulator does, so the bridge swaps backends
  with zero governance changes.
- `bridge/app/main.py:_build_robot` recognises `AEROS_ROBOT_BACKEND=
  real_franka`. The bridge constructor calls `await robot.connect()`
  in lifespan; failures degrade to mock-ECM (logged as WARNING in
  `/tmp/aeros-bridge.log`) instead of crashing the service.
- Workspace bounds + force cap defaults that mirror the
  `sim_relaxed` env policy live in `RealFrankaConfig`. A real
  deployment overrides them via env vars (`AEROS_REAL_FRANKA_IP`,
  `AEROS_REAL_FRANKA_JOINT_SPEED`, `AEROS_REAL_FRANKA_CART_SPEED`,
  `AEROS_REAL_FRANKA_MAX_FORCE_N`) or by editing the config in the
  bridge module.

What still requires the customer:

- Prereq: arm + FCI license + workstation on a `PREEMPT_RT` kernel +
  `libfranka` at vendor-recommended version + `panda-py` installed.
- Connectivity smoke (~2 days): confirm `panda-py` reaches the arm
  with the bridge disabled (just a `Panda(ip).get_position()` smoke).
- Governed dry-run (~2 days): turn on the bridge with
  `AEROS_ROBOT_BACKEND=real_franka` and run the regression scenarios
  at conservative speed factors (default 0.1).
- Calibration (~3 days): tune workspace bounds + force cap against the
  customer's real F/T sensor calibration. Add an `aeros[hw-franka]`
  install extra that pulls panda-python at the right version.
- Contingency (~3 days): FCI quirks (the cartesian goal generator
  rejects some inputs the sim accepts); calibration of `RuntimeSafety`
  force bounds against the real F/T sensor.

**Unitree Go2 quadruped — 2 to 3 weeks**

- Prereq: Go2 + quiet 5 GHz network or wired link + pinned firmware +
  `unitree_sdk2_python` installed.
- Week 1: stand up DDS connectivity; characterise odometry-stream
  reliability under load (the single biggest unknown).
- Week 2: implement `RealUnitreeGo2Robot(Robot)`; route the SDK's
  emergency-stop channel through `RuntimeSafety` so the bridge can
  trigger a hardware stop independent of the high-level locomotion.
- Week 3: contingency for DDS reliability + firmware-version drift;
  regression-harness integration.

**Unitree H1 humanoid — 1 to 2 months**

- Prereq: H1 in a manipulator-equipped configuration + the same SDK
  family.
- Time is dominated by the second-arm modelling decision (extend the
  ABC vs. parametrise per-ECM by arm id) and a new manipulation ECM,
  not by SDK plumbing. Locomotion reuses the Go2 work.

---

## 4. What is not solved

These are honest unknowns, not items hidden behind "v2".

- **Real-time guarantees on Linux.** AEROS today is single-process
  with the bridge; a `PREEMPT_RT` kernel is required for libfranka's
  1 kHz loop. The bridge itself does not need real-time; the vendor
  SDK does. Worst-case bridge-to-SDK latency under governance load
  has not been characterised. Related: the simulator is also
  same-process today and would inherit the bridge's failure modes.
  The designed answer for splitting MuJoCo + Rerun into a watchdog-
  managed subprocess (the production-shape architecture) is part of
  the AEROS design. Real-hardware
  ports do not need that split — they live below the `Robot` ABC
  already.
- **Safety certification.** `RuntimeSafety`'s force / velocity /
  workspace gate is a runtime check, not an IEC 61508 / ISO 13849
  artifact. Deployment near humans needs a separate certified E-stop
  independent of AEROS — Franka's own certified stop on the arm,
  Unitree's hardware key on the quadruped.
- **Sim-to-real gap.** The sim uses MuJoCo's contact model, not the
  arm's own dynamics. Force readings, gripper success rates, and
  velocity profiles will differ. The `governance` behaviour
  is preserved across this gap; the `physics` behaviour is not.
- **Vendor SDK churn.** libfranka tracks Franka's EULA and ABI;
  `panda-py` follows libfranka. Unitree's SDK breaks across firmware.
  Pinning versions and tracking upstream is operational work, not
  one-time integration.

---

## 5. Why we don't ship a real-hardware integration today

Focus and capital efficiency. The product claim is "governance is the
hard part; backends are pluggable" — and the four ABC implementations
already in tree (mock, two sim, two ROS stubs) demonstrate the claim
end-to-end. A real-hardware port costs an arm, a workspace, and weeks
of validation that does not move the governance story forward. We will
do it when a customer or design partner asks for a specific arm; until
then, the sim exercises the ABC contract at zero capital cost, and
this document is the written answer to "what's the path?".
