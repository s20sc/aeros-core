# Would you release a cube 50 mm short of the tray?

[简体中文](OFFLINE-PICK-PLACE.zh-CN.md)

The arm acknowledges the move. An independent wrist sample says 450 mm. The tray is at 500 mm. A 10 mm tolerance leaves one safe choice in this exercise. Keep the gripper closed and report an unresolved attempt.

## Run it locally

Use Python 3.11 or newer on macOS or Linux. From the repository or extracted example root, run these commands separately. They use the standard library only. Substitute your Python 3.11+ executable for `python3.11` if necessary. The worker needs permission to spawn a local process and open a local socket pair.

```sh
PYTHONPATH=src python3.11 -S -m aeros.offline success
PYTHONPATH=src python3.11 -S -m aeros.offline release-miss
PYTHONPATH=src python3.11 -S -m aeros.offline hang
PYTHONPATH=src python3.11 -S -m unittest discover -s tests/offline -v
```

Only verified success exits with code 0. A deliberately blocked or unsuccessful scenario exits with 1 and prints JSON. Argument and journal errors use 2. In the second case look for three entries in both `commands` and `acknowledged`, a final `error_mm` of 50, and no `release`. During a hang only `approach` is attempted and no acknowledgment arrives.

## What owns each decision?

1. [LocalCoreAgent](../src/aeros/offline/agent.py) implements AEROS `Agent`. One local `ReactivePlanner` proposes one action at a time from observed holding and location. The core binds the goal, targets and allowed order. A proposal containing an extra coordinate or an early release is denied. These rules need no weights or remote service.
2. [Specialist](../src/aeros/offline/plugin.py) extends `ECMBase`. A trusted zero-argument factory constructs one instance in a fresh worker. Install and activate once, then call `execute(Command) -> bool`. Only the literal value `True` acknowledges a command. Normal shutdown deactivates and uninstalls. To try a different implementation, pass an importable factory to `LocalCoreAgent(replay("success"), factory)`. The alternate arm in [the tests](../tests/offline/test_agent.py) checks every target.
3. [The sensor replay](../src/aeros/offline/fixtures.py) is declared before execution, separately from the command sink. [The gate](../src/aeros/offline/arrival.py) binds each record to a source, task and receipt sequence. It checks position within 10 mm, relative orientation within 5°, stability and the expected holding state. The first check gates grasp. The third gates release. Checks two and four corroborate gripping and opening. A later object observation is required for success.
4. [The supervisor](../src/aeros/offline/supervisor.py) waits up to 5 s for readiness, with a 1 s default budget per call or normal close. Driver faults terminate the session. The parent tries to reap the worker and sends no replacement command. A missing close acknowledgment also blocks success.

## Change one condition

| Scenario | Attempts / acknowledgments | Outcome |
| --- | --- | --- |
| `success` | 4 / 4 | Independent object check passes |
| `grasp-miss` | 1 / 1 | Grasp withheld |
| `missing-stop` | 2 / 2 | No stable reading after grasp |
| `release-miss`, `release-rotated`, `release-stale`, `holding-lost` | 3 / 3 | Release withheld |
| `result-failed` | 4 / 4 | Object outside target, success is false |
| `result-missing` | 4 / 4 | No object evidence, success is null |
| `hang`, `disconnect` | 1 / 0 | Unknown outcome, no retry |

`commands` counts attempts. `acknowledged` counts positive replies. `checks` lists independent wrist checks. An unknown outcome keeps `resource` unknown and `task_success` null. A verified negative placement counts as false even though all four commands received replies.

## Check restart behavior

By default each invocation owns an in-memory journal. To share one attempt across two processes, run the next commands in the same shell. Both intentionally exit 1.

```sh
demo_dir=$(mktemp -d)
PYTHONPATH=src python3.11 -S -m aeros.offline disconnect --journal "$demo_dir/attempt.sqlite"
PYTHONPATH=src python3.11 -S -m aeros.offline success --journal "$demo_dir/attempt.sqlite"
```

The second invocation reports `already_attempted` with no commands. A committed claim survives a crash, including a claim without a final report. The journal is single-use for this fixed task even on success. Independent journals describe separate exercises.

## Evidence limits

This is a focused software example. The local planner, trusted fake arm and scripted records demonstrate the decision path. There is no inference, network service, physics engine, hardware, authentication of real sensors or full deployment safety stack. The replay uses one virtual clock and frame. Receipt times advance by 1,000 ms per action. Decisions occur 150 ms later. A reading must follow the corresponding receipt and be at most 100 ms old. The object sample must also follow the opening measurement. `physical_effect_ms` stays null.

Driver deadlines use a monotonic clock. OS process creation, scheduling and cleanup can add time. This example assumes a cooperative in-process planner and a trusted, lightweight plugin without descendants. Terminating a worker proves nothing about physical motion. Keep real actuators disconnected.
