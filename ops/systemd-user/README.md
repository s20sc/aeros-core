# systemd-user service templates

Reference unit files for running the AEROS bridge as a `systemd --user`
service on a Linux workstation. Copy whichever you want into
`~/.config/systemd/user/` and adjust `WorkingDirectory` / `ExecStart` paths
to point at your checkout.

## aeros-bridge.service

The bridge HTTP service on `127.0.0.1:8000`, restart-on-failure, logs to
`/tmp/aeros-bridge.log` with a 10 MB cap and 3 rotated backups. Two
`Environment=` lines control sim mode:

```
Environment=AEROS_ENABLE_SIM=1            # bridge constructs SimulatedFrankaRobot
Environment=AEROS_SIM_VIEWER_MODE=none    # Rerun viewer is operator-launched (`make viewer`)
```

`viewer_mode=none` is the current default: the bridge does not host
a Rerun viewer in-process. Run `make viewer` separately when you want
the visual surface; data still streams from bridge to viewer over
gRPC. The `web` mode (bridge hosts gRPC + browser viewer at :9090)
remains available but is intermittently slow on cold-start due to a
rerun-sdk startup quirk — flip the env var locally if you accept the
trade-off.

Comment both lines out to fall back to the mock robot (faster
startup, governance-only smoke tests).

Install:

```bash
cp ops/systemd-user/aeros-bridge.service ~/.config/systemd/user/
# edit WorkingDirectory + ExecStart paths to match your checkout
systemctl --user daemon-reload
systemctl --user enable --now aeros-bridge.service
```

The repo's `Makefile` automates lifecycle once installed:

```bash
make bridge-up     # start
make bridge-down   # stop
make bridge-status # systemctl + endpoint readiness
make bridge-logs   # tail the log
make bridge-logs-clean Y=1 # truncate active + rotated bridge logs
make -- bridge-logs-clean -y # same cleanup using the -y target form
```
