# AEROS Simulation

Gazebo-based simulation environment for AEROS robot manipulation experiments.

## Requirements

| Dependency | Version | Notes |
|---|---|---|
| ROS 2 | Humble or newer | Source before running |
| Gazebo | 11+ (Classic) or Harmonic | Must match ROS 2 distro |
| xacro | Bundled with ROS 2 | Used to generate URDF |
| python3-launch-ros | Bundled with ROS 2 | Required for launch files |
| AEROS Python package | Current | `pip install -e .` from repo root |

## Directory Structure

```
simulation/
├── config/
│   └── ros2_control.yaml       # ros2_control parameters (diff-drive + joint state)
├── launch/
│   ├── robot.launch.py         # General-purpose robot launch (any world)
│   └── kitchen_sim.launch.py   # Kitchen scene launch (Gazebo + optional robot)
├── models/                     # Standalone reusable Gazebo models
│   ├── table/                  # Wooden table (1.2 x 0.8 x 0.75 m)
│   ├── cup/                    # Red cylindrical cup (r=0.04, h=0.10 m)
│   ├── bowl/                   # Blue flat-cylinder bowl (r=0.07, h=0.06 m)
│   └── block/                  # Green cubic block (0.05 m side)
├── urdf/
│   └── robot.xacro             # AEROS differential-drive robot model
├── worlds/
│   ├── empty.world             # Bare Gazebo world (ground + light)
│   └── kitchen_simple.world    # Tabletop kitchen scene with objects
└── run_demo.sh                 # One-command demo launcher
```

## Models

All models use inline primitive geometry (no external meshes or model databases).

| Model | Shape | Dimensions | Mass | Colour |
|---|---|---|---|---|
| table | Box + 4 legs | 1.2 x 0.8 m surface at 0.75 m height | static | Brown |
| cup | Cylinder | r=0.04 m, h=0.10 m | 0.1 kg | Red |
| bowl | Flat cylinder | r=0.07 m, h=0.06 m | 0.15 kg | Blue |
| block | Cube | 0.05 m side | 0.05 kg | Green |

## Kitchen World Object Positions

Objects are placed on the tabletop (z=0.75 m):

| Object | X | Y | Z (centre) |
|---|---|---|---|
| cup | 0.30 | 0.10 | 0.800 |
| bowl | 0.00 | -0.20 | 0.780 |
| block | -0.20 | 0.15 | 0.775 |

## How to Launch

### Option 1: One-command demo script

```bash
# From the repo root:
./simulation/run_demo.sh              # headless + AEROS agent
./simulation/run_demo.sh --gui        # with Gazebo GUI
./simulation/run_demo.sh --no-agent   # Gazebo only
./simulation/run_demo.sh --task="move the block next to the cup"
```

### Option 2: ROS 2 launch directly

```bash
# Source ROS 2 first
source /opt/ros/humble/setup.bash   # adjust distro name as needed

# Kitchen scene only (no robot)
ros2 launch simulation kitchen_sim.launch.py

# Kitchen scene with GUI
ros2 launch simulation kitchen_sim.launch.py gui:=true

# Kitchen scene + spawn robot
ros2 launch simulation kitchen_sim.launch.py spawn_robot:=true
```

### Option 3: Generic world launch

```bash
ros2 launch simulation robot.launch.py world:=kitchen_simple
```

## Adding the models directory to Gazebo

If Gazebo cannot find the models, export the path manually:

```bash
export GAZEBO_MODEL_PATH="$(pwd)/simulation/models:${GAZEBO_MODEL_PATH}"
```

The `kitchen_sim.launch.py` sets this automatically via `SetEnvironmentVariable`.

## Current Status

**Scene files created — awaiting ROS 2 integration testing.**

- [x] `worlds/kitchen_simple.world` — SDF scene with table and three objects
- [x] `models/table`, `models/cup`, `models/bowl`, `models/block` — standalone models
- [x] `launch/kitchen_sim.launch.py` — kitchen-specific launch file
- [x] `run_demo.sh` — one-command demo launcher
- [ ] End-to-end test with Gazebo Harmonic + ROS 2 Humble
- [ ] AEROS agent integration verified against `/joint_states` and camera topics
- [ ] Robot arm model (current model is diff-drive only; manipulation requires arm)
