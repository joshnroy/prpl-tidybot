# PRPL Tidybot

![workflow](https://github.com/Princeton-Robot-Planning-and-Learning/prpl-tidybot/actions/workflows/ci.yml/badge.svg)

Code for the real TidyBot++ robot and a real-to-sim-to-real pipeline that
lets agents written against a kinder simulator drive the real environment
(or, for development, a `FakeInterface` or sim shadow).

## For Agents

> [!WARNING]
> **Do not trust this section, or the code, blindly.** It describes one room on one
> date, and the skills move a real robot. Before running anything with `mode=real`,
> read the code you are about to call and **check with a human who is standing by the
> robot, hand on the e-stop**. Run it first in `mode=fake` and then `mode=sim`.

> [!WARNING]
> **The skills are overfit to our objects and will likely need generalizing.** They
> were tuned on one 5 cm blue cube, one cardboard bin and one red-labelled bottle
> (`+object=bottle`):
> - the cube's silhouette fit and its upright test;
> - the bin's colour/saturation mask and box size;
> - the gripper's "held" band (`grasp_min`/`grasp_max`, measured on the cube);
> - the grasp heights and pad clearances;
> - the toss parameters' safe box.
>
> A different object, bin or floor will probably need new perception and new
> grasp/toss numbers, not just a config tweak.

The pick-and-toss skills are a library to build on. You do not need hitl-pmp or any
practice/learning framework to use them.

**Videos** (real robot, 2026-11-13):

- [One pick-and-toss cycle from the ceiling cameras](docs/videos/pick-and-toss-ceiling.mp4)
  (85 s): `observe()` → `pick()` → drive → `toss()` into the far-side bin → retract.
  The banner shows each skill call.
- [The same pick from the wrist camera](docs/videos/pick-wrist-camera.mp4) (15 s):
  hover, align with the wrist camera, descend, close.

### Skills at a glance

**Closed loop** means the skill corrects its motion from measurements while it runs.
**Open loop** means it executes a plan made from one look and checks only the outcome.

| Skill | What it does | Open / closed loop | Visual servoing? | Arm controller | Implementation |
| --- | --- | --- | --- | --- | --- |
| `observe()` | One ceiling-camera round: robot, bin, cube, `holding`, `can_pick` | n/a (sensing only) | No (ceiling cameras, one look) | none | [`TossingSkills.observe`](src/prpl_tidybot/skill_server.py)<br>[`bin_localizer.py`](src/prpl_tidybot/bin_localizer.py)<br>[`cube_localizer.py`](src/prpl_tidybot/cube_localizer.py) |
| `pick()`: **cube** (default) | Top-down grasp of the 5 cm cube, off the floor or out of the bin; ends in the carry pose | **Closed loop**, except the last few cm. It re-localizes the cube from the ceiling at the standoff, then servoes laterally on the wrist camera at the hover until within 8 px. The descent is blind (the camera cannot see the cube that close): the compliant controller corrects it from the measured error, and the non-compliant controller trusts the onboard position loop with no outer correction. The grasp is checked from the gripper reading, and a miss is retried | **Yes.** Lateral wrist-camera servo at the hover (`pick.top_down.lateral_servo`); the descent is not servoed | `arm_controller`: **non-compliant** under `skill_server.yaml`, **compliant** under `toss_cycles.yaml` | [`TossingSkills.pick`](src/prpl_tidybot/skill_server.py)<br>[`_grasp_at`](src/prpl_tidybot/robot_skills.py), [`InBinPick`](src/prpl_tidybot/robot_skills.py), [`_build_lateral_servo`](src/prpl_tidybot/robot_skills.py)<br>[`top_down_pick.py`](src/prpl_tidybot/top_down_pick.py)<br>[`visual_servo/top_down_cube.py`](src/prpl_tidybot/visual_servo/top_down_cube.py) |
| `pick()`: **bottle** (`+object=bottle`) | Top-down grasp across a lying 20 oz bottle, found by its red label; floor only, since the in-bin pick is disabled and a bottle in the bin is refused (`dump_bin` it instead) | **Open loop.** It goes to the hover and descends straight to the grasp computed from the ceiling look. Two wrist-camera *checks* gate it: at the hover, one frame decides which end is the neck, and the wrist turns half a turn if needed; after the carry, one frame checks that the bottle is still in the hand, and a miss is retried | **No.** The lateral servo is disabled: it tracks the blue cube's hue, cannot see the red bottle, and does see the blue bin | **non-compliant**, always (`conf/object/bottle.yaml`: the compliant hover was 47 mm off) | [`TossingSkills.pick`](src/prpl_tidybot/skill_server.py) → [`_grasp_at`](src/prpl_tidybot/robot_skills.py)<br>[`bottle_localizer.py`](src/prpl_tidybot/bottle_localizer.py)<br>[`bottle_neck.py`](src/prpl_tidybot/bottle_neck.py), [`wrist_hold.py`](src/prpl_tidybot/wrist_hold.py)<br>[`conf/object/bottle.yaml`](conf/object/bottle.yaml) |
| `toss(standoff, speed, release_ms, direction)` | Drive to a pose facing the bin, wind up, swing, release, retract, look where the cube landed | **Open loop.** The swing is a pre-planned 1 kHz trajectory with a release at a fixed cycle, and the landing is only observed afterwards. The drive to the toss pose is closed loop on the base's map pose | No (ceiling cameras before and after) | wind-up **non-compliant**; swing is a 1 kHz position trajectory (neither controller); retract **compliant** | [`TossingSkills.toss`](src/prpl_tidybot/skill_server.py)<br>[`plan_aimed_toss`](src/prpl_tidybot/aimed_toss.py), [`RealTossBounds`](src/prpl_tidybot/aimed_toss.py)<br>[`toss_windup_pose`](src/prpl_tidybot/toss.py), [`plan_toss_swing`](src/prpl_tidybot/toss.py)<br>[`Arm.toss`](src/prpl_tidybot/third_party/arm_server.py) |
| `dump_bin()` | Grasp the bin's near rim, lift, turn, tip it out, put it back, let go | **Open loop** waypoints from one look, with one check: the gripper reading on the rim, before lifting | No | `arm_controller` | [`TossingSkills.dump_bin`](src/prpl_tidybot/skill_server.py)<br>[`plan_dump`](src/prpl_tidybot/robot_skills.py), [`_dump_bin`](src/prpl_tidybot/robot_skills.py)<br>[`bin_pour.py`](src/prpl_tidybot/bin_pour.py) |
| `place(x, y)` (in-process only) | Carry the held cube to (x, y) and set it down | **Open loop** from one look (no wrist servo); the descent is corrected like `pick()` under compliant | No | `arm_controller` | [`TossingSkills.place`](src/prpl_tidybot/skill_server.py)<br>[`_place_top_down`](src/prpl_tidybot/robot_skills.py) |
| `retract()`, `go_home()` | Fold the arm; `go_home` also drives to the home pose | Closed loop in joint space and on the base pose, with no perception | No | **compliant** | [`TossingSkills.retract`](src/prpl_tidybot/skill_server.py), [`go_home`](src/prpl_tidybot/skill_server.py)<br>[`_retract`](src/prpl_tidybot/robot_skills.py), [`_drive_to`](src/prpl_tidybot/robot_skills.py) |
| `open_gripper()` | Open the gripper where the arm is | Waits until the gripper reading stops changing | No | **compliant** (arm held in place) | [`TossingSkills.open_gripper`](src/prpl_tidybot/skill_server.py)<br>[`_set_gripper`](src/prpl_tidybot/robot_skills.py) |
| `stop()` | Halt arm and base; the skill in progress raises | n/a | No | the onboard controller's Stop | [`TossingSkills.stop`](src/prpl_tidybot/skill_server.py) |
| `can_pick()`, `can_dump_bin()` | Dry runs; nothing moves | n/a | No | none | [`TossingSkills.can_pick`](src/prpl_tidybot/skill_server.py) → [`plan_pick`](src/prpl_tidybot/robot_skills.py)<br>[`TossingSkills.can_dump_bin`](src/prpl_tidybot/skill_server.py) → [`plan_dump`](src/prpl_tidybot/robot_skills.py) |

**The two arm controllers:**

- **non-compliant** is Kortex's onboard position controller (`move_angular`; the
  config value is `angular`). It is stiff,
  lands within about 0.1°, and runs with our torque loop *released*.
- **compliant** is our 1 kHz torque loop (`JointCompliantController`), fed by streamed
  joint targets (`execute_action`). It is soft and settles a few degrees short.

`pick.top_down.arm_controller` chooses the controller for `pick`, `dump_bin` and
`place`, and the default differs by entry point: **non-compliant** (`angular`) under
[`conf/skill_server.yaml`](conf/skill_server.yaml), **compliant** under
[`conf/toss_cycles.yaml`](conf/toss_cycles.yaml) and in the code. The base is not
affected by this setting: it always drives under its own 10 Hz loop, closed on the map
pose from the ceiling markers.

### 1. Skill implementations (for porting into other projects)

Everything below is in `src/prpl_tidybot/`. Cite symbols, not line numbers.

- **Perception.** The ceiling cameras localize the robot (markers on the base), the bin
  ([`bin_localizer.py`](src/prpl_tidybot/bin_localizer.py): a colour-mask box fit) and
  the cube ([`cube_localizer.py`](src/prpl_tidybot/cube_localizer.py): a silhouette fit,
  whose IoU also decides `cube_upright`). The wrist camera
  ([`visual_servo/top_down_cube.py`](src/prpl_tidybot/visual_servo/top_down_cube.py))
  is used only for the pick's lateral servo and the hold checks.
- **Pick.** [`top_down_pick.py`](src/prpl_tidybot/top_down_pick.py) holds the
  geometry: where the base parks relative to the cube, and the hover and grasp IK
  (`top_down_joint_targets`). It is a port of Jimmy Wu's TidyBot `pick_object`. In
  [`robot_skills.py`](src/prpl_tidybot/robot_skills.py), `plan_pick` is the dry run,
  `InBinPick` handles the out-of-bin variant (approach over the rim, wall clearance),
  and `_grasp_at` runs the motion through a `_Mover`: `_AngularMover` (non-compliant) or
  `_CompliantMover`, the latter with the corrected descent. `_build_lateral_servo`
  builds the wrist-camera servo.
- **Toss.** [`toss.py`](src/prpl_tidybot/toss.py) holds the throw itself:
  `toss_windup_pose(heading)` and `plan_toss_swing(...)`, a trapezoidal joint
  trajectory that opens the gripper at cycle `release_ms`. It is a port of Jimmy Wu's
  `KinovaArm.toss`, and `third_party/arm_server.py`'s `toss` executes it.
  [`aimed_toss.py`](src/prpl_tidybot/aimed_toss.py) chooses where to stand:
  `aimed_toss_pose` / `plan_aimed_toss` take the bin, standoff and direction,
  `RealTossBounds` holds the safe parameter box, and `Workspace` holds the drivable box
  and barrier.
- **Dump.** [`bin_pour.py`](src/prpl_tidybot/bin_pour.py) holds the rim-grasp and
  roll geometry, and `plan_dump` / `_dump_bin` in `robot_skills.py` plan and run it.
- **Drive.** `_drive_to` in `robot_skills.py` plans a path that respects the workspace
  (`Workspace.plan_path`) and runs each straight leg with the `Kinematic3DPlanExecutor`
  from `real_sim/`.
- **Sim twins.** `mode=sim` ([`sim_robot.py`](src/prpl_tidybot/sim_robot.py)) runs the
  same skill code against a kinematic TidyBot, with both controllers' velocity and
  acceleration limits modelled. It is the quickest way to see what a skill commands.

### 2. Server architecture

- [`skill_server.py`](src/prpl_tidybot/skill_server.py) is the only implementation of
  the skills, and its module docstring is the API contract. `TossingSkills` runs them
  in-process; `TossingRobotClient` calls the same skills over RPC from another machine.
- The skill server runs **on the NUC**, next to the base server (port 50000) and the
  arm server (port 50001), so the time-critical loops stay local: the 10 Hz drive, the
  streamed arm moves and the 1 kHz toss swing. It serves one RPC call per skill on port
  50002 through `multiprocessing.managers.BaseManager`, the same mechanism as the arm
  server, authenticated with `third_party.constants.RPC_AUTHKEY`.
- There are two entry points over the same `TossingSkills`:
  - [`scripts/skill_server.py`](scripts/skill_server.py) +
    [`conf/skill_server.yaml`](conf/skill_server.yaml) serves the skills to a planner
    on the LAN. It never prompts.
  - [`scripts/toss_cycles.py`](scripts/toss_cycles.py) +
    [`conf/toss_cycles.yaml`](conf/toss_cycles.yaml) runs pick → drive → toss in a
    fixed loop, in-process, asking on stdin before every action in `mode=real`.
- Robot bring-up (power, networking, starting the arm and base servers) is in
  [`docs/onboarding/onboarding.md`](docs/onboarding/onboarding.md).

```bash
python scripts/skill_server.py mode=real   # or mode=fake (no robot), mode=sim (kinematic TidyBot)
```

```python
from prpl_tidybot.skill_server import TossingRobotClient
from prpl_tidybot.third_party.constants import RPC_AUTHKEY

robot = TossingRobotClient("<nuc ip>", 50002, RPC_AUTHKEY)
obs = robot.observe()
if obs["can_pick"]["feasible"]:
    robot.pick()
    robot.toss(standoff=1.2, speed=120.0, release_ms=600.0)  # direction=None: the spot's default
```

- **Served skills:** `observe`, `can_pick`, `pick`, `toss`, `can_dump_bin`, `dump_bin`,
  `open_gripper`, `retract`, `go_home` and `stop`. Every reply is a plain dict in the
  **map frame**, in metres and radians.
- **Logging:** every call is logged to `<log dir>/skill_calls.jsonl` (arguments, reply
  or error, times). Arm joints, gripper and base poses are sampled into
  `motion.jsonl`. The ceiling cameras film `ceiling.mp4`, with the call in progress
  stamped on each frame, and each pick films `pick_NNN_wrist.mp4`. The videos above
  come from exactly these files.

### Oddities: read before you build on these

- **Calibrated to one room.** The configs hardcode what we measured on 2026-10-20: the
  barrier tape, the bin's two spots, the home/toss pose, the camera extrinsics and the
  bin's colour mask. Re-measure `conf/` (`same_side_practice.yaml`,
  `toss_cycles.yaml`, `skill_server.yaml`, `conf/lab`, the calibration files) before
  trusting the localizer or any toss pose anywhere else.
- **The two entry points pick different controllers.** `skill_server.yaml` picks with
  **non-compliant** (`angular`), while `toss_cycles.yaml` and the code default use
  **compliant**. The
  same `pick()` therefore moves differently depending on how it was launched.
- **Joint readings freeze under the non-compliant controller.** While the torque loop is
  released, the arm server's joint reading is frozen at the moment of release. Seed IK
  from the mover's own record, not from `get_arm_state()`. In run 10, an IK seeded
  from the frozen reading flipped branch.
- **Toss parameters have hard limits.** `real_toss_bounds` allows a standoff of
  0.9–1.45 m, a speed of 100–140 deg/s and a release of 500–850 ms. Anything outside
  them **raises `ValueError` before moving**. So does a toss pose across the barrier,
  off the drivable box or on top of the bin.
- **`direction=None` does not aim from where the robot is.** It uses a fixed throw
  azimuth per bin spot (`toss.spot_directions`): `robot_side` from +x, `far_side` from
  −y.
- **Refusing is not the same as missing.** `refused=True` means **nothing moved**, and
  `reason` says why. `held=False, refused=False` means the robot really moved and
  missed. After a miss, `pick()` retracts, drives home so the ceiling cameras can see
  the cube, looks again and retries, up to `pick.max_attempts` (2) in all. It ends at
  home, not over the cube.
- **`holding` is inferred.** It means the gripper is commanded closed, its reading is
  in the held band **and the cube is not visible**. If the cameras can still see the
  object in the hand (a bottle, say), set `skill_server.held_object_visible: true`.
- **"In bin" has two flags.** `cube_in_bin` is the scored one: the centre is inside the
  walls with a margin of 0 here, whereas the Tossing3D sim scores 5 cm inside.
  `cube_inside_bin` means inside the walls at all.
- **`pick()` may reuse the last look.** If no motion skill has run since the last
  `observe()` or `can_pick()`, it plans from that look instead of taking a new camera
  round. It re-localizes the cube at the standoff either way.
- **Busy and stop errors are plain `RuntimeError`s.** A call made while another skill
  is moving raises `RuntimeError("SkillBusy: ...")`, and a call ended by `stop()`
  raises `RuntimeError("SkillStopped: ...")`. They are builtins so that a client
  without `prpl_tidybot` can unpickle them, so match on the message prefix. Ctrl-C in
  the client sends `stop()` on a fresh connection.
- **Some methods are not served over RPC.** `place(x, y)`, `toss_at(pose, ...)` and
  `close()` exist in-process only. The RPC `pick()` takes no `max_attempts`; it uses
  the configured value.
- **The skill server never asks for confirmation** (`interactive: false`), so whatever
  calls it has to be safe on its own. That is one more reason to have a human at the
  robot.
- **Install from the lock.** Use `uv.lock` / `requirements-frozen.txt`, which pin the
  robot servers' packages to the set that reproduces October's toss timing.
- **`go_home()` is not a reset.** It retracts and drives to the home pose. A human
  reset happens wherever the robot is.

## Pipeline shape

```
                  ┌────────────────────────────┐
                  │   real_env (gymnasium.Env) │
                  │ wrapping an Interface or   │
                  │ a kinder env directly      │
                  └────────────┬───────────────┘
                               │ obs
                               ▼
                  ┌────────────────────────────┐
                  │         Perceiver          │
                  └────────────┬───────────────┘
                               │ ObjectCentricState
                               ▼
                  ┌────────────────────────────┐
                  │       PlanningAgent        │
                  │ (e.g. BilevelPlanningAgent)│
                  └────────────┬───────────────┘
                               │ planned trajectory
                               │ [(state, action), …]
                               ▼
                  ┌────────────────────────────┐
                  │       PlanExecutor         │
                  │ (per-tick, closed loop)    │
                  └────────────┬───────────────┘
                               │ real_action
                               ▼
                       (back to real_env)
```

`prpl_utils.real_sim.Runner` glues these together: each outer `step()`
calls `agent.plan()` for a state-action trajectory, then ticks the
`PlanExecutor` against the real env until it reports done.
`FakeInterface` is the dev default; `RealInterface` is the real-robot
backend, with `arm_interface` / `camera_interface` overridable so a
base-only rollout can swap in fakes for the parts that aren't wired
up yet.

## Install

```bash
uv sync --all-extras --dev
```

## Try it

```bash
python scripts/run_planner.py env=base_motion3d mode=sim
python scripts/run_planner.py env=base_motion3d mode=fake max_eval_steps=200
python scripts/run_planner.py env=prpl3d-o1 mode=sim seed=42

# Drives the real base toward an ArUco target. Needs the tmuxinator stack
# running (see "Launching the servers" below); arm + cameras are faked for
# this env so only the base controller + marker detector are exercised.
python scripts/run_planner.py env=base_motion3d mode=real

# Uses the full RealInterface (real arm + cameras), which still raises
# NotImplementedError from RealArmInterface / RealCameraInterface — the
# arm wiring lands in #48.
python scripts/run_planner.py env=prpl3d-o1 mode=real
```

Each env yaml under `conf/env/` declares all three pipelines
(`fake` / `sim` / `real`); pick one with `mode=...`. **Adding a new env
is one new yaml file** — there is no env switch in code. Hydra composes
the perceiver, plan executor, and env wrapper from the yaml's
`_target_` references.

## Launching the servers

The real pipeline runs across three machines: a **robot NUC** (base RPC
server, port 50000), a **perception PC** (marker-detector server, port
6002), and an **orchestrator** (the box you sit at — could be a laptop or
the NUC itself). `.tmuxinator.yml` opens both backends in one tmux session
from the orchestrator.

### One-time setup on the orchestrator

```bash
gem install tmuxinator                          # tmux itself must already be installed

# Generate a key if you don't have one yet, then trust it on each remote.
ssh-keygen -t ed25519
ssh-copy-id tidybot@tidybot-nuc
ssh-copy-id yixuan@tidybot-laptop
```

The defaults assume `~/.ssh/config` aliases named `tidybot-nuc` and
`tidybot-laptop`. If yours are different, override the two env vars below.
Without passwordless SSH every tmuxinator pane prompts for a password and
the launcher is no faster than starting the servers by hand. Optionally
add `ControlMaster auto` / `ControlPath ~/.ssh/cm-%r@%h:%p` /
`ControlPersist 10m` to `~/.ssh/config` so the panes share one TCP
connection per remote.

### Configuration (env vars with defaults)

| Variable               | Default                  | What it points at                              |
| ---------------------- | ------------------------ | ---------------------------------------------- |
| `PRPL_NUC_HOST`        | `tidybot@tidybot-nuc-prpl`    | SSH target for the robot NUC.                  |
| `PRPL_PERCEPTION_HOST` | `yixuan@tidybot-laptop-prpl`  | SSH target for the perception PC.              |
| `PRPL_REPO_DIR`        | `~/prpl-tidybot`         | Repo checkout path on the *remote* machines.   |

### Launch

```bash
cd prpl-tidybot
./scripts/launch.sh                          # use whatever's already checked out remotely
./scripts/launch.sh my-feature-branch        # sync every remote pane to <branch> first
```

When a branch is given, each pane brings the remote checkout into exact
alignment with `origin/<branch>` before starting its server. The
**remote machines are not development boxes** — they're meant to be
ephemeral mirrors of whatever the laptop most recently pushed — so
`origin` is the source of truth. Concretely, each pane runs (roughly):

```bash
git fetch origin <branch>
# Refuse loudly if the remote checkout has been edited locally:
test -z "$(git status --porcelain)"                  # no uncommitted modifications, no untracked files
test -z "$(git rev-list HEAD --not origin/<branch>)" # no local commits ahead of origin
# If both pass: hard-reset onto the just-fetched tip.
git checkout <branch> && git reset --hard origin/<branch>
```

If either check fails, the pane prints what it found and aborts —
nothing on the remote gets overwritten silently. The fix is to SSH
in, deal with the work (`git stash`, push the commits somewhere,
whatever), and re-launch. If you find yourself doing this often, you
probably want to do that work on a real dev machine instead.

After the git sync, every pane also runs `uv sync` so that
`pyproject.toml` / `uv.lock` changes from the just-synced branch
land in the venv before any Python code starts.

The wrapper is a thin shim around `tmuxinator start ./.tmuxinator.yml`,
which (unlike `tmuxinator local`) forwards positional args to the
project ERB.

One window opens with three tiled panes:

```
┌──────────────┬──────────────┐
│ base_server  │ marker_      │
│  (NUC)       │  detector    │
│              │   (perception)│
├──────────────┴──────────────┤
│        planner shell        │
│  (NUC, .venv pre-activated) │
└─────────────────────────────┘
```

Move between panes with `Ctrl-b <arrow>` (or `Ctrl-b o` to cycle).
`Ctrl-b z` zooms the current pane to full-screen and back, handy when
you want a wider view of one log. Detach with `Ctrl-b d`.

To tear everything down — both remote server processes and the tmux
session — in one shot:

```bash
./scripts/stop_servers.sh
```

This is the recommended shutdown path: `tmux kill-session` alone relies
on SIGHUP-via-PTY propagation that occasionally leaves orphans (especially
multiprocessing children like the marker detector's `camera_server`
forks). The script explicitly `pkill`s each remote server first, then
closes the tmux session, and **verifies each step** — it exits non-zero
and prints which host/pattern/session survived if anything did, so you
can't accidentally leave the lab in a broken state.

In the `planner` window, run e.g.

```bash
python scripts/run_planner.py env=base_motion3d mode=real
```

## Develop

```bash
./run_ci_checks.sh                              # autoformat, mypy, pylint, pytest
pytest tests/test_pipeline.py                   # smoke-test the planner pipeline
```
