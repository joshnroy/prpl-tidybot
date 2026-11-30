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

The pick-and-toss skills are a library to build on: call them one at a time from your
own code. You do not need hitl-pmp or any practice/learning framework.

**Where to look**

- [`src/prpl_tidybot/skill_server.py`](src/prpl_tidybot/skill_server.py) is the only
  implementation of the skills, and its module docstring is the API contract.
  [`TossingSkills`](src/prpl_tidybot/skill_server.py) runs them in-process;
  [`TossingRobotClient`](src/prpl_tidybot/skill_server.py) calls the same skills over
  RPC from another machine.
- [`scripts/skill_server.py`](scripts/skill_server.py) and
  [`conf/skill_server.yaml`](conf/skill_server.yaml): the server.
- [`scripts/toss_cycles.py`](scripts/toss_cycles.py) and
  [`conf/toss_cycles.yaml`](conf/toss_cycles.yaml): pick → drive → toss in a fixed
  loop. It is the simplest end-to-end example.
- The building blocks are [`robot_skills.py`](src/prpl_tidybot/robot_skills.py),
  [`top_down_pick.py`](src/prpl_tidybot/top_down_pick.py),
  [`toss.py`](src/prpl_tidybot/toss.py),
  [`aimed_toss.py`](src/prpl_tidybot/aimed_toss.py) and
  [`bin_pour.py`](src/prpl_tidybot/bin_pour.py).
- Robot bring-up (power, networking, the arm and base servers) is in
  [`docs/onboarding/onboarding.md`](docs/onboarding/onboarding.md).

**How it works**

The skill server runs **on the NUC**, next to the base server (port 50000) and the arm
server (port 50001). That keeps every time-critical loop local: the 10 Hz drive, the
streamed arm moves and the 1 kHz toss swing. It serves one RPC call per skill on port
50002 through `multiprocessing.managers.BaseManager`, the same mechanism as the arm
server, authenticated with `third_party.constants.RPC_AUTHKEY`.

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
- `observe()` reports the robot pose, the cube pose, the bin (pose and size),
  `holding`, the gripper state, `cube_upright`, `cube_in_bin`, the barrier and a
  precomputed `can_pick`. It takes one round from the ceiling cameras.
- `pick()` is a top-down pick of the cube, off the floor or out of the bin. It aligns
  with the wrist camera before descending.
- `toss(standoff, speed, release_ms, direction)` drives to a pose `standoff` m from the
  localized bin, facing it. It then swings at `speed` deg/s, opens the gripper
  `release_ms` into the swing, retracts, waits for the cube to settle and reports
  where it landed.
- `dump_bin()` grasps the bin's near rim, lifts it, tips it out, puts it back and lets
  go.
- `can_pick()`, `can_dump_bin()` and `observe()["can_pick"]` are dry runs that move
  nothing.
- Every call is logged to `<log dir>/skill_calls.jsonl`. The ceiling cameras film
  `ceiling.mp4`, labelled with the call in progress, and each pick films a wrist video.

**Which arm controller each skill uses**

The arm has two controllers:

- **angular** is Kortex's onboard position controller (`move_angular`). It is stiff,
  lands within about 0.1°, and runs with the torque loop *released*.
- **compliant** is our 1 kHz torque loop (`JointCompliantController`), fed by streamed
  joint targets (`execute_action`). It is soft and less precise.

`pick.top_down.arm_controller` chooses between them for the precise skills, and each
entry point sets it differently.

| Skill | Arm motion | Controller |
| --- | --- | --- |
| `pick()` | open, above the rim, hover, wrist-camera alignment, descend, close, lift, carry | `arm_controller`: **angular** under `skill_server.yaml`; **compliant** under `toss_cycles.yaml` (and the code's default) |
| `dump_bin()` | rim grasp, lift, roll, tip, put back, release | `arm_controller`, as for `pick()` |
| `place(x, y)` (in-process only) | hover, set down, open, lift | `arm_controller`, as for `pick()` |
| `toss()` / `toss_at()` | move to the wind-up pose | **angular**, always |
| `toss()` / `toss_at()` | the throw | 1 kHz position-trajectory swing with the torque loop stopped (`run_position_trajectory`). This is neither of the two controllers above, and it is not configurable |
| `toss()`, `retract()`, `go_home()` | retract after the throw, or on request | **compliant**, always |
| `open_gripper()` | gripper only, arm held in place | **compliant** (streamed `execute_action`) |
| `stop()` | halt | the onboard controller's Stop, and the base's target set to where it is |

Driving the base is separate: the base server's own 10 Hz loop, with no arm involved.

**Oddities: read before you build on these**

- **Calibrated to one room.** The configs hardcode what we measured on 2026-10-20: the
  barrier tape, the bin's two spots, the home/toss pose, the camera extrinsics and the
  bin's colour mask. Re-measure `conf/` (`same_side_practice.yaml`,
  `toss_cycles.yaml`, `skill_server.yaml`, `conf/lab`, the calibration files) before
  trusting the localizer or any toss pose anywhere else.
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
- **Joint readings freeze under the angular controller.** While the torque loop is
  released, the arm server's joint reading is frozen at the moment of release. Seed IK
  from the mover's own record, not from `get_arm_state()`. In run 10, an IK seeded
  from the frozen reading flipped branch.
- **Some methods are not served over RPC.** `place(x, y)`, `toss_at(pose, ...)` and
  `close()` exist in-process only. The RPC `pick()` takes no `max_attempts`; it uses
  the configured value.
- **Only one entry point asks for confirmation.** `toss_cycles.py mode=real` asks on
  stdin before **every** action. The skill server never prompts
  (`interactive: false`), so whatever calls it has to be safe on its own. That is one
  more reason to have a human at the robot.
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
