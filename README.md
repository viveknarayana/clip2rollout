# Human video to robot episodes

An independent tabletop prototype inspired by [Ego2Robot](https://github.com/spencerjlsun/ego2robot-sim) and [SAKI](https://arxiv.org/abs/2609.36031). The planner binds reusable skill records to a fixed Panda workcell, generates robot controls, and runs the complete sequence in MuJoCo.

## Setup

From the repository root, with Python 3.15:

```sh
python3.15 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/fetch_panda.py
```

The setup script fetches the pinned [Panda model from MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda) and its Apache 2.0 license.

## Generate and replay an episode

```sh
.venv/bin/python compose.py --goal drawer
.venv/bin/python compose.py --replay outputs/composed_drawer.npz
.venv/bin/python compose.py --goal tray
```

The drawer goal means the block ends inside a closed drawer. The planner finds `open_drawer → pick_and_place → close_drawer`. The same placement record produces a direct placement for the tray goal. The individual tray controller also runs through `rollout.py`.

The Panda pulls and pushes on a spring-mounted handle in simulation. The placement controller plans against the measured open drawer position and rim geometry. Each skill starts from the simulator state left by the preceding skill. Insertion requires at least 165 mm of measured drawer travel. Drawer targets have a 7 mm tolerance. The export verifies bilateral grasps, block containment and support, settled final state, and forbidden contacts.

```sh
.venv/bin/python compose.py --goal drawer --obstructed --output outputs/obstructed.npz
```

The obstructed case fails at the opening handoff and writes no episode. A successful export contains per-step controls, positions, velocities, finger contact flags, and skill phases. The metadata records role bindings, skill boundaries, observed handoff states, source records, and verification results. Replay compares the stored and reproduced states and contact flags.

## Import skills from Astra in Codex

The bundled skill records are hand-authored. Film three separate clips showing an empty drawer opening, a block placed in a tray, and an empty drawer closing. Use the example JSON files under [examples](examples) as the response format for Astra. For a video-derived record, use this provenance structure, with all times in seconds from the start of the source clip:

```json
{
  "kind": "video",
  "clip_id": "place-on-tray.mp4",
  "start_s": 0.2,
  "end_s": 4.7,
  "events_s": {"grasp": 1.1, "release": 3.8}
}
```

For `open_drawer`, `parameters.opening_fraction` is the observed end position as a fraction of full travel. The `open` goal can test a partial opening by itself. For `pick_and_place`, `roles.destination` names the observed destination. The composer binds the role to the destination in the requested goal.

Save Astra's three records locally and pass each with `--skill`:

```sh
.venv/bin/python compose.py --goal drawer \
  --skill open.json --skill place.json --skill close.json
```

The three Astra records used in the verified demo are in [examples/video_skills](examples/video_skills). Run the composed episode and replay it with:

```sh
.venv/bin/python compose.py --goal drawer \
  --skill examples/video_skills/open.json \
  --skill examples/video_skills/place.json \
  --skill examples/video_skills/close.json \
  --output outputs/video_drawer.npz
.venv/bin/python compose.py --replay outputs/video_drawer.npz
```

## Verification tests

```sh
.venv/bin/python -m unittest discover -s tests -v
```
