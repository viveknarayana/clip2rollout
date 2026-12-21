# Clip2Rollout

Clip2Rollout turns separate human manipulation clips into new, physics-verified robot demonstrations. The demo combines opening an empty drawer, placing a box on a countertop, and closing an empty drawer. Given the goal **put the box inside the closed drawer**, the Panda opens the drawer, places the box inside, and closes it in one continuous MuJoCo rollout.

![Clip2Rollout demo showing three human videos, a composed Panda task, nine obstacle layouts, and the verified data export](docs/clip2rollout-demo.gif)

On the same 30 sampled layouts, refining the grasp and approach paths improved the clean-scene pass rate from **16/30 to 26/30**. With physical obstacles added, **21/30** passed across low walls, round drums, and pairs of pillars. Only passing runs were exported, and all 21 obstacle episodes replayed successfully.

## How it works

1. **Interpret the videos.** Astra extracts a skill type, the objects it involves, and visible event timestamps from each clip. The opening clip also supplies an estimated opening fraction. For this demo, the Astra outputs were saved as JSON from a Codex chat and imported locally.
2. **Build a scene.** The scene builder maps the observed drawer, handle, box, and work surface onto reusable MuJoCo templates. The demo uses template dimensions. A separate calibrated input path can use image landmarks to set the drawer pose, slide direction, and travel.
3. **Compose for the goal.** A search over skill preconditions and effects finds an order that reaches the goal. The same placement record describes a countertop in the source clip and binds to the drawer interior in the composed task. Reusable Panda controllers generate fresh motion from the current simulated state.
4. **Verify and export.** The batch generator varies drawer position, drawer yaw, box position, and obstacles. MuJoCo checks contacts, drawer travel, and block containment. Each accepted episode includes robot and object states, actuator commands, skill boundaries, source timestamps, and the scene needed for replay. These exports support state-based imitation learning.

The video-to-simulation workflow is inspired by [Ego2Robot](https://arxiv.org/html/2612.28251v1). The cross-video skill composition is inspired by [SAKI](https://arxiv.org/abs/2609.36031). The implementation is independent.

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

The [examples](examples) folder contains hand-authored fixtures and the Astra records used in the demo. To use your own footage, film three separate clips showing an empty drawer opening, a box placed on a work surface, and an empty drawer closing. Give Astra the example record format. Record event times in seconds from the start of each clip, using this provenance structure.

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

## Generate the simulator scene from the video records

The scene builder uses the observed roles to assemble a Panda workcell. The drawer clips select a sliding-drawer template with an articulated joint and a graspable handle. The placement clip supplies the box and its support surface. A countertop maps to a tabletop and a tray description adds a tray. The source clip IDs, observed descriptions, template choices, and estimated or default values are recorded in the generated MuJoCo XML.

```sh
.venv/bin/python scene_builder.py \
  --skill examples/video_skills/open.json \
  --skill examples/video_skills/place.json \
  --skill examples/video_skills/close.json \
  --output outputs/video_scene.xml

.venv/bin/python compose.py --scene outputs/video_scene.xml --goal drawer \
  --skill examples/video_skills/open.json \
  --skill examples/video_skills/place.json \
  --skill examples/video_skills/close.json \
  --output outputs/generated_scene_drawer.npz

.venv/bin/python compose.py --replay outputs/generated_scene_drawer.npz
```

The current records don't include dimensions or metric positions, so this run uses template dimensions and a default box position. To try a different box or starting location, pass `--estimate` to the builder with a JSON file containing `block_size_m` as `[x, y, z]` full lengths and/or `block_start_xy_m` as `[x, y]` in workcell coordinates. Generated episodes embed their scene XML so replay uses the same layout.

## Generate a batch of verified layouts

```sh
.venv/bin/python generate_batch.py --seed 42 --attempts 30 --output outputs/drawer_batch_demo
```

The sampler spreads each layout parameter over its configured range and randomly pairs the values with a fixed seed. It varies the closed handle's XY position, drawer yaw, and the box's initial XY position. Every layout uses the same three Astra records and the same drawer goal. The output path must be new so each batch has its own verification report.

`manifest.json` records the seed, parameter ranges, source clips, every attempted layout, and the pass rate. Passing layouts get replayable `episode_*.npz` files. Failed layouts appear in the manifest with their failed skill or planning error. The reported denominator includes all attempts.

The archive pairs each control with a physics step. For state-based imitation learning, form the input sequence by prepending `initial_qpos` and `initial_qvel` to the recorded position and velocity arrays and dropping the last row. This aligns each pre-action state with the corresponding row of `controls`. Use the layout record for the stationary drawer pose and split by layout when testing generalization.

Use `--clutter` to cycle through three physical layouts with a low wall, a cylindrical drum, or two offset pillars:

```sh
.venv/bin/python generate_batch.py --seed 42 --attempts 30 --output outputs/drawer_batch_refined
.venv/bin/python generate_batch.py --seed 42 --attempts 30 --clutter --output outputs/drawer_batch_obstacle_shapes
```

The two commands sample matching drawer and box poses. The placement controller raises the transfer path over any obstacle it crosses. MuJoCo still rejects robot, payload, and drawer collisions with the props. Use `compose.py --obstructed` for a separate test with a physical stop blocking the drawer rail.

## Ground a drawer in calibrated video

The geometry path uses a sliding-drawer template for the cabinet, drawer walls, and handle. It recovers the closed handle's XY position, opening direction, and travel from image landmarks. It places and rotates the fixture before MuJoCo compiles it, then uses the measured travel as the opening target for the matching clip. The episode stores the original landmarks and the fitted geometry for replay.

Film with a fixed camera. Put a measured rectangular reference next to the drawer on a horizontal plane at the height of the handle point being tracked. Keep all four corners and the handle visible. Record the coordinates of the reference corners in the target workcell's XY frame in meters, with the same ordering as the image points. Ask Astra for the source-pixel coordinates of the same handle point when closed, during the slide, and at the stopping point. Inspect ambiguous landmarks before importing them.

Save these observations as JSON with this structure. The numbers below are illustrative.

```json
{
  "clip_id": "opening-calibrated.MOV",
  "calibration": {
    "image_xy_px": [[120, 180], [560, 205], [520, 480], [160, 460]],
    "workcell_xy_m": [[0.34, 0.21], [0.66, 0.21], [0.66, 0.41], [0.34, 0.41]]
  },
  "handle_track": [
    {"time_s": 0.5, "xy_px": [460, 330]},
    {"time_s": 1.5, "xy_px": [370, 325]},
    {"time_s": 2.5, "xy_px": [280, 320]}
  ]
}
```

Pass the observations along with the opening skill record for the same clip. When the records match, the opening skill can leave `parameters.opening_fraction` set to `null`.

```sh
.venv/bin/python compose.py --goal drawer \
  --skill open.json --skill examples/video_skills/place.json \
  --skill examples/video_skills/close.json --drawer-observations geometry.json \
  --output outputs/calibrated_drawer.npz
```

The existing demo clips use the original fraction-based path. The calibrated path has a synthetic perspective test and is ready for a clip with a measured reference. The current template supplies shape, height, and rail limits. MuJoCo still checks reachability, clearance, contacts, and every skill handoff.

## Verification tests

```sh
.venv/bin/python -m unittest discover -s tests -v
```
