# Human video to robot episodes

An independent tabletop prototype inspired by [Ego2Robot](https://github.com/spencerjlsun/ego2robot-sim) and [SAKI](https://arxiv.org/abs/2609.36031).

The first milestone generates a Panda pick-and-place episode from a hand-authored skill record. MuJoCo simulates an actuator-driven grasp, lift, transfer, release, and retreat. The verifier requires lift clearance, bilateral finger contact during transfer, and a released, settled block supported inside the tray.

## Run locally

From the repository root, with Python 3.15:

```sh
python3.15 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/fetch_panda.py
.venv/bin/python rollout.py
.venv/bin/python rollout.py --replay outputs/place.npz
```

The default input is `examples/place.json`. A successful rollout writes `outputs/place.npz` with the initial simulation state, per-step actuator controls, joint and free-body state, finger contacts, skill phases, and verification results. Replay steps the recorded controls through the same workcell and compares the resulting states and contacts.

The model setup script fetches the pinned [Franka Panda from MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda) and its Apache 2.0 license. Project code is independently written.

## Next milestones

1. Add a physical sliding drawer, open and close controllers, and a drawer placement target.
2. Bind skills to targets from a goal and run the composed sequence continuously. Check drawer travel, block containment, and contacts at each handoff and after closing.
3. Record three separate human demonstrations. Use Astra in Codex to produce JSON skill records with source clip IDs and event timestamps. Import the saved JSON locally and verify the full composed rollout, including a rejection case.
