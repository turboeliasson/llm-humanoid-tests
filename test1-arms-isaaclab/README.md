# H2 Plus + SHARPA Wave, controlled only by code

The experiment: can an LLM, writing ordinary Python, plus Jev for fast typed judgments, control a humanoid with dexterous hands, with no trained policy, no simulation-based planning and no rollouts? The bet: it is slow today, but this level of reasoning will be about 36x faster within a year.

The simulator on RunPod only stands in for the real robot. Physics advances only when the AI's code moves the robot, and it stays paused while the AI thinks. The AI never sees or calls the simulator. It gets the robot's sensors, the manufacturer kinematic model and Jev.

## Pieces

| Where | File | What it does |
| --- | --- | --- |
| RunPod GPU pod | `sim/server.py` | The robot. The Unitree H2 Plus with SHARPA hands loads from the manufacturer USD (the one NVIDIA's Isaac Lab demo pins). The pelvis is fixed at a table with an orange 5 cm cube. Physics is Isaac Lab 3 on Newton MuJoCo Warp at 400 Hz. API: `GET /obs`, `GET /model`, `POST /act`, `POST /reset`. Live 3D view: viser on :8080. |
| Mac | `controller/robot_sdk.py` | The only robot interface the AI's code gets: `robot.observe()`, `robot.move_joints()`, `kin` (FK/IK from the kinematic model), `jev.ask()`. Every move and every Jev question is logged. |
| Mac | `controller/kin.py` | Numpy FK and IK from `model/h2plus_kinematics.json`, which was exported once from the asset. It is geometry only and matches the robot to within 0.1 mm. |
| Mac | `prompts/system.md` | The system prompt the AI gets, word for word. |
| Mac | `controller/run_episode.py` | The loop. It builds the prompt, asks Claude through `claude -p` on the subscription (no tools, no API key), takes the one python block, runs it, records the output and repeats. |
| Mac | `controller/dashboard.py` | http://127.0.0.1:8796. It shows the live robot next to each turn's prompt, code, output, Jev Q&A and timing. |

## Run it

```sh
# pod (kept, self-deletes at its deadline)
offload up --gpu "NVIDIA GeForce RTX 4090" --disk 50 --ttl 240 --label h2sim --profile bare
offload run --on <POD> -- bash pod/setup.sh          # once
offload run --on <POD> -- bash pod/run_server.sh     # start/restart the robot
# tunnel: viewer :8080, robot API on local :18765 (8765 is taken on this Mac)
ssh -f -N -o IPQoS=none -L 8080:localhost:8080 -L 18765:localhost:8765 -p <PORT> root@<HOST>
# Mac
.venv/bin/python controller/dashboard.py &
.venv/bin/python controller/run_episode.py --reset --model sonnet --task "..."
```

Runs are saved in `runs/<id>/`: `run.json`, then `step-NN/prompt.md`, `response.md`, `code.py`, `output.txt` and `events.jsonl`.

## Known limits

- The pelvis is fixed. Balance and walking are not part of this test. A real H2 would run Unitree's own balance controller underneath, and that controller is a trained policy.
- Object perception is a noisy position estimate (about 5 mm) standing in for a vision system. Camera images come later.
- Fingertip touch sensing is not exposed yet.

## Benchmark caveat (03.11.2026)

The robot SDK on the Mac was changed at about 13:10 (Jev watchdog added) while three version 1 runs were still in progress. Every code turn loads the SDK fresh, so those runs used the watchdog from the turn listed below. Their robots ran the old plant without segment support, so each watched move replayed its full duration per slice. Outcomes (lifted or not) are physical results; motion and timing numbers for these runs are inflated and not comparable.

- opus-5.5-xhigh-2: from turn 8 of 9
- astra-xhigh-2: from turn 13 of 20
- gemini-4-argon-high-1v: from turn 2 of 14

Clean runs: opus-5.5-xhigh-1, astra-xhigh-1 (version 1) and all `-h1` continuous-harness runs (version 2). Lesson: freeze the SDK per run (copy it into the run folder) before changing it.
