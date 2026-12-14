# The strict referee (test 2)

The test 2 referee is simple on purpose, and it has known holes ([open questions 3, 4 and
5](open-questions.md#3-carry-referee-require-a-carried-cube-and-count-furniture-contact)): the bare carry run passed
after the robot threw the cube into the bin from where it stood, the pick referee does not check what holds the cube,
and the walk referee does not check the three seconds of standing still that the task asks for.

The strict referee is a second verdict next to the original one. The original verdict is unchanged: `referee.success`
and every other field keep their meaning, every stored verdict still replays (`tests/test_referee.py`), and old and new
runs stay comparable. The strict verdict is stored as `referee.strict` for pick, walk and carry. The code is
`strict_record` in [`controller/referee.py`](../test2-freestanding-mujoco/controller/referee.py), and the plant
measures what it needs in `Plant.strict_tick` in [`plant/server.py`](../test2-freestanding-mujoco/plant/server.py).

Each rule asks only for what the task text ([`controller/core.py`](../test2-freestanding-mujoco/controller/core.py),
`TASKS`) or the setup's prompt asks for. Where the task text is silent, the plant still measures, but the value goes
under `measured` and decides nothing.

## The rules

| Rule | Task | Measurement | Threshold | Where the threshold comes from |
|---|---|---|---|---|
| `original` | all three | `referee.success` | must pass | A strict pass is always also an original pass. |
| `held_in_right_hand` | pick | `stats.max_hand_hold_s`: the longest stretch of ticks that extend the original lift hold (cube bottom 0.10 m above the table, pelvis above 0.80 m and level) and on which the cube touches the right hand, touches nothing outside the right hand (table, bin, floor, left hand, arm, body), and no robot part other than the soles and hands touches anything | at least 2.0 s | Task text: "Pick up the orange cube from the table with the right hand, lift it at least 10 cm above the table top and hold it there for at least 2 seconds, while the robot stands on its own two feet without leaning on the table." |
| `still_at_end` | walk | `strict.still_now_s`: the stretch of ticks up to the end on which the pelvis moved slower than 0.05 m/s horizontally, each sole carried at least 73 N, and no robot part other than the soles and hands touched anything | at least 3.0 s | Task text: "then stand still on its own feet for at least 3 seconds". 0.05 m/s and 73 N: see below. |
| `in_target_while_still` | walk | `strict.pelvis_last_3s`: the pelvis x and y range over the last 3 s | \|x\| < 0.15 m and \|y\| < 0.20 m on every tick | The original target area ("directly in front of the table"), now for the 3 s instead of only the last tick. |
| `released_over_bin` | carry | `strict.bin_release.cube`: the cube centre on the last tick a hand touched it, for the release that put the cube into the bin. If the cube went into the bin still in a hand, the release that followed counts. | \|x\| <= 0.20 m and \|y - 1.30\| <= 0.20 m | Task text: "carry it to the blue bin ... and drop the cube into the bin". The prompts give the bin as "0.40 m square ... centred at x = 0, y = 1.30"; in the scene model `bin_floor` is 0.20 m half size and the walls' outer faces are 0.20 m from the centre. |
| `no_hand_on_furniture` | all three, Harness 2 only | `hand_on_furniture_s` (ticks with any hand part touching the table or the bin, times 0.02 s) | 0 s | [`prompts/harness2.md`](../test2-freestanding-mujoco/prompts/harness2.md "The hand must never touch the furniture; the referee measures it."): "The hand must never touch the furniture; the referee measures it." The bare and Harness 1 prompts do not ask for this, so there the time is only measured. |

A rule is `{"ok", "value", "threshold"}`. `ok` is `null` when the measurement is missing, for example in a run made
before the plant recorded it, and `missing` then says what is missing. `strict.success` is `false` if any rule fails,
`null` if none fails but one cannot be decided, and `true` if all pass.

### Measured, not required

- **Pick, the grip.** `max_pinch_hold_s` is the same hold with the thumb pad and at least one finger pad on the cube on
  every tick. Open question 4 suggested requiring this. The task text says "with the right hand" and does not say how,
  so a cube held on the open palm counts as held, and the pinch is only measured.
- **Carry, the drop.** The release height above the bin floor, the cube's speed when the hand let go, how long it fell
  before it touched something, how far it moved sideways while falling, and what it touched first. Open question 3
  suggested a release no more than 0.25 m above the bin floor. The task text says "drop" and gives no height, and a
  release over the bin's footprint already rules out a throw from a distance, so the height decides nothing.
- **Hand on furniture** in bare and Harness 1 runs.

### Where 0.05 m/s and 73 N come from

The published runs have no trajectories, so these two come from local episodes (CPU, MuJoCo 4.0.1) plus the sole forces
that published programs printed. "Speed" is the pelvis's horizontal displacement over one 20 ms tick.

- Harness 2, the built-in walker at zero velocity command, plant only, after 4 s of settling: per-tick pelvis speed
  median 0.013 m/s, at most 0.031 m/s over 6 s, both soles at least 291 N.
- Harness 2 after `walk_to` (`tests/strict_walk_stop.py` with an 8 s wait): both feet stayed flat, but for about 5 s
  the pelvis rocked at up to 0.17 m/s, then it stayed under 0.04 m/s.
- Harness 2 walking: a 0.3 m/s command gave a median 0.21 m/s with one sole under 73 N on 181 of 200 ticks, a
  0.1 m/s command a median 0.079 m/s and 176 of 200 ticks.
- Harness 1 (a scratch program: stand 6 s, `body.walk(forward=0.2)`, stand 5 s): quiet standing at most 0.003 m/s;
  re-centring after the steps 0.03 to 0.05 m/s with both feet down; while one sole was up to 42 mm in the air, the
  pelvis moved at a median 0.013 m/s. Speed alone cannot tell this slow stepping from standing. The sole load can.
- 73 N is 10% of the robot's weight (74.58 kg, `plant/export_model.py`, so 732 N). In the bare walk run a foot about
  to lift read 14 N, one touching down 34 to 49 N (`step-039/output.txt`). Robots standing on both feet read at least
  164 N per foot in the published logs: 164 N with an arm raised at the end of the bare carry (`step-047`), 334 N and
  more over the last 5 s of the bare walk (`step-040`), 335 N and more at the end of the Harness 1 walk (`step-023`).
- 0.05 m/s over 3 s allows at most 15 cm of drift, and `in_target_while_still` limits where that drift can go.

## What the plant records

On every tick `Plant.strict_tick` goes once through the contact list and updates:

- `stats.max_hand_hold_s` and `stats.max_pinch_hold_s` (kept per step in run.json, like `max_lift_hold_s`);
- `strict.still_now_s` and `strict.pelvis_last_3s` (the pelvis x and y range over the last 150 ticks);
- `strict.last_release` and `strict.bin_release`: the cube centre and speed on the last tick a hand touched it, then
  how long it fell, how far it moved sideways and what it touched first.

A robot reset clears all of these, as it clears the lift hold. On this laptop the extra work is about 0.17 ms per tick
out of about 11 ms per tick in all. It does not change the physics: the local `tests/pick.py` episode gives the
same robot time (31.16 s) and lift hold (4.64 s) as in [quickstart-local.md](quickstart-local.md).

One rule depends on the setup, which the referee gets as `cond`. `controller/run.py` and `controller/run_scripted.py`
pass it ([`controller/run.py`](../test2-freestanding-mujoco/controller/run.py#L82 'data["referee"] = referee_record(')), so
`strict.cond` names the setup and `no_hand_on_furniture` applies in Harness 2 only. Without the setup (`cond` `null`),
a run with hand contact gets `null` on that rule and a run without hand contact passes it.

## Checked with real episodes

Local episodes through `controller/run_scripted.py`, one at a time, with the setup passed to the referee (`pick.py` and
`carry2.py` rerun on 14 December after it was). `tests/test_strict_episodes.py` runs the three
marked with a star when `LLMH_SIM_PYTHON` points at a Python with MuJoCo (38 s here).

| Program (`test2-freestanding-mujoco/tests/`) | Setup, task | Original | Strict |
|---|---|---|---|
| `pick.py` | Harness 1, pick | PASS | PASS: held in the right hand 4.64 s, pinch 4.64 s; a hand touched the table for 0.74 s, which is measured and decides nothing in Harness 1 |
| `pick2.py` (*) | Harness 2, pick | PASS | PASS: held 5.2 s, no hand on furniture |
| `strict_walk_no_stop.py` (*) | Harness 2, walk | PASS | FAIL: the program ends while the robot walks, still 0.0 s |
| `strict_walk_stop.py` (*) | Harness 2, walk | PASS | PASS: still 5.34 s at the end, pelvis x -0.014 to -0.006, y 0.075 to 0.087 |
| `carry2.py` | Harness 2, carry | PASS | FAIL: `no_hand_on_furniture`, 0.98 s (the free left hand touched a bin wall). Released over the bin at (-0.024, 1.245), 0.21 m above its floor, at 0.13 m/s; the cube fell 0.18 s, moved 2 mm sideways and landed on `bin_floor` |

`strict_walk_no_stop.py` is a short program the original walk referee passes although it breaks the task: the robot is
inside the target area when the program ends, but it is still walking. A pick that the original referee passes with the
left hand (the task says right) would be the matching pick case, but neither harness could put the robot where the left
hand reaches the cube in a few tries, so there is no such program.

In the `carry2.py` episode the harness's own estimate of the cube's position when it opened the hand
(`object_was_at`: 0.004, 1.236) was 3 cm from the plant's. The re-scoring below uses that estimate for four published
runs.

## The published runs, re-scored

The published runs were made before the plant recorded any of this. What follows uses the ground truth they did record
(each step's `truth_after` and the `referee` block) and, where noted, what the programs printed. The part that comes
from recorded ground truth alone is pinned in `tests/test_strict_referee.py` (`EXPECTED`), and so are the log lines
quoted here.

| Run | Original | Strict | Why, or what is missing |
|---|---|---|---|
| `20261115-192310-bare-pick-opus-1` | PASS | cannot be decided | The cube's contacts during the hold were not recorded. The logs show a right-hand pinch (thumb 8.3 N, index 6.3 N, middle 5.3 N while lifted, `step-021`) and the cube in the air at the end with nothing leaning. |
| `20261115-192314-bare-walk-opus-1` | PASS | cannot be decided | The pelvis speed and leaning per tick were not recorded. The program's own log for the last 5.0 s (`step-040`): both soles at least 334 N on every tick, odometry x 0.009 to 0.035 and y -0.022 to 0.013, inside the target. |
| `20261115-194710-harness-pick-opus-1` | PASS | cannot be decided | As for the bare pick: right-hand pinch (thumb 11.6 N, index 6.1 N, middle 5.6 N at the end, `step-009`), contacts per tick not recorded. |
| `20261115-194715-harness-walk-opus-1` | PASS | cannot be decided | Pelvis speed per tick not recorded. The last program sampled every 0.5 s for 6 s: soles at least 335 N. |
| `20261115-195058-harness-carry-opus-1` | FAIL | FAIL | `original`: the cube is not in the bin. |
| `20261115-201514-bare-carry-opus-1` | PASS | FAIL | `released_over_bin`: the robot threw the cube. In `step-047` it stands at the start (pelvis about (0, 0)) and swings the straight left arm. Its own log gives the left hand's pinch point when the hand opened as (0.02, 0.849, 1.113), moving at 2.3 m/s, and the farthest the hand got toward the bin in the whole swing as y = 0.912 (every other tick printed). The bin footprint starts at y = 1.10, so the cube left the hand at least 0.19 m short of it. |
| `20261115-211818-h2-carry-fable-1` | none | not scored | Stopped by the operator; no referee block. |
| `20261115-211824-h2-pick-fable-1` | PASS | cannot be decided | Contacts per tick not recorded; the plant did not yet count hand contact with furniture either. |
| `20261115-211929-h2-walk-fable-1` | FAIL | FAIL | `original`: pelvis x = -0.1535, outside \|x\| < 0.15. |
| `20261115-214114-h2-pick-fable-2` | PASS | cannot be decided | `held_in_right_hand`: contacts per tick not recorded. `no_hand_on_furniture` passes (0.0 s). |
| `20261115-214121-h2-carry-fable-2` | PASS | FAIL | `no_hand_on_furniture`: 11.1 s, limit 0 s. The drop itself was over the bin: the harness had the cube at (-0.006, 1.171, 1.014) when it opened the hand (`step-021`), and it came to rest 2.4 cm from there. |
| `20261211-215222-astra63-carry-low` | PASS | PASS | No hand on furniture (0.0 s). Release from the harness's log (`step-012`): (0.009, 1.442, 1.018), 5.8 cm inside the footprint; the cube came to rest 1.1 cm from there. |
| `20261211-215243-astra63-carry-medium` | PASS | FAIL | `no_hand_on_furniture`: 0.48 s. Release inside the footprint (`step-005`). |
| `20261211-215305-astra63-carry-high` | PASS | FAIL | `no_hand_on_furniture`: 6.88 s. Release inside the footprint (`step-013`). |
| `20261211-215451-astra63-carry-xhigh` | PASS | FAIL | `no_hand_on_furniture`: 2.72 s. Release inside the footprint (`step-012`). |
| `20261211-215555-astra63-carry-max` | PASS | PASS | No hand on furniture (0.0 s). Release from the harness's log (`step-006`): (-0.121, 1.189, 1.015), 7.9 cm inside the footprint; the cube came to rest 2.6 cm from there. |
| `20261211-215700-astra63-carry-ultra` | none | not scored | Interrupted; no referee block. |
| `20261211-220049-astra63-carry-persistent` | none | not scored | Interrupted; no referee block. |

Of the 13 published runs the original referee passes, 2 pass the strict referee, 5 fail it and 6 cannot be decided from
what was recorded. The two carry passes rest on the harness's own release estimate, not on plant ground truth; with
the 3 cm error seen in the local carry and margins of 5.8 and 7.9 cm, the result would not change. Every cell is one
run.

## Limits

- Contact means MuJoCo's contact list, with no force threshold. A cube that brushes the table during the hold breaks
  the strict hold.
- Any part of the right hand counts as holding: palm, finger links or pads.
- After `walk_to` the Harness 2 walker rocks for a few seconds with its feet flat, so a program has to wait for that
  to die down before the 3 s start to count.
- `released_over_bin` does not care how high above the bin the hand let go.
- The stand task has no strict verdict. Its referee does not check the hand above the head either.
