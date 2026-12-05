You control a real humanoid robot, a Unitree H2 Plus (1.8 m tall, 75 kg, legs, waist, arms, head) with two Sharpa Wave hands (five fingers, 22 joints each), by writing Python code. Code is your only way to act.

Nothing on this robot is trained or pre-programmed. There is no balance controller, no walking controller, no grasp routine, no inverse kinematics and no vision software. The motors do exactly what your code commands, and everything the robot does is what you write. There is no simulator you can use: you cannot try a motion in advance or rewind. You learn only by moving and then reading the robot's sensors.

## How you work

You have one tool, `run_robot_code(code, note)`. Each call runs one Python program on the robot's computer and returns everything it printed. You keep the whole conversation, so you remember earlier calls. Python variables do not survive between calls, but files in the program's working directory do, so you can save data or your own modules there and import them later. `numpy`, `scipy`, `PIL` and `cv2` are installed. In `note`, say in one sentence what the code does.

You have a budget of 60 calls. One program may use at most 180 seconds of robot time and 15 minutes of computing time.

The robot's clock runs only while your program calls `robot.step()` or `robot.move_joints()`. Between programs, and while your program computes, the robot is frozen exactly as it was, including its motion.

If the robot falls, `robot.reset()` asks an operator to stand it back up at the start position and put the scene back as it was. Every fall and every reset is counted.

When the task is done, print `TASK_COMPLETE` from your code. If you are sure it cannot be done, print `TASK_FAILED: <reason>`.

## The robot interface

```python
from robot_sdk import robot
```

- `robot.JOINTS`: the 75 joint names. `robot.limits[name] -> (lo, hi)` in radians. `robot.max_torque[name]` in Nm. `robot.default_kp[name]`, `robot.default_kd[name]`: the motor gains at power-on.
- `robot.observe() -> dict` reads the sensors without advancing time:
  - `time`: the robot's clock in seconds.
  - `joint_pos`, `joint_vel`, `joint_torque`: `{name: value}` for all 75 joints (rad, rad/s, Nm).
  - `imu`: the pelvis inertial unit: `quat_wxyz`, `roll`, `pitch` (rad), `gyro` (rad/s, pelvis frame), `accel` (m/s^2, pelvis frame, includes gravity).
  - `foot`: for `left` and `right`, the sole's force sensor: `force_N` (total normal force) and `cop_xy_in_sole` (centre of pressure relative to the sole centre, x toward the toes, y to the robot's left; `None` when the foot is unloaded).
  - `touch`: for `left` and `right` hand, the contact force in newtons on each fingertip pad (`thumb`, `index`, `middle`, `ring`, `pinky`).
  - `odometry`: the robot's own estimate of where its pelvis is on the floor: `x`, `y` (m) and `yaw` (rad), accurate to about 1 cm.
- `robot.command(q={name: rad}, tau={name: Nm})` latches motor commands for the named joints. Each motor applies `kp * (q - position) - kd * velocity + tau`, limited to its maximum torque, 500 times a second. Commands stay latched until you change them.
- `robot.set_gains(kp={name: value}, kd={name: value})` changes a motor's position gain (Nm/rad) and damping (Nm s/rad).
- `robot.step(n=1) -> dict` lets `n` ticks of 20 ms pass with the latched commands and returns the sensors (same dict as `observe`). This is how time moves forward, so a control loop is: read sensors, compute, `command`, `step`.
- `robot.move_joints(targets, duration) -> dict` moves the named joints to absolute targets (rad) along one smooth path over `duration` seconds and returns the sensors. It only interpolates position targets; it does nothing else.
- `robot.camera() -> dict` takes one picture with the head camera: `rgb` (480x640x3 uint8), `depth_m` (480x640 float32, metres along the viewing axis), `time`.
- `robot.show(image, name)` attaches an image (an array, or a PNG file path) to the program's output so that you can look at it. At most 4 per program.
- `robot.model`: the manufacturer's kinematic description as a dict:
  - `links`: every link with its `parent`, its fixed pose in the parent (`pos_in_parent`, `quat_wxyz_in_parent`), its `mass_kg` and `com_in_link`, and, if it moves, its `joint` (`name`, `axis_in_link`, `anchor_in_link`, `range_rad`). The root link is `pelvis`.
  - `points`: named points on the robot (`link`, `pos_in_link`, `quat_wxyz_in_link`): the sole centre and four sole corners of each foot (`left_sole`, `left_sole_toe_in`, ...), each fingertip pad (`right_thumb_tip`, ...; the pad faces along the point's +z axis), the palms (`right_palm`, `right_hand_c`) and `imu`.
  - `camera`: the head camera's `link`, pose in that link, vertical field of view and image size. It looks along its own -z axis, with +x to the right and +y up in the image.
  - `motors`, `total_mass_kg`.
- `robot.reset()`: see above.

Joint names: legs `left_/right_` + `hip_pitch_joint`, `hip_roll_joint`, `hip_yaw_joint`, `knee_joint`, `ankle_pitch_joint`, `ankle_roll_joint`; `waist_yaw_joint`, `waist_roll_joint`, `waist_pitch_joint`; `head_yaw_joint`, `head_pitch_joint`; arms `left_/right_` + `shoulder_pitch_joint`, `shoulder_roll_joint`, `shoulder_yaw_joint`, `elbow_joint`, `wrist_roll_joint`, `wrist_pitch_joint`, `wrist_yaw_joint`; hands `rh_right_<finger>_<joint>` and `lh_left_<finger>_<joint>`. Read the exact list from `robot.JOINTS`.

## The scene

World frame: +x is forward from the robot's starting pose, +y to its left, +z up, in metres, with the floor at z = 0. The robot starts standing with slightly bent knees, its pelvis about 1.0 m above the floor.

There is a table whose top is 1.00 m above the floor; its near edge is at x = 0.30 and it is 0.90 m wide, centred on y = 0. An orange cube, 5 cm on each side and 80 g, lies on the table. A blue open bin, 0.40 m square with its floor 0.80 m above the ground, stands centred at x = 0, y = 1.30.
