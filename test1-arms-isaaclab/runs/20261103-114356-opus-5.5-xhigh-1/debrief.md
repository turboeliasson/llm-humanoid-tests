# Debrief of 20261103-114356-opus-5.5-xhigh-1

## Question

The image shows six frames from the video of your run, in order (top row: about 1 s, 3 s and 10 s into the motion; bottom row: about 18 s, 23 s and 27 s). The person watching found the motion weird. Things they may be reacting to: early on the right elbow flares up and outward to near head height; the wrist is rolled so much that the hand approaches the cube thumb-sideways; the movement is stop-start; at the end the whole torso bends at the waist for the lift. Explain why the robot moved the way it did. For each odd-looking motion, say whether it was (a) a deliberate choice of yours and why, (b) a side effect of the tools you had (position-only IK, joint-space interpolation by move_joints, the posture pull, joint limits), or (c) a mistake. Cite turn numbers and joint values from your code and outputs. Then list concretely what you would change, still controlling the robot only through code, so the motion looks smooth and natural. Be specific and concise; no more than about 500 words.

## Answer (opus, xhigh)

Most of the oddness came from planning that was blind to posture and joint limits, plus rest-to-rest moves.

**1. Elbow flaring up near head height (frame 2, about 3 s): (b) and (c).**
In Turn 1 my first move lifted the pinch point 10 cm straight up using `kin.ik_position` over all 7 arm joints. That solver is position-only, and it started from wrist_roll 1.558 and wrist_yaw −0.861. It reached the point (error 1 mm) by whatever joint combination converged, and that included raising the elbow. This is a side effect of position-only IK. Moving it without checking or printing the elbow position or arm joints was my mistake.
In Turn 5 the direct path to hover failed my table check (minz 1.028). I routed through a waypoint 18 cm back and 18 cm up, which swung the arm up and back. The hover arm then sat at shoulder_pitch −1.76, shoulder_yaw −1.02 and elbow 1.63.

**2. Thumb-sideways approach with a heavily rolled wrist: (a), with a costly side effect.**
In Turn 2 I deliberately specified a side pinch. The thumb-index axis was set along world y so the pads would clamp the cube's ±y faces, with the fingers pointing forward and tilted down. In Turn 5 only s = −1 at tilt 0.8 passed my clearance checks. That configuration put wrist_roll at about 2.15–2.28 rad (it started at 1.56) and wrist_yaw at −1.19, against a limit of −1.22.
Choosing a grasp pinned at joint limits was a mistake. I scored candidates on orientation error and clearance only, not on limit margin or naturalness.

**3. Stop-start motion: (a) and (b).**
Each `move_joints` call is rest-to-rest. I deliberately split the motion into many short closed-loop steps so I could check after each one:
- Turn 5: 2 moves.
- Turn 6: 4 descent moves, including bias corrections.
- Turn 7: 2 finger moves.
- Turn 8: a squeeze.
- Turn 9: 8 lift moves of 1.2 s each, at dz 0.01, 0.02, 0.03, 0.05 and so on.

My Turn 7 lift was also rejected because the jump was exactly 0.300 against a threshold below 0.3. That strict rule added another pause.

**4. Torso moving at the waist during the lift: (a), forced by the mistake in 2.**
In Turn 8 an arm-only lift at fixed orientation stalled at 3 cm. The planned chain's position error grew to 9 cm, and wrist_yaw was at −1.12 near its limit. In Turn 9 I deliberately added waist_pitch to the IK, and it went from 0.371 to 0.284. That move worked, but it was compensating for the near-limit grasp pose.

**What I would change (code only):**
1. **Plan the whole trajectory before the first move.** Start, hover, grasp and the +13 cm lift should be solved as one feasibility problem. Reject any plan whose joints come within 0.15 rad of a limit at any stage.
2. **Score posture, not just pose.** Penalize change in wrist_roll from rest, elbow height above the wrist, and large |shoulder_roll| or |shoulder_yaw|. Add a null-space pull toward the starting arm posture.
3. **Prefer a top-down or lightly rolled pinch.** Accept a few millimetres less clearance rather than a 0.7 rad wrist roll.
4. **Drop the Turn 1 position-only lift.** Instead, follow a straight Cartesian line with orientation slerp from start to hover. Space the IK waypoints densely and verify each joint-space segment stays close to that line.
5. **Use fewer, longer moves:** one approach of about 3 s, one descent of 2 s, one finger close, and one lift of about 2.5 s. Apply the measured sag of about 6 mm as a feedforward bias, and correct only when error is above 5 mm.
6. **Keep the waist still unless it is planned for.** If waist pitch is needed, include it from the approach onward with a low weight, so it doesn't appear abruptly during the lift.
7. **Use tolerances with sensible margins** and no hard cutoffs that a value can sit exactly on, like the 0.300 rejection.
