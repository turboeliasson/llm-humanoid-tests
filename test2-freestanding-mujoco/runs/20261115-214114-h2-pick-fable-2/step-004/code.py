from h2 import body, hand, eyes, kin, robot, jev
body.start()
h = hand["right"]
t0 = body.obs["time"]
c0 = eyes.find_cube()
body.wait(2.5)
s = eyes.snap()
c1 = eyes.find_cube(s)
robot.show(s["rgb"], "final")
st = body.status()
facts = {
 "table_top_z_m": 1.00,
 "cube_bottom_z_m_at_start_of_hold": float(c0["top_z"]-0.05) if c0 else None,
 "cube_bottom_z_m_after_hold": float(c1["top_z"]-0.05) if c1 else None,
 "hold_duration_s": float(body.obs["time"]-t0),
 "right_fingertip_force_N": h.touch(),
 "left_fingertip_force_N": st["touch"]["left"],
 "holding": st["holding"], "upright": st["upright"], "tilt_deg": st["tilt_deg"],
 "pelvis_x_m": st["odometry"]["x"], "table_near_edge_x_m": 0.30,
 "foot": str(body.obs.get("foot")),
}
print(facts)
p = jev.yes(facts, "Is the orange cube held in the right hand at least 10 cm above the table top, held there for at least 2 seconds, with the robot standing upright on its own feet and not leaning on the table?")
print("jev", p)
ok = (c0 and c1 and c0["top_z"]-0.05 >= 1.10 and c1["top_z"]-0.05 >= 1.10 and st["upright"] and st["holding"].get("right") and p > 0.6)
print("TASK_COMPLETE" if ok else "NOT_CONFIRMED")

