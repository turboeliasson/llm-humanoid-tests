from robot_sdk import robot, kin, jev, hand_point, ARM_JOINTS, WAIST_JOINTS, HAND_JOINTS, PALM_POINT, log
from robot_sdk import finger_pads, pad_normal, palm_frame, PAD_POINT, PALM_CENTER, FINGERS
import numpy as np

obs = robot.observe()
jp = obs["joint_pos"]
for s in ["left","right"]:
    for lk in ["wrist_yaw_link","hand_C_MC","thumb_DP","index_DP","middle_DP","ring_DP","pinky_DP"]:
        print(s, lk, np.round(kin.position(jp, f"{s}_{lk}"),3))
    T = kin.fk(jp, f"{s}_hand_C_MC"); print(s, "palm normal", np.round(T[:3,0],2), "fingers", np.round(T[:3,2],2))
lm = obs["perceived_objects"]["bedding_landmarks"]
for k in ["cover_opening_top_0","cover_opening_top_1","cover_opening_top_2","cover_opening_top_3","cover_opening_top_4","cover_opening_bottom_0","cover_opening_bottom_1","cover_opening_bottom_2","cover_opening_bottom_3","cover_opening_bottom_4"]:
    print(k, np.round(lm[k],3))
q = jev.ask(obs, {
  "duvet_on_hands": ("noul", "Is the duvet's foot end resting on top of the robot's hands (draped over them)?"),
  "top_on_hands": ("noul", "Is the cover's top layer resting on top of the robot's hands?"),
  "hands_inside": ("noul", "Are the robot's hands inside the duvet cover's opening (between the cover's top and bottom layers)?"),
  "hands_under_duvet": ("noul", "Are the robot's hands underneath the duvet (between the duvet and the cover's bottom layer)?"),
  "duvet_edge_visible": ("noul", "Can the duvet's foot edge be seen hanging free between the robot's hands and the cover's bottom layer?"),
})
print(q)

