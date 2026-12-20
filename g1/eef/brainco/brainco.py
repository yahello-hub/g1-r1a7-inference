from eef.brainco.brainco_controller import Brainco_Controller
# from brainco_controller import Brainco_Controller
from multiprocessing import Array, Lock
import numpy as np
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize # dds
import time
class Brainco:
    def __init__(self):
        self.left_hand_pos_array = Array('d', 6, lock=True)
        self.right_hand_pos_array = Array('d', 6, lock=True)
        self.dual_hand_data_lock = Lock()
        self.dual_hand_state_array_out = Array('d', 6*2, lock=False)   # 左右手状态
        self.dual_hand_action_array_out = Array('d', 6*2, lock=False)  # 左右手动作

        self.hand_ctrl = Brainco_Controller(
            self.left_hand_pos_array,
            self.right_hand_pos_array,
            self.dual_hand_data_lock,
            self.dual_hand_state_array_out,
            self.dual_hand_action_array_out,
            simulation_mode=False,
        )
        self.l_cmd=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.r_cmd=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)


        self.open_pose_801 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) #走跑
        self.open_pose_504 = np.array([0.0, 0.8, 0.0, 0.0, 0.0, 0.0])
        self.open_pose = self.open_pose_801.copy()
        self.close_pose = np.array([0.8, 0.8, 0.8, 0.8, 0.8, 0.8])


    def set_gripper_ratios(self, left_ratio, right_ratio):

        open_p = self.open_pose.copy()
        l_cmd = open_p + (self.close_pose - open_p) * left_ratio
        r_cmd = open_p + (self.close_pose - open_p) * right_ratio

        with self.left_hand_pos_array.get_lock():
            self.left_hand_pos_array[:] = l_cmd
        with self.right_hand_pos_array.get_lock():
            self.right_hand_pos_array[:] = r_cmd

        self.l_cmd=l_cmd
        self.r_cmd=r_cmd

    def set_hand_targets(self, targets):
        with self.left_hand_pos_array.get_lock():
            self.left_hand_pos_array[:] = targets[:6]
        with self.right_hand_pos_array.get_lock():
            self.right_hand_pos_array[:] = targets[6:]

        self.l_cmd=targets[:6]
        self.r_cmd=targets[6:]

    def get_hand_states(self):
        with self.dual_hand_data_lock:
            left_ee_state = self.dual_hand_state_array_out[:6]
            right_ee_state = self.dual_hand_state_array_out[6:]

        return left_ee_state,right_ee_state

    def change_open_pose(self, fsm_mode):
        if fsm_mode == 801:
            self.open_pose[:] = self.open_pose_801
        elif fsm_mode == 504:
            self.open_pose[:] = self.open_pose_504
