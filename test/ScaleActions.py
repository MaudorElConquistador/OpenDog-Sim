import numpy as np

class ScaleActions:

    def __init__(self, real_robot_action_range_deg=30.0):
        self.joint_order = [
            'FR_tigh', 'FR_knee',
            'FL_tigh', 'FL_knee',
            'BR_tigh', 'BR_knee',
            'BL_tigh', 'BL_knee'
        ]

        self.real_robot_stand_pose_deg = {
            'FR_tigh': -45.0, 'FR_knee':  45.0,
            'FL_tigh':  45.0, 'FL_knee':  45.0,
            'BR_tigh':  45.0, 'BR_knee': -45.0,
            'BL_tigh':  45.0, 'BL_knee': -45.0,
        }

        self.real_robot_action_range_deg = real_robot_action_range_deg


        self.mujoco_limits_rad = {
            'FR_tigh': (2.36, 2.8), 'FR_knee': (-1.8, -1.20),
            'FL_tigh': (2.36, 2.8), 'FL_knee': (-1.8, -1.20),
            'BR_tigh': (2.36, 2.8), 'BR_knee': (-1.8, -1.20),
            'BL_tigh': (2.36, 2.8), 'BL_knee': (-1.8, -1.20),
        }

        self.mujoco_stand_pose_rad = {
            'FR_tigh': 2.35619, 'FR_knee': -1.5708,
            'FL_tigh': 2.35619, 'FL_knee': -1.5708,
            'BR_tigh': 2.35619, 'BR_knee': -1.5708,
            'BL_tigh': 2.35619, 'BL_knee': -1.5708,
        }

    @staticmethod
    def _scale_value(value, in_min=-1.0, in_max=1.0, out_min=0.0, out_max=0.0):
        value = np.clip(value, in_min, in_max)
        scaled_value = (value - in_min) * (out_max - out_min) / (in_max - in_min) + out_min
        return scaled_value

    def to_mujoco_radians(self, nn_action_vector):
        mujoco_angles = []
        for i, joint_name in enumerate(self.joint_order):
            nn_value = nn_action_vector[i]
            min_rad, max_rad = self.mujoco_limits_rad[joint_name]

            scaled_angle = self._scale_value(nn_value, out_min=min_rad, out_max=max_rad)
            mujoco_angles.append(scaled_angle)

        return mujoco_angles

    def to_real_robot_degrees(self, nn_action_vector):
        real_robot_angles = []
        for i, joint_name in enumerate(self.joint_order):
            nn_value = nn_action_vector[i]
            offset_deg = nn_value * self.real_robot_action_range_deg
            stand_angle_deg = self.real_robot_stand_pose_deg[joint_name]
            final_angle_deg = stand_angle_deg + offset_deg

            real_robot_angles.append(final_angle_deg)

        return real_robot_angles
