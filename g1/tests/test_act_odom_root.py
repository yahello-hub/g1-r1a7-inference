import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eval_act_g1_48s_94a_smpl_odom as odom


class RelativeRootTests(unittest.TestCase):
    def test_initial_translation_is_zero_and_height_is_absolute(self):
        tracker = odom.RelativeRootTracker()
        np.testing.assert_allclose(
            tracker.transform([12.0, -3.0, 0.78], 0.4),
            [0.0, 0.0, 0.78],
        )

    def test_translation_uses_initial_yaw(self):
        tracker = odom.RelativeRootTracker()
        tracker.reset([10.0, 20.0, 0.78], np.pi / 2)
        np.testing.assert_allclose(
            tracker.transform([10.0, 21.0, 0.79], -1.0),
            [1.0, 0.0, 0.79],
            atol=1e-10,
        )
        np.testing.assert_allclose(
            tracker.transform([11.0, 20.0, 0.77], 2.0),
            [0.0, -1.0, 0.77],
            atol=1e-10,
        )

    def test_reset_starts_a_new_episode(self):
        tracker = odom.RelativeRootTracker()
        tracker.reset([1.0, 2.0, 0.78], 0.0)
        tracker.transform([2.0, 3.0, 0.79], 0.0)
        tracker.reset([2.0, 3.0, 0.79], np.pi)
        np.testing.assert_allclose(
            tracker.transform([2.0, 3.0, 0.79], np.pi),
            [0.0, 0.0, 0.79],
        )
        np.testing.assert_allclose(
            tracker.transform([1.0, 3.0, 0.80], 0.0),
            [1.0, 0.0, 0.80],
            atol=1e-10,
        )

    def test_nonfinite_reference_is_rejected(self):
        tracker = odom.RelativeRootTracker()
        with self.assertRaises(ValueError):
            tracker.reset([float("nan"), 0.0, 0.78], 0.0)


class StateReaderTests(unittest.TestCase):
    def setUp(self):
        subscriber_patch = patch("unitree_sdk2py.core.channel.ChannelSubscriber")
        self.mock_subscriber = subscriber_patch.start()
        self.addCleanup(subscriber_patch.stop)
        self.reader = odom.OdomStateReader48()
        self.addCleanup(self.reader.close)

    def update_lowstate(self, yaw=0.0):
        message = SimpleNamespace(
            motor_state=[SimpleNamespace(q=index / 100.0) for index in range(29)],
            imu_state=SimpleNamespace(
                quaternion=[np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
            ),
        )
        self.reader._callback(message)

    def update_odom(self, position, height):
        self.reader._odom_callback(
            SimpleNamespace(position=position, body_height=height)
        )

    def test_both_streams_are_required(self):
        self.update_lowstate()
        self.assertFalse(self.reader.wait_for_data(0.0))
        self.assertEqual(self.reader.age_s, float("inf"))
        with self.assertRaises(RuntimeError):
            self.reader.joint_pos
        self.update_odom([10.0, 20.0, 0.2], 0.79)
        self.assertTrue(self.reader.wait_for_data(0.0))

    def test_body_height_and_actual_joints_are_preserved(self):
        self.update_lowstate(np.pi / 2)
        self.update_odom([10.0, 20.0, 0.2], 0.78)
        self.reader.reset_reference()
        self.update_odom([10.0, 21.0, 99.0], 0.80)
        state = self.reader.joint_pos
        self.assertEqual(state.shape, (36,))
        self.assertEqual(state.dtype, np.float32)
        np.testing.assert_allclose(state[:3], [1.0, 0.0, 0.80], atol=1e-6)
        np.testing.assert_allclose(state[3:7], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(state[7:], np.arange(29) / 100.0)
        self.update_lowstate(np.pi)
        np.testing.assert_allclose(self.reader.joint_pos[:3], [1.0, 0.0, 0.80], atol=1e-6)

    def test_age_includes_odometry_and_lowstate(self):
        self.update_lowstate()
        self.update_odom([0.0, 0.0, 0.2], 0.78)
        self.reader._odom_received_at = time.monotonic() - 1.0
        self.assertGreaterEqual(self.reader.age_s, 1.0)
        self.update_odom([0.0, 0.0, 0.2], 0.78)
        self.reader._last_update = time.monotonic() - 2.0
        self.assertGreaterEqual(self.reader.age_s, 2.0)

    def test_invalid_odom_does_not_refresh_sample(self):
        self.update_odom([0.0, 0.0, 0.2], 0.78)
        received_at = self.reader._odom_received_at
        self.update_odom([float("nan"), 0.0, 0.2], 0.78)
        self.update_odom([0.0, 0.0, 0.2], float("nan"))
        self.update_odom([0.0, 0.0, 0.2], 0.0)
        self.assertEqual(self.reader._odom_received_at, received_at)

    def test_root_and_quaternion_reset_together(self):
        self.update_lowstate(0.4)
        self.update_odom([10.0, 20.0, 0.2], 0.78)
        self.reader.reset_reference()
        self.update_lowstate(0.8)
        self.update_odom([10.5, 20.2, 0.2], 0.79)
        self.reader.reset_reference()
        state = self.reader.joint_pos
        np.testing.assert_allclose(state[:3], [0.0, 0.0, 0.79], atol=1e-6)
        np.testing.assert_allclose(state[3:7], [1.0, 0.0, 0.0, 0.0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
