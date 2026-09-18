"""Camera lifecycle tests without camera hardware."""

import unittest
from unittest.mock import Mock, patch

import cv2

from eyeconnect.gaze.capture import Camera


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.cap = self.capture()
        self.video = patch(
            "eyeconnect.gaze.capture.cv2.VideoCapture", return_value=self.cap
        ).start()
        self.clock = patch(
            "eyeconnect.gaze.capture.time.monotonic", return_value=100.0
        ).start()
        self.flip = patch(
            "eyeconnect.gaze.capture.cv2.flip", side_effect=lambda frame, _: frame
        ).start()
        self.addCleanup(patch.stopall)

    def capture(self, opened=True):
        cap = Mock()
        cap.isOpened.return_value = opened
        cap.read.return_value = (False, None)
        return cap

    def disconnect(self, cam):
        for _ in range(30):
            self.assertIsNone(cam.read())
        self.assertIsNone(cam.cap)

    def test_read_errors_trigger_delayed_reconnect(self):
        cam = Camera(2, 320, 240)
        self.cap.read.side_effect = cv2.error("disconnected")
        self.disconnect(cam)
        replacement = self.capture()
        frame = object()
        replacement.read.return_value = (True, frame)
        self.video.return_value = replacement
        self.assertIsNone(cam.read())
        self.assertEqual(self.video.call_count, 1)
        self.clock.return_value = 100.1
        self.assertIs(cam.read(), frame)
        self.assertEqual(replacement.set.call_count, 3)
        replacement.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 320)
        replacement.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 240)
        self.assertEqual(cam._backoff, 0.1)
        self.cap.release.assert_called_once()

    def test_failed_reconnects_validate_cleanup_and_cap_backoff(self):
        cam = Camera()
        self.disconnect(cam)
        delays = []
        for _ in range(10):
            failed = self.capture(False)
            fallback = self.capture(False)
            self.video.side_effect = [failed, fallback]
            self.clock.return_value = cam._next_retry
            self.assertIsNone(cam.read())
            self.assertFalse(cam.is_opened())
            failed.release.assert_called_once()
            fallback.release.assert_called_once()
            delays.append(round(cam._next_retry - self.clock.return_value, 2))
            count = self.video.call_count
            self.assertIsNone(cam.read())
            self.assertEqual(self.video.call_count, count)
        self.assertEqual(delays, [0.2, 0.4, 0.8, 1.6, 3.2, 5.0, 5.0, 5.0, 5.0, 5.0])

    def test_release_is_terminal_even_when_driver_release_raises(self):
        cam = Camera()
        self.cap.release.side_effect = cv2.error("release failed")
        cam.release()
        cam.release()
        self.assertFalse(cam.is_opened())
        for _ in range(60):
            self.assertIsNone(cam.read())
        self.cap.release.assert_called_once()
        self.cap.read.assert_not_called()
        self.assertEqual(self.video.call_count, 1)

    def test_release_during_backoff_prevents_reopen(self):
        cam = Camera()
        self.disconnect(cam)
        cam.release()
        self.clock.return_value = 1000.0
        self.assertIsNone(cam.read())
        self.assertEqual(self.video.call_count, 1)
        self.cap.release.assert_called_once()

    def test_constructor_cleans_up_failed_validation_and_configuration(self):
        for operation in ("isOpened", "set"):
            with self.subTest(operation=operation):
                cap = self.capture()
                getattr(cap, operation).side_effect = cv2.error("driver error")
                self.video.return_value = cap
                with self.assertRaises(cv2.error):
                    Camera()
                cap.release.assert_called_once()

    def test_constructor_cleans_up_unopened_fallback(self):
        first, fallback = self.capture(False), self.capture(False)
        self.video.side_effect = [first, fallback]
        with self.assertRaises(RuntimeError):
            Camera()
        first.release.assert_called_once()
        fallback.release.assert_called_once()

    def test_success_resets_failure_count_and_uses_monotonic_fps(self):
        cam = Camera()
        self.cap.read.return_value = (True, None)
        self.assertIsNone(cam.read())
        frame = object()
        self.cap.read.return_value = (True, frame)
        self.clock.return_value = 102.0
        with patch("eyeconnect.gaze.capture.time.time", side_effect=AssertionError):
            self.assertIs(cam.read(), frame)
        self.assertEqual(cam._fails, 0)
        self.assertEqual(cam.fps, 0.5)


if __name__ == "__main__":
    unittest.main()
