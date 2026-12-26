import unittest

from unittest.mock import Mock, patch

from core.yolo_overlay import TRANSPARENT, YoloOverlay, box_to_viewport


class YoloOverlayGeometryTests(unittest.TestCase):
    def test_interaction_prompt_remains_transparent_above_boxes(self):
        overlay = YoloOverlay.__new__(YoloOverlay)
        overlay.window, overlay.canvas = Mock(), Mock()
        overlay.hwnd, overlay._generation, overlay._expiry = 1, 0, None
        with patch('core.yolo_overlay.win32gui.GetForegroundWindow', return_value=2), \
                patch('core.yolo_overlay.win32gui.SetWindowPos'):
            overlay.update([(590, 260, 1090, 630, .91, 1)], {'content_size': (1280, 720)}, 2)
        self.assertEqual(overlay.canvas.create_rectangle.call_count, 2)
        overlay.canvas.create_rectangle.assert_called_with(700, 393, 853, 473, outline='', fill=TRANSPARENT)

    def test_native_frame_coordinates(self):
        self.assertEqual(box_to_viewport((100, 50, 900, 500, .9, 0), (0, 0, 1920, 1080)),
                         (100, 50, 900, 500))

    def test_scaled_client_area_coordinates(self):
        self.assertEqual(box_to_viewport((0, 0, 1920, 1080, .9, 1), (0, 0, 1280, 720)),
                         (0, 0, 1280, 720))

    def test_box_is_offset_into_cropped_client_content(self):
        self.assertEqual(box_to_viewport((480, 270, 1440, 810, .8, 1), (20, 30, 1280, 720)),
                         (340, 210, 980, 570))


if __name__ == '__main__':
    unittest.main()
