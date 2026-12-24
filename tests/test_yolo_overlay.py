import unittest

from core.yolo_overlay import box_to_viewport


class YoloOverlayGeometryTests(unittest.TestCase):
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
