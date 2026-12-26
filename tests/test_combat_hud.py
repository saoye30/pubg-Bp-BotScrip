"""合成 HUD；不使用用户录像或本地配置。"""
import unittest

import cv2
import numpy as np

from core.combat_hud import combat_state


WHITE = (240, 240, 240)
RED = (30, 50, 230)


def hud():
    frame = np.full((1080, 1920, 3), 145, np.uint8)
    frame[984:1051, 753:1167] = 90
    frame[1030:1050, 754:1166] = WHITE
    frame[996:1016, 1105:1109] = 125
    frame[1004:1008, 1099:1116] = 125
    frame[979:1021, 720:726] = WHITE
    frame[987:991, 714:740] = WHITE
    frame[536:544, 956:964] = 15
    frame[539:541, 959:961] = (130, 245, 225)
    return frame


def ammo(loaded, reserve):
    frame = hud()
    cv2.putText(frame, loaded, (957-21*len(loaded), 1019), cv2.FONT_HERSHEY_SIMPLEX,
                1.05, RED if loaded == '0' else WHITE, 3)
    cv2.putText(frame, reserve, (967, 1019), cv2.FONT_HERSHEY_SIMPLEX, .70, WHITE, 2)
    return frame


def grenade(frame, x=931, y=992):
    cv2.circle(frame, (x+7, y+16), 7, WHITE, -1)
    frame[y:y+12, x+4:x+10] = WHITE
    frame[y:y+3, x+5:x+16] = WHITE
    frame[y:y+10, x+13:x+16] = WHITE
    cv2.putText(frame, '2', (x+24, y+23), cv2.FONT_HERSHEY_SIMPLEX, .70, WHITE, 2)


class CombatHudTests(unittest.TestCase):
    def test_hands_requires_ground_hud_and_clear_panel(self):
        frame = hud()
        frame.flags.writeable = False
        self.assertEqual(combat_state(frame), 'hands')
        for top, bottom, left, right in ((975, 1026, 707, 750), (996, 1016, 1096, 1118),
                                         (1029, 1051, 753, 1167), (536, 544, 956, 964),
                                         (985, 1028, 875, 1045), (980, 984, 875, 1045)):
            with self.subTest(top=top):
                partial = frame.copy()
                partial[top:bottom, left:right] = 0
                self.assertIsNone(combat_state(partial))

    def test_dark_foreground_behind_translucent_empty_panel(self):
        frame = hud()
        frame[980:1028, 875:967] = 3
        self.assertEqual(combat_state(frame), 'hands')
        frame[539:541, 959:961] = 20
        self.assertIsNone(combat_state(frame))

    def test_missing_and_invalid_frames(self):
        for frame in (None, object(), np.zeros((1080, 1920, 3), np.uint8),
                      np.full((1080, 1920, 3), 255, np.uint8), hud()[::2], hud()[:, :, 0]):
            self.assertIsNone(combat_state(frame))

    def test_magazine_and_reserve(self):
        for mag, spare, expected in [('0', '0', 'empty'), ('0', '30', 'reload'),
                                     ('0', '8', 'reload'), ('30', '0', 'gun'), ('1', '60', 'gun')]:
            with self.subTest(mag=mag, spare=spare):
                self.assertEqual(combat_state(ammo(mag, spare)), expected)

    def test_ambiguous_digits_do_not_fall_back_to_empty_or_hands(self):
        for frame in (ammo('0', ''), ammo('', '30'), ammo('0', '?'), ammo('0', '00')):
            self.assertIsNone(combat_state(frame))
        frame = ammo('0', '0')
        frame[985:1028, 967:990] = 150
        self.assertIsNone(combat_state(frame))
        frame = ammo('0', '0')
        frame[985:1028, 935:960, :] = WHITE
        self.assertIsNone(combat_state(frame))

    def test_only_active_grenade_with_count(self):
        frame = hud()
        grenade(frame, 1700, 950)
        self.assertEqual(combat_state(frame), 'hands')
        grenade(frame)
        self.assertEqual(combat_state(frame), 'throwable')
        frame[985:1028, 955:990] = 90
        self.assertIsNone(combat_state(frame))

    def test_bottle_and_canister_require_silhouette_and_count(self):
        for kind in ('bottle', 'canister'):
            with self.subTest(kind=kind):
                frame = hud()
                icon = frame[990:1020, 936:952]
                icon[11:, 1:15] = WHITE
                if kind == 'bottle':
                    icon[2:12, 6:10] = WHITE
                    icon[2:5, 5:11] = WHITE
                    icon[9:12, 3:13] = WHITE
                else:
                    icon[2:12, 4:10] = WHITE
                    icon[2:5, 5:16] = WHITE
                    icon[2:10, 13:16] = WHITE
                self.assertIsNone(combat_state(frame))
                cv2.putText(frame, '2', (959, 1018), cv2.FONT_HERSHEY_SIMPLEX, .70, WHITE, 2)
                self.assertEqual(combat_state(frame), 'throwable')
                icon[:] = WHITE
                self.assertIsNone(combat_state(frame))
