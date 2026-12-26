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


def block_digit(digit):
    # 用矩形笔画合成窄体字，不依赖识别器里的模板。
    mask = np.zeros((18, 9), np.uint8)
    if digit == '1':
        mask[:, 3:6] = 1
        mask[:3, 1:4] = 1
    elif digit == '3':
        mask[:, :] = 1
        mask[2:16, 3:6] = 0
        mask[5:12, :3] = 0
        mask[6:11, 5:7] = 1
        mask[7:10, 3:5] = 1
        mask[7:10, 8] = 0
    elif digit == '?':
        cv2.putText(mask, '?', (0, 14), cv2.FONT_HERSHEY_SIMPLEX, .5, 1, 1)
    else:
        mask[:2] = digit in '0256789'
        mask[8:10] = digit in '245689'
        mask[-2:] = digit in '025689'
        mask[:9, :3] |= digit in '045689'
        mask[:9, -3:] |= digit in '024789'
        mask[9:, :3] |= digit in '0268'
        mask[9:, -3:] |= digit in '0456789'
    return mask


def ump_hud(reserve='30', loaded='0'):
    frame = hud()
    frame[984:1051, 753:1167] = 72
    frame[1027:1047, 754:1166] = WHITE
    frame[993:1013, 1105:1109] = 110
    frame[1001:1005, 1099:1116] = 110
    for y in range(998, 1016, 4):
        frame[y:y+2, 910:925] = WHITE
        frame[y:y+2, 915:917] = 125
    if loaded == '0':
        frame[990:1018, 953:966] = RED
        frame[994:1014, 956:962] = 72
    else:
        for i, digit in enumerate(loaded):
            x = 953 - 8*(len(loaded)-1) + 16*i
            mask = cv2.resize(block_digit(digit), (14, 28), interpolation=cv2.INTER_NEAREST)
            frame[990:1018, x:x+14][mask > 0] = WHITE
    for i, digit in enumerate(reserve):
        x = 991 + 11*i
        frame[999:1017, x:x+9][block_digit(digit) > 0] = 145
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

    def test_ump_red_zero_with_gray_reserve(self):
        for line in (None, 'horizontal', 'vertical'):
            with self.subTest(line=line):
                frame = ump_hud()
                if line == 'horizontal':
                    frame[1004:1007, 980:1120] = (235, 200, 90)
                elif line == 'vertical':
                    frame[990:1020, 995:998] = (235, 200, 90)
                frame.flags.writeable = False
                self.assertEqual(combat_state(frame), 'reload')
        self.assertEqual(combat_state(ump_hud('0')), 'empty')

    def test_ump_gray_positive_reserves(self):
        for reserve in ('1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '15', '20',
                        '60', '80', '90', '120', '300'):
            with self.subTest(reserve=reserve):
                self.assertEqual(combat_state(ump_hud(reserve)), 'reload')

    def test_ump_loaded_magazine_after_reload(self):
        for loaded, reserve in (('30', '0'), ('1', '10'), ('15', '60'), ('20', '1'),
                                ('25', '90'), ('40', '120'), ('8', '0')):
            with self.subTest(loaded=loaded, reserve=reserve):
                self.assertEqual(combat_state(ump_hud(reserve, loaded)), 'gun')
        for loaded, reserve in (('', '30'), ('?', '30'), ('00', '30'), ('01', '30'),
                                ('30', ''), ('30', '?'), ('30', '00')):
            with self.subTest(loaded=loaded, reserve=reserve):
                self.assertIsNone(combat_state(ump_hud(reserve, loaded)))

    def test_ump_loaded_narrow_one_and_wide_zero(self):
        frame = ump_hud('0', '')
        frame[990:1018, 958:962] = WHITE
        self.assertIsNone(combat_state(frame))
        frame[990:994, 955:958] = WHITE
        self.assertEqual(combat_state(frame), 'gun')
        frame = ump_hud('0', '30')
        frame[990:1018, 961:975] = WHITE
        frame[994:1014, 964:970] = 72
        self.assertEqual(combat_state(frame), 'gun')
        frame[990:1018, 945:959] = 72
        self.assertIsNone(combat_state(frame))

    def test_ump_zero_with_unreadable_suffix_is_unknown(self):
        for color in (104, (235, 200, 90)):
            with self.subTest(color=color):
                frame = ump_hud('0')
                frame[999:1017, 1005:1008] = color
                self.assertIsNone(combat_state(frame))

    def test_ump_incomplete_zero_is_not_empty(self):
        for color in (72, (235, 200, 90)):
            with self.subTest(color=color):
                frame = ump_hud('0')
                frame[1006:1009, 991:1000] = color
                self.assertIsNone(combat_state(frame))

    def test_ump_requires_complete_unambiguous_digits(self):
        for reserve in ('', '?', '0?', '00', '01', '3?', '1?0', '1000'):
            with self.subTest(reserve=reserve):
                self.assertIsNone(combat_state(ump_hud(reserve)))
        for top, bottom, left, right, color in (
                (990, 1018, 953, 966, WHITE), (1002, 1005, 953, 966, RED),
                (990, 994, 953, 966, 72), (999, 1017, 991, 1000, 145),
                (999, 1017, 1000, 1002, 145), (999, 1017, 1002, 1011, (235, 200, 90))):
            with self.subTest(top=top, left=left):
                frame = ump_hud()
                frame[top:bottom, left:right] = color
                self.assertIsNone(combat_state(frame))

    def test_ump_colored_or_faint_marks_are_not_gray_digits(self):
        for color in ((60, 140, 230), 96):
            with self.subTest(color=color):
                frame = ump_hud()
                digits = frame[999:1017, 991:1011]
                digits[digits[:, :, 0] == 145] = color
                self.assertIsNone(combat_state(frame))

    def test_ump_digits_alone_do_not_identify_ground_hud(self):
        # 地图、背包或切换中即使残留弹药字样，也不能缺少任一 HUD 锚点。
        for top, bottom, left, right in ((975, 1026, 707, 750), (993, 1013, 1096, 1118),
                                         (1027, 1047, 753, 1167), (998, 1016, 910, 925)):
            with self.subTest(top=top):
                frame = ump_hud()
                frame[top:bottom, left:right] = 72
                self.assertIsNone(combat_state(frame))

    def test_ump_hidden_cross_is_not_a_ground_anchor(self):
        frame = ump_hud()
        frame[993:1013, 1096:1100] = 40
        frame[993:1013, 1105:1109] = (235, 200, 90)
        frame[1001:1005, 1099:1116] = (235, 200, 90)
        self.assertIsNone(combat_state(frame))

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
