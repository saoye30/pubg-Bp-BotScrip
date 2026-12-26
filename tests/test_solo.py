"""单排功能离线测试；不接触真实游戏窗口、键盘或鼠标。"""
import threading
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
import win32con

from core.inventory import Inventory, Item, parse_inventory, read_inventory
from core.screen_ocr import _restore_positions
from logic.bot import PUBGSmartMarkerV9
from logic.solo import SoloPlay


class InventoryTests(unittest.TestCase):
    def test_fading_nearby_typo_requires_matching_inventory_heading(self):
        left = [('咐', 107, 60, 24, 25), ('近', 134, 60, 25, 24)]
        right = [('库存', 376, 60, 54, 24)]
        self.assertEqual(parse_inventory(left + right, []), Inventory(None, ()))
        self.assertIsNone(parse_inventory(left, right))
        for headers in (left, left + [('库存', 376, 35, 54, 24)],
                        [('咐近', 250, 60, 52, 25)] + right, [('附近的', 107, 60, 75, 25)] + right):
            with self.subTest(headers=headers):
                self.assertIsNone(parse_inventory(headers + [('AKM', 169, 140, 32, 13)], []))

    def test_drink_icon_is_not_part_of_the_label_or_click_position(self):
        rows = [('附近', 106, 60, 56, 24), ('库存', 376, 60, 52, 24),
                ('1', 120, 124, 23, 40), ('能', 169, 140, 12, 12), ('量', 184, 140, 12, 12),
                ('饮', 198, 140, 12, 12), ('料', 214, 140, 12, 13), ('1', 315, 139, 4, 14),
                ('托腮板（精确射手步', 168, 191, 126, 12), ('Sl2K)', 168, 283, 36, 12),
                ('头盔（2级）', 168, 323, 64, 13)]
        inv = parse_inventory(rows, [])
        self.assertEqual(inv.nearby, (Item('能量饮料', 198, 146),))
        self.assertEqual(inv.next_item(), inv.nearby[0])

    def test_warehouse_ammo_typo_still_requires_full_caliber(self):
        rows = [('附近', 106, 60, 56, 24), ('9亳米子弹', 171, 139, 78, 14),
                ('亳米子弹', 171, 189, 68, 14), ('19亳米子弹', 171, 239, 88, 14)]
        self.assertEqual(parse_inventory(rows, []).nearby, (Item('9', 210, 146),))

    def test_ammo_ocr_typo_and_reflow_keep_exact_caliber_and_row(self):
        header = [('附近', 106, 60, 56, 24)]
        first = parse_inventory(header + [('45口径孑弹', 171, 139, 79, 14),
                                         ('沙漠之鹰', 169, 200, 57, 14)], [])
        self.assertEqual(first.nearby, (Item('.45', 210, 146),))
        self.assertIsNone(first.next_item())
        second = parse_inventory(header + [('背包（2级）', 169, 139, 64, 16),
                                          ('.45口径子弹', 168, 200, 82, 14),
                                          ('45口径孑弹盒', 168, 261, 92, 14),
                                          ('1能量饮料', 168, 322, 68, 14)], [('UMP45', 1320, 130, 64, 20)])
        self.assertEqual(second.nearby, (Item('.45', 209, 207),))
        self.assertEqual(second.next_item(), second.nearby[0])

    def test_generic_menu_words_or_misplaced_title_do_not_confirm_inventory(self):
        for text, x, y in [('库存', 375, 60), ('地面', 103, 98), ('INVENTORY', 380, 60),
                           ('附近', 420, 60), ('附近', 106, 130)]:
            with self.subTest(text=text, x=x, y=y):
                self.assertIsNone(parse_inventory([(text, x, y, 56, 20), ('能量饮料', 169, 200, 57, 14)], []))
        self.assertEqual(parse_inventory([('库存', 375, 60, 56, 20), ('地面', 103, 98, 28, 12)], []),
                         Inventory(None, ()))

    def test_require_title_and_exact_gun_name(self):
        rows = [('M416', 100, 145, 50, 20)]
        self.assertIsNone(parse_inventory([], rows))
        inv = parse_inventory([('附近', 80, 60, 48, 24)],
                              [('M416弹匣', 120, 194, 130, 20), ('AKM', 510, 270, 50, 20)])
        self.assertIsNone(inv.next_item())
        self.assertIsNone(inv.equipped)

    def test_gun_with_ammo_then_matching_ammo(self):
        rows = [('附', 90, 60, 19, 20), ('近', 111, 60, 19, 20),
                ('M416', 110, 150, 50, 20), ('AKM', 110, 210, 50, 20),
                ('7.62毫米', 110, 310, 87, 20), ('9mm', 110, 375, 60, 20)]
        self.assertEqual(parse_inventory(rows, []).next_item().name, 'AKM')
        inv = parse_inventory(rows, [('AKM', 1320, 320, 52, 20)])
        self.assertEqual(inv.equipped, ('2', 'AKM'))
        self.assertEqual(inv.next_item(), Item('7.62', 154, 320))

    def test_medical_supplies_only_from_nearby_and_after_weapon(self):
        rows = [('附近', 75, 55, 40, 20), ('绷带×5', 120, 150, 64, 20),
                ('能量饮料', 440, 180, 85, 20), ('医疗箱配件', 110, 210, 100, 20)]
        inv = parse_inventory(rows, [])
        self.assertEqual(inv.nearby, (Item('绷带', 152, 160),))
        self.assertEqual(inv.next_item(), inv.nearby[0])
        rows.append(('AKM', 110, 255, 50, 20))
        self.assertEqual(parse_inventory(rows, []).next_item().name, 'AKM')

    def test_conflicting_slot_or_wrong_ammo(self):
        rows = [('VICINITY', 50, 60, 120, 20), ('SCAR-L', 1320, 135, 80, 20),
                ('9mm', 100, 200, 64, 20)]
        self.assertIsNone(parse_inventory([], rows).next_item())
        self.assertIsNone(parse_inventory([('AKM', 1320, 135, 62, 20)], rows).equipped)

    def test_equipped_slot_with_joined_ammo_requires_exact_caliber(self):
        header = [('附近', 70, 60, 45, 20)]
        for text, expected in [('1M4165.56mm', ('1', 'M416')), ('M4167.62mm', None),
                               ('M416弹匣', None), ('M4165.56mm枪口', None)]:
            with self.subTest(text=text):
                inv = parse_inventory(header, [(text, 1360, 100, 160, 23)])
                self.assertEqual(inv.equipped, expected)

    def test_crop_and_rescale_to_game_coordinates(self):
        words = [('附近', 200, 100, 80, 40), ('5.56mm', 220, 310, 160, 40),
                 ('M416', 1640, 200, 100, 40)]
        with patch('core.inventory.read_words', return_value=(words, [])):
            inv = read_inventory(np.zeros((1080, 1920, 3), dtype=np.uint8))
        self.assertEqual(inv.equipped, ('1', 'M416'))
        self.assertEqual(inv.next_item(), Item('5.56', 150, 165))

    def test_deskew_position_recovery(self):
        frame = np.zeros((1080, 1920), dtype=np.uint8)
        _, x, y, w, h = _restore_positions([('M416', 137, 185, 60, 20)], 2, frame)[0]
        self.assertAlmostEqual(x+w/2, 179, delta=2)
        self.assertAlmostEqual(y+h/2, 167, delta=2)


class SoloTests(unittest.TestCase):
    def setUp(self):
        self.bot = PUBGSmartMarkerV9.__new__(PUBGSmartMarkerV9)
        self.bot._input_lock = threading.RLock()
        self.bot.running, self.bot.is_paused, self.bot.pubg_hwnd = True, False, 91
        self.bot._ground_keys = None
        self.bot.check_interrupt = Mock(return_value=False)
        self.bot.human_key_tap = Mock(return_value=(True, True))
        self.bot.human_move_cursor = Mock()
        self.position = (0, 0)
        self.snap = self.enterContext(patch('win32api.SetCursorPos', side_effect=lambda pt: setattr(self, 'position', pt)))
        self.enterContext(patch('win32gui.GetCursorPos', side_effect=lambda: self.position))
        self.bot.rotate_mouse_raw = Mock()
        self.bot.observer = Mock()
        self.bot.observer.stop = threading.Event()
        self.bot.observer.cancel.side_effect = self.bot.observer.stop.set
        self.bot.observer.stop.wait = Mock(return_value=False)
        self.play = SoloPlay(self.bot, self.bot.observer)
        self.play.weapon = ('1', 'M416')
        self.focus = self.enterContext(patch('win32gui.GetForegroundWindow', return_value=91))
        self.cursor = self.enterContext(patch('logic.solo.cursor_visible', return_value=False))
        self.mouse = self.enterContext(patch('win32api.mouse_event'))
        self.clock = self.enterContext(patch('logic.solo.time.monotonic', return_value=10.))
        self.sleep = self.enterContext(patch('time.sleep'))
        self.enterContext(patch('builtins.print'))
        self.center = (455, 315, 545, 515, .91)
        self.stop = Mock()

    def tick(self, at, box=None, age=.02):
        self.clock.return_value = at+age
        return self.play.engage([box] if box else [], (800, 1000, 3), at, self.stop)

    near = (395, 200, 605, 640, .91)

    def close_tick(self, at, state='hands', boxes=None, *, first_person=False, age=.02):
        self.clock.return_value = at + age
        return self.play.close_combat([self.near] if boxes is None else boxes, (800, 1000, 3),
                                      at, self.stop, state, first_person=first_person)

    def test_unarmed_counter_requires_near_pair_and_spaces_punches(self):
        self.play.weapon = None
        self.assertFalse(self.close_tick(10., boxes=[self.center]))
        self.assertFalse(self.close_tick(10.05, boxes=[(380, 286, 510, 588, .87)]))
        self.assertTrue(self.close_tick(10.1))
        self.mouse.assert_not_called()
        self.close_tick(10.2)
        self.close_tick(10.3)
        self.assertEqual(self.mouse.call_count, 2)
        self.close_tick(10.6)
        self.assertEqual(self.mouse.call_count, 4)
        self.bot.human_key_tap.assert_not_called()

    def test_empty_or_throwable_x_once_then_fresh_hands_pair(self):
        for state in ('empty', 'throwable'):
            with self.subTest(state=state):
                self.play = SoloPlay(self.bot, self.bot.observer)
                self.bot.human_key_tap.reset_mock()
                self.mouse.reset_mock()
                self.close_tick(10., state)
                self.bot.human_key_tap.assert_not_called()
                self.close_tick(10.1, state)
                self.close_tick(10.2, state)
                self.close_tick(10.3, state)
                self.close_tick(10.4, None)
                self.close_tick(10.7, state)
                self.close_tick(10.8, state)
                self.bot.human_key_tap.assert_called_once_with('x')
                self.close_tick(11.)
                self.mouse.assert_not_called()
                self.close_tick(11.1)
                self.assertEqual(self.mouse.call_count, 2)

    def test_hud_reload_requires_fresh_frames_same_generation_and_no_menu(self):
        self.play.weapon = None
        stop = Mock()
        def tick(at, state='reload', lag=0):
            self.clock.return_value = at + lag
            self.play.update_hand(state, at)
            self.play.reload_if_needed(at, stop)
        tick(10.)
        tick(10.)
        self.bot._pause_generation = 1
        tick(10.1)
        tick(10.2, lag=.4)
        tick(10.7, 'empty')
        tick(10.8)
        self.cursor.return_value = True
        tick(10.9)
        self.cursor.return_value = False
        tick(11.)
        self.bot.human_key_tap.assert_not_called()
        tick(11.1)
        tick(11.2)
        self.bot.human_key_tap.assert_called_once_with('r')
        self.assertFalse(self.play.can_shoot())
        self.mouse.assert_not_called()

    def test_reload_with_reserve_not_x(self):
        for at in (10., 10.1, 10.2, 10.3):
            self.close_tick(at, 'reload')
        self.bot.human_key_tap.assert_called_once_with('r')
        self.mouse.assert_not_called()

    def test_sound_only_ranks_visible_near_targets(self):
        from core.observer import Cue
        self.bot.observer.cue = Cue(10., '疑似脚步', '右')
        self.close_tick(10., 'throwable', [])
        self.close_tick(10.1, 'throwable', [])
        self.bot.human_key_tap.assert_not_called()
        self.bot.rotate_mouse_raw.assert_not_called()
        right = (690, 200, 890, 640, .89)
        self.close_tick(10.2, boxes=[self.near, right])
        self.close_tick(10.3, boxes=[self.near, right])
        self.assertGreater(self.bot.rotate_mouse_raw.call_args.args[0], 0)
        self.mouse.assert_not_called()
        self.close_tick(11.2, boxes=[self.near, right])
        self.close_tick(11.3, boxes=[self.near, right])
        self.assertEqual(self.mouse.call_count, 2)

    def test_contact_rejects_stale_cursor_and_pause_during_takeover(self):
        self.close_tick(10.)
        self.close_tick(10.1, age=.35)
        self.close_tick(10.2)
        self.cursor.return_value = True
        self.close_tick(10.3)
        self.cursor.return_value = False
        self.close_tick(10.4)
        self.stop.side_effect = self.bot.toggle_pause
        self.close_tick(10.5)
        self.mouse.assert_not_called()
        self.bot.human_key_tap.assert_not_called()

    def test_bottom_cropped_head_requires_first_person(self):
        head = [(360, 508, 580, 800, .87)]
        self.assertFalse(self.close_tick(10., boxes=head))
        self.close_tick(10.1, boxes=head, first_person=True)
        self.close_tick(10.2, boxes=head, first_person=True)
        self.assertEqual(self.mouse.call_count, 2)

    def test_training_near_left_wins_over_centered_person_then_reconfirms_after_loss(self):
        self.bot.observer.training = True
        near = (95, 610, 215, 910, .88)
        far = (925, 505, 995, 585, .96)
        def frame(at, *boxes):
            self.clock.return_value = at + .02
            self.assertTrue(self.play.engage(boxes, (1080, 1920, 3), at, self.stop))
        frame(10., far)
        frame(10.1, far, near)
        self.bot.rotate_mouse_raw.assert_called_once()
        self.assertLess(self.bot.rotate_mouse_raw.call_args.args[0], 0)
        frame(10.2, far)
        self.mouse.assert_not_called()
        frame(10.3, far)
        self.assertEqual(self.mouse.call_count, 2)

    def test_overlapping_nearer_person_needs_own_confirmation(self):
        far = (470, 348, 530, 468, .90)
        self.tick(10., far)
        self.clock.return_value = 10.12
        self.play.engage([far, self.center], (800, 1000, 3), 10.1, self.stop)
        self.mouse.assert_not_called()
        self.tick(10.2, self.center)
        self.assertEqual(self.mouse.call_count, 2)

    def test_solo_near_group_filters_invalid_boxes_before_ranking(self):
        from logic.solo import _target
        near = (70, 270, 190, 570, .75)
        weak = (650, 140, 850, 620, .60)
        own = (315, 270, 560, 790, .99)
        similar = (200, 292, 300, 502, .95)
        for training in (True, False):
            for boxes in ([weak, self.center, own, near], [near, own, self.center, weak]):
                self.assertEqual(_target(boxes, 1000, 800, training=training), near)
            self.assertEqual(_target([similar, self.center], 1000, 800, training=training), self.center)

    def test_training_small_target_turns_on_first_frame_but_requires_new_pair_to_fire(self):
        self.bot.observer.training = True
        left = (350, 365, 372, 397, .85)
        center = (489, 386, 511, 418, .85)
        self.assertTrue(self.tick(10., left))
        self.bot.rotate_mouse_raw.assert_called_once()
        self.assertLess(self.bot.rotate_mouse_raw.call_args.args[0], 0)
        self.assertTrue(self.tick(10.05, center))
        self.mouse.assert_not_called()
        self.assertTrue(self.tick(10.10, center))
        self.assertEqual(self.mouse.call_count, 2)
        self.assertFalse(self.tick(10.15))
        self.assertFalse(self.tick(10.20, (350, 365, 370, 385, .95)))
        self.assertFalse(self.tick(10.25, left, age=.4))
        self.bot.rotate_mouse_raw.assert_called_once()

    def test_training_weaker_target_still_waits_for_confirmation_before_turn(self):
        self.bot.observer.training = True
        left = (300, 325, 390, 525, .71)
        self.assertTrue(self.tick(10., left))
        self.bot.rotate_mouse_raw.assert_not_called()
        self.tick(10.1, left)
        self.bot.rotate_mouse_raw.assert_called_once()
        self.mouse.assert_not_called()

    def test_two_frames_fire_then_cooldown(self):
        self.assertTrue(self.tick(10, self.center))
        self.mouse.assert_not_called()
        self.tick(10.1, self.center)
        self.tick(10.16, self.center)
        self.assertEqual([a.args[0] for a in self.mouse.call_args_list],
                         [win32con.MOUSEEVENTF_LEFTDOWN, win32con.MOUSEEVENTF_LEFTUP])
        self.tick(10.35, self.center)
        self.assertEqual(self.mouse.call_count, 4)

    def test_lost_stale_weak_or_self_never_fire(self):
        for at, box in [(10, self.center), (10.1, None), (10.2, self.center),
                        (10.3, (*self.center[:4], .57)), (10.4, self.center),
                        (10.45, (325, 280, 505, 785, .99)), (10.6, self.center)]:
            self.tick(at, box)
        self.tick(10.65, self.center, age=.5)
        self.tick(12, self.center)
        self.mouse.assert_not_called()
        self.bot.rotate_mouse_raw.assert_not_called()

    def test_turn_requires_new_pair_and_target_switch_resets(self):
        right = (655, 325, 745, 525, .91)
        for at, box in [(10, self.center), (10.1, right), (10.2, right), (10.3, self.center)]:
            self.tick(at, box)
        self.bot.rotate_mouse_raw.assert_called_once()
        self.assertGreater(self.bot.rotate_mouse_raw.call_args.args[0], 0)
        self.mouse.assert_not_called()
        self.tick(10.4, self.center)
        self.assertEqual(self.mouse.call_count, 2)

    def test_sound_alone_no_weapon_and_cursor_block(self):
        self.bot.observer.cue = Mock(side='右')
        self.tick(10)
        self.tick(10.1)
        self.play.weapon = None
        self.tick(10.2, self.center)
        self.tick(10.3, self.center)
        self.play.weapon = ('1', 'M416')
        self.cursor.return_value = True
        self.tick(10.4, self.center)
        self.tick(10.5, self.center)
        self.mouse.assert_not_called()

    def test_focus_loss_after_stop_moving(self):
        self.tick(10, self.center)
        self.stop.side_effect = lambda: setattr(self.focus, 'return_value', 99)
        self.tick(10.1, self.center)
        self.assertTrue(self.bot.running)
        self.assertTrue(self.bot.is_paused)
        self.mouse.assert_not_called()

    def test_pause_even_if_resumed_invalidates_old_frames(self):
        self.tick(10, self.center)
        self.bot.toggle_pause()
        self.bot.toggle_pause()
        self.tick(10.1, self.center)
        self.mouse.assert_not_called()

    def test_click_exception_still_releases_button(self):
        self.tick(10, self.center)
        self.sleep.side_effect = RuntimeError('interrupt')
        with self.assertRaises(RuntimeError):
            self.tick(10.1, self.center)
        self.assertEqual(self.mouse.call_args.args[0], win32con.MOUSEEVENTF_LEFTUP)

    def setup_inventory(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[60:84, 106:162:2] = 160
        frame[150:215, 120:180:2] = 220
        info = {'screen_pos': (5, 6), 'border': (0, 0), 'real_client_size': (960, 540)}
        self.bot.capture_game_screen = Mock(return_value=(frame, info))
        self.cursor.side_effect = lambda: self.bot.human_key_tap.call_args_list.count(call('tab')) == 1
        return frame, info

    def test_formal_empty_room_closes_bag_before_switching_to_hands(self):
        self.setup_inventory()
        inv = Inventory(None, ())
        with patch('logic.solo.read_inventory', return_value=inv), patch('builtins.print') as log:
            self.assertEqual(self.play.loot(room_search=True), inv)
        log.assert_any_call('背包：附近栏未识别到支持的物品。')
        self.bot.human_move_cursor.assert_not_called()
        self.mouse.assert_not_called()
        self.assertIsNone(self.play.weapon)
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('tab'), call('tab'), call('x')])

    def test_empty_second_spot_does_not_toggle_hands_again(self):
        self.setup_inventory()
        inv = Inventory(None, ())
        with patch('logic.solo.read_inventory', return_value=inv):
            self.assertEqual(self.play.loot(room_search=True, keep_hands=True), inv)
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('tab'), call('tab')])

    def test_unmatched_ammo_is_not_reported_as_empty_or_clicked(self):
        self.setup_inventory()
        inv = Inventory(None, (Item('7.62', 190, 146),))
        with patch('logic.solo.read_inventory', return_value=inv), patch('builtins.print') as log:
            self.assertEqual(self.play.loot(room_search=True), inv)
        log.assert_any_call('背包：附近栏已识别 1 行物品，均不符合拾取条件。')
        self.bot.human_move_cursor.assert_not_called()
        self.mouse.assert_not_called()

    def test_formal_unknown_inventory_does_not_switch_to_hands(self):
        self.setup_inventory()
        with patch('logic.solo.read_inventory', return_value=None) as read:
            self.assertIsNone(self.play.loot(room_search=True))
        self.assertEqual(read.call_count, 2)
        self.bot.human_key_tap.assert_called_once_with('tab')
        self.bot.human_move_cursor.assert_not_called()
        self.mouse.assert_not_called()

    def test_confirmed_bag_with_conflicting_slot_closes_without_switching(self):
        self.setup_inventory()
        conflict = parse_inventory([('附近', 80, 60, 48, 24), ('AKM', 1320, 135, 62, 20)],
                                   [('M416', 1320, 135, 62, 20)])
        with patch('logic.solo.read_inventory', return_value=conflict) as read:
            self.assertIsNone(self.play.loot(room_search=True))
        read.assert_called_once()
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('tab'), call('tab')])

    def test_room_first_frame_not_ready_rechecks_then_picks_drink_once(self):
        frame, _ = self.setup_inventory()
        frame[140:153, 169:226:2] = 230
        self.bot.human_move_cursor.side_effect = lambda x, y: setattr(self, 'position', (x, y)) or True
        drink = Inventory(None, (Item('能量饮料', 198, 146),))
        with patch('logic.solo.read_inventory', side_effect=[None, drink, drink]):
            self.assertEqual(self.play.loot(room_search=True), drink)
        self.bot.human_move_cursor.assert_called_once_with(104, 79)
        self.assertEqual([a.args[0] for a in self.mouse.call_args_list],
                         [win32con.MOUSEEVENTF_RIGHTDOWN, win32con.MOUSEEVENTF_RIGHTUP])
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('tab'), call('tab'), call('x')])

    def test_pause_while_waiting_for_second_frame_cancels_retry_and_close(self):
        self.setup_inventory()

        def wait(seconds):
            if seconds == .2:
                self.bot._pause_generation = 1
            return True

        with patch.object(self.play, '_wait', side_effect=wait), patch('logic.solo.read_inventory', return_value=None) as read:
            self.assertIsNone(self.play.loot(room_search=True))
        read.assert_called_once()
        self.bot.human_key_tap.assert_called_once_with('tab')

    def test_formal_empty_room_blocked_by_visible_menu_after_close(self):
        self.setup_inventory()
        self.cursor.side_effect = lambda: self.bot.human_key_tap.called
        with patch('logic.solo.read_inventory', return_value=Inventory(None, ())):
            self.play.loot(room_search=True)
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('tab'), call('tab')])

    def test_formal_room_equips_recognized_weapon_instead_of_switching_to_hands(self):
        self.setup_inventory()
        inv = Inventory(('2', 'AKM'), ())
        with patch('logic.solo.read_inventory', return_value=inv):
            self.assertEqual(self.play.loot(room_search=True), inv)
        self.assertEqual(self.play.weapon, inv.equipped)
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('tab'), call('tab'), call('2'), call('r')])

    def test_training_house_route_reads_equipped_weapon_without_picking_outdoor_items(self):
        self.setup_inventory()
        equipped = ('2', 'AKM')
        with patch('logic.solo.read_inventory', return_value=Inventory(equipped, (Item('7.62', 150, 160),))):
            self.play.loot(check_only=True)
        self.assertEqual(self.play.weapon, equipped)
        self.snap.assert_not_called()
        self.mouse.assert_not_called()
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('tab'), call('tab'), call('2'), call('r')])

    def test_pick_gun_then_ammo_at_updated_position_equip_and_reload(self):
        self.setup_inventory()
        equipped = ('2', 'AKM')
        invs = [Inventory(None, (Item('AKM', 150, 160),)),
                Inventory(equipped, (Item('7.62', 150, 200),)), Inventory(equipped, ())]
        with patch('logic.solo.read_inventory', side_effect=invs):
            self.play.loot()
        self.assertEqual(self.play.weapon, equipped)
        self.bot.human_move_cursor.assert_not_called()
        self.assertEqual(self.snap.call_args_list, [call((80, 86)), call((80, 106))])
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('tab'), call('tab'), call('2'), call('r')])
        self.assertEqual([a.args[0] for a in self.mouse.call_args_list],
                         [win32con.MOUSEEVENTF_RIGHTDOWN, win32con.MOUSEEVENTF_RIGHTUP]*2)
        self.assertGreater(self.play.next_fire, self.clock.return_value)

    def test_loot_supplies_without_weapon_and_stop_on_unchanged_row(self):
        self.setup_inventory()
        meds = Inventory(None, (Item('急救包', 150, 160),))
        drink = Inventory(None, (Item('能量饮料', 150, 200),))
        with patch('logic.solo.read_inventory', side_effect=[meds, drink, drink]):
            self.play.loot()
        self.bot.human_move_cursor.assert_not_called()
        self.assertEqual(self.snap.call_count, 2)
        self.assertIsNone(self.play.weapon)
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('tab'), call('tab')])

    def test_unavailable_supply_does_not_block_next_eligible_row(self):
        self.setup_inventory()
        rows = Inventory(None, (Item('急救包', 150, 160), Item('5.56', 150, 180),
                                Item('绷带', 150, 200)))
        with patch('logic.solo.read_inventory', return_value=rows):
            self.play.loot()
        self.assertEqual(self.snap.call_args_list, [call((80, 86)), call((80, 106))])
        self.assertEqual(self.mouse.call_count, 4)

    def test_pause_during_inventory_ocr_discards_row(self):
        self.setup_inventory()
        def paused(_):
            self.bot._pause_generation = 1
            return Inventory(None, (Item('绷带', 150, 160),))
        with patch('logic.solo.read_inventory', side_effect=paused):
            self.play.loot()
        self.mouse.assert_not_called()
        self.bot.human_key_tap.assert_called_once_with('tab')

    def test_room_hover_rechecks_header_even_when_drink_label_is_unchanged(self):
        frame, info = self.setup_inventory()
        frame[140:153, 169:226:2] = 230
        menu = frame.copy()
        menu[:117] = 0
        self.bot.capture_game_screen.side_effect = [(frame, info), (menu, info), (menu, info)]
        self.bot.human_move_cursor.side_effect = lambda x, y: setattr(self, 'position', (x, y)) or True
        inv = Inventory(None, (Item('能量饮料', 198, 146),))
        with patch('logic.solo.read_inventory', side_effect=[inv, None]):
            self.assertIsNone(self.play.loot(room_search=True))
        self.mouse.assert_not_called()
        self.bot.human_key_tap.assert_called_once_with('tab')

    def test_room_hover_does_not_use_old_equipped_result_after_row_changes(self):
        frame, info = self.setup_inventory()
        moved = frame.copy()
        moved[117:] = np.roll(frame[117:], 61, axis=0)
        self.bot.capture_game_screen.side_effect = [(frame, info), (moved, info)]
        self.bot.human_move_cursor.side_effect = lambda x, y: setattr(self, 'position', (x, y)) or True
        inv = Inventory(('1', 'UMP45'), (Item('.45', 150, 160),))
        with patch('logic.solo.read_inventory', return_value=inv):
            self.assertIsNone(self.play.loot(room_search=True))
        self.bot.human_move_cursor.assert_called_once_with(80, 86)
        self.mouse.assert_not_called()
        self.assertIsNone(self.play.weapon)
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('tab'), call('tab')])

    def test_room_pause_during_initial_read_does_not_start_pickup_or_close_menu(self):
        from logic.solo import RoomInventory
        frame, _ = self.setup_inventory()
        self.cursor.side_effect = None
        self.cursor.return_value = True
        room = RoomInventory()
        room.owned = True

        def paused(_):
            self.bot._pause_generation = getattr(self.bot, '_pause_generation', 0) + 1
            return Inventory(None, ())

        with patch('logic.solo.read_inventory', side_effect=paused), patch('logic.solo.pickup_nearby') as pickup:
            room.hold(self.bot, frame, 10., solo=False, check_circle=False)
            room.hold(self.bot, frame, 12., solo=False, check_circle=True)
        pickup.assert_not_called()
        self.bot.human_key_tap.assert_not_called()

    def test_room_bag_stays_open_and_ignores_unowned_cursor(self):
        from logic.solo import RoomInventory
        bot = Mock()
        bot.check_interrupt.return_value = False
        room = RoomInventory()
        with patch('logic.solo.cursor_visible', return_value=True) as visible, \
                patch('logic.solo.read_inventory', return_value=Inventory(None, ())), \
                patch('logic.solo.pickup_nearby') as pickup:
            room.hold(bot, None, 0, solo=True, check_circle=False)
            bot._ground_press.assert_not_called()
            visible.return_value = False
            room.hold(bot, None, 1, solo=True, check_circle=False)
            visible.return_value = True
            for now in (1.7, 2., 5., 9.):
                room.hold(bot, None, now, solo=True, check_circle=False)
            bot._ground_press.assert_called_once_with('tab')
            pickup.assert_called_once()
            self.assertTrue(pickup.call_args.kwargs['hover'])
            room.hold(bot, None, 10, solo=True, check_circle=True)
            self.assertEqual(bot._ground_press.call_count, 2)
            visible.return_value = False
            self.assertFalse(room.hold(bot, None, 11, solo=True, check_circle=True))
            room.hold(bot, None, 12, solo=True, check_circle=False)
            self.assertEqual(bot._ground_press.call_count, 3)

    def test_room_stay_timer_expires_after_fixed_interval(self):
        from logic.solo import ROOM_STAY_SECONDS, RoomInventory
        room = RoomInventory(started_at=100.0)
        self.assertFalse(room.expired(100.0 + ROOM_STAY_SECONDS - .01))
        self.assertTrue(room.expired(100.0 + ROOM_STAY_SECONDS))

    def test_regular_loot_reuses_same_position_without_sliding_or_blind_repeats(self):
        from logic.solo import pickup_nearby
        self.setup_inventory()
        self.cursor.side_effect = None
        self.cursor.return_value = True
        rows = [Inventory(None, (Item(name, 150, 160),)) for name in ('急救包', '绷带', '绷带')]
        with patch('logic.solo.read_inventory', side_effect=rows):
            pickup_nearby(self.bot, lambda: True, lambda delay: True)
        self.bot.human_move_cursor.assert_not_called()
        self.snap.assert_called_once_with((80, 86))
        self.assertEqual(self.mouse.call_count, 4)

    def test_changed_row_no_right_click_or_false_weapon(self):
        frame, info = self.setup_inventory()
        changed = frame.copy()
        changed[117:] = 0
        self.bot.capture_game_screen.side_effect = [(frame, info), (changed, info)]
        with patch('logic.solo.read_inventory', return_value=Inventory(None, (Item('AKM', 150, 160),))):
            self.play.loot()
        self.assertIsNone(self.play.weapon)
        self.mouse.assert_not_called()
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('tab'), call('tab')])

    def test_stop_during_ocr_no_more_inputs(self):
        self.setup_inventory()
        def stop(frame):
            self.bot.request_stop()
            return Inventory(('1', 'AKM'), ())
        with patch('logic.solo.read_inventory', side_effect=stop):
            self.play.loot()
        self.assertIsNone(self.play.weapon)
        self.bot.human_key_tap.assert_called_once_with('tab')
        self.mouse.assert_not_called()

    def test_solo_does_not_enable_audio_or_async_vision(self):
        self.bot.solo_enabled, self.bot.observe_enabled, self.bot.observe_error = True, False, ''
        self.bot._use_cuda, self.bot.observer = False, None
        with patch('logic.bot.Observer') as create:
            self.bot._observe_frame(None)
        create.return_value.start.assert_called_once_with(audio=False, background_vision=False)
        create.return_value.submit.assert_not_called()

    def test_ground_counter_without_weapon_or_audio_suppresses_damage_mode(self):
        bot = self.bot
        bot.solo_enabled, bot.observe_enabled, bot.observe_error = True, False, ''
        bot._observe_frame = Mock()
        obs = bot.observer
        obs.detect.return_value = [self.near]
        bot._damage_runner = Mock()
        bot._damage_runner.enabled.return_value = True
        bot.handle_endgame = Mock(side_effect=[False, False, False, True])
        bot._load_img = Mock(return_value=None)
        frame = np.zeros((800, 1000, 3), dtype=np.uint8)
        def capture():
            self.clock.return_value += .10
            return frame, {}
        bot.capture_game_screen = capture
        with patch('logic.bot.cursor_visible', return_value=False), patch('logic.bot.indoors', return_value=False), \
                patch('logic.bot.DoorPrompt.read', return_value=None), patch('logic.bot.combat_state', return_value='hands'):
            bot.start_auto_run()
        self.assertEqual(obs.detect.call_count, 3)
        self.assertEqual(self.mouse.call_count, 2)
        bot._damage_runner.tick.assert_not_called()
        bot.human_key_tap.assert_not_called()

    def test_uncertain_hand_after_throwable_never_uses_old_inventory_to_shoot(self):
        self.play.update_hand('throwable')
        self.play.update_hand(None)
        self.assertFalse(self.play.can_shoot())
        self.tick(10., self.center)
        self.tick(10.1, self.center)
        self.mouse.assert_not_called()
        self.play.update_hand('gun')
        self.assertTrue(self.play.can_shoot())

    def test_unreadable_after_gun_hud_interrupts_pair(self):
        self.play.update_hand('gun')
        self.tick(10., self.center)
        self.play.update_hand(None)
        self.assertFalse(self.play.can_shoot())
        self.play.update_hand('gun')
        self.tick(10.2, self.center)
        self.mouse.assert_not_called()

    def test_confirmed_switch_without_target_allows_later_new_throwable(self):
        for at, hand in [(10., 'empty'), (10.1, 'empty'), (10.6, 'hands'), (10.7, 'hands'),
                         (12., 'throwable'), (12.1, 'throwable')]:
            self.clock.return_value = at + .02
            self.play.update_hand(hand)
            self.close_tick(at, hand, [] if hand == 'hands' else None)
        self.assertEqual(self.bot.human_key_tap.call_args_list, [call('x'), call('x')])
        self.mouse.assert_not_called()

    def test_switch_not_rearmed_by_transient_hands_frame(self):
        for i, hand in enumerate(('throwable', 'throwable', 'hands', 'throwable', 'throwable', 'throwable', 'throwable')):
            self.play.update_hand(hand)
            self.close_tick(10. + i*.1, hand)
        self.bot.human_key_tap.assert_called_once_with('x')
        self.mouse.assert_not_called()

    def test_warmup_reuses_only_model_not_audio_or_frames(self):
        bot = self.bot
        bot.solo_enabled, bot.observe_enabled, bot.observe_error = True, False, ''
        bot._use_cuda, bot.observer = False, None
        bot._run_auto = Mock(side_effect=lambda: bot._observe_frame(None))
        with patch('logic.bot.Observer') as create, patch('logic.bot.load_person_model') as load, \
                patch('logic.bot.person_rows') as predict:
            bot.run()
        predict.assert_called_once()
        self.assertTrue(predict.call_args.kwargs['close'])
        self.assertIs(create.return_value.model, load.return_value)
        self.assertIsNone(bot._solo_model)
        create.return_value.start.assert_called_once_with(audio=False, background_vision=False)

    def test_ground_loop_loot_two_frames_then_exit_on_results(self):
        bot = self.bot
        bot.image_dir = 'image'
        bot.solo_enabled, bot.observe_enabled, bot.observe_error = True, False, ''
        bot._observe_frame = Mock()
        bot.observer.detect.return_value = [self.center]
        bot.handle_endgame = Mock(side_effect=[False]*5 + [True])
        bot._load_img = Mock(return_value=None)
        frame = np.zeros((800, 1000, 3), dtype=np.uint8)
        def capture():
            self.clock.return_value += .10
            return frame, {}
        bot.capture_game_screen = Mock(side_effect=capture)
        def equip(play, *, room_search):
            self.assertTrue(room_search)
            self.mouse.assert_not_called()
            play.weapon = ('1', 'M416')
        observer = bot.observer
        with patch('logic.bot.cursor_visible', return_value=False), \
                patch('logic.bot.indoors', return_value=True), patch('logic.bot.DoorPrompt.read', return_value=None), \
                patch('logic.bot.DoorEntry') as entry, \
                patch.object(SoloPlay, 'loot', autospec=True, side_effect=equip) as loot:
            entry.return_value.update.return_value = 'inside'
            bot.start_auto_run()
        loot.assert_called_once()
        self.assertEqual(observer.detect.call_count, 2)
        self.assertEqual([a.args[0] for a in self.mouse.call_args_list],
                         [win32con.MOUSEEVENTF_LEFTDOWN, win32con.MOUSEEVENTF_LEFTUP])
        observer.close.assert_called_once()
        self.assertIsNone(bot._ground_keys)

    def test_training_shared_model_is_used_without_audio(self):
        bot = self.bot
        bot.solo_enabled, bot.observe_enabled, bot.observe_error = True, False, ''
        bot._use_cuda, bot.observer, bot.training_detector = False, None, Mock()
        with patch('logic.bot.Observer') as create:
            bot._observe_frame(None, training=True)
        self.assertIs(create.return_value.training, True)
        self.assertIs(create.return_value.training_detector, bot.training_detector)
        create.return_value.start.assert_called_once_with(audio=False, background_vision=False)

    def test_training_late_equipment_and_people_overlay_during_route(self):
        from core.landing_map import HouseRoute
        bot = self.bot
        bot.solo_enabled, bot.observe_enabled, bot.observe_error = True, False, ''
        bot._training_route = HouseRoute.from_waypoint((560, 550), 10.)
        bot._observe_frame = Mock()
        bot.yolo_model = None
        bot.yolo_overlay_enabled, bot.yolo_overlay_sink = True, Mock()
        bot.find_target_on_compass = Mock(return_value=960)
        bot.get_radar_distance = Mock(return_value=190)
        bot._load_img = Mock(return_value=None)
        bot.handle_endgame = Mock(side_effect=[False]*5 + [True])
        frame = np.zeros((800, 1000, 3), dtype=np.uint8)
        moments = iter([10., 12.1, 28., 31.1, 31.24, 31.4])
        def advance():
            self.clock.return_value = next(moments)
            return False
        bot.check_interrupt.side_effect = advance
        bot.capture_game_screen = Mock(return_value=(frame, {}))
        observer = bot.observer
        observer.detect.return_value = [self.center]
        def inspect(play, *, check_only):
            self.assertTrue(check_only)
            if self.clock.return_value > 27:
                play.weapon = ('2', 'AKM')
        with patch('logic.bot.cursor_visible', return_value=False), \
                patch('logic.bot.pydirectinput.keyDown'), patch('logic.bot.pydirectinput.keyUp'), \
                patch.object(SoloPlay, 'active', return_value=True), \
                patch.object(SoloPlay, 'loot', autospec=True, side_effect=inspect) as loot:
            bot.start_auto_run(training=True)
        self.assertEqual(loot.call_count, 3)
        self.assertEqual(observer.detect.call_count, 2)
        self.assertEqual(self.mouse.call_count, 2)
        self.assertEqual(bot.yolo_overlay_sink.call_args.args[0], [(*self.center, -1)])

    def test_training_slow_detection_uses_next_fresh_frame_to_move(self):
        bot = self.bot
        bot.image_dir = 'image'
        bot.solo_enabled, bot.observe_enabled, bot.observe_error = True, False, ''
        bot._observe_frame = Mock()
        bot.yolo_model = Mock()
        bot._detections = Mock(return_value=[])
        bot._interaction_score = Mock(return_value=0.)
        bot.find_target_on_compass = Mock(return_value=None)
        bot._load_img = Mock(return_value=None)
        bot.handle_endgame = Mock(side_effect=[False, False, False, True])
        frame = np.zeros((800, 1000, 3), dtype=np.uint8)
        bot.capture_game_screen = Mock(return_value=(frame, {}))
        def slow_detect(*args):
            self.clock.return_value += .4
            return [self.center]
        observer = bot.observer
        observer.detect.side_effect = slow_detect
        def equip(play, *, check_only):
            self.assertFalse(check_only)
            play.weapon = ('1', 'M416')
        with patch('logic.bot.cursor_visible', return_value=False), \
                patch('logic.bot.pydirectinput.keyDown', return_value=True) as down, \
                patch('logic.bot.pydirectinput.keyUp', return_value=True) as up, \
                patch.object(SoloPlay, 'loot', autospec=True, side_effect=equip):
            bot.start_auto_run(training=True)
        observer.detect.assert_called_once()
        bot._detections.assert_called_once()
        self.assertEqual(down.call_args_list, [call('w'), call('shift')])
        self.assertEqual(up.call_args_list, [call('w', _pause=False), call('shift', _pause=False)])
        self.mouse.assert_not_called()

    def test_training_inventory_retry_compass_run_and_confirmed_fire(self):
        bot = self.bot
        bot.solo_enabled, bot.observe_enabled, bot.observe_error = True, False, ''
        bot._observe_frame = Mock()
        bot.yolo_model = None
        bot._interaction_score = Mock(return_value=0.)
        bot.find_target_on_compass = Mock(return_value=500)
        bot._load_img = Mock(return_value=None)
        bot.handle_endgame = Mock(side_effect=[False] * 6 + [True])
        bot._circle_runner, bot._resource_walker, bot._damage_runner = Mock(), Mock(), Mock()
        frame = np.zeros((800, 1000, 3), dtype=np.uint8)
        # 每次循环取帧前推进时钟，避免把换弹等待误算为识别延迟。
        moments = iter([10., 11., 12.1, 15.3, 15.4, 15.5, 15.6])
        def advance():
            self.clock.return_value = next(moments)
            return False
        bot.check_interrupt.side_effect = advance
        bot.capture_game_screen = Mock(return_value=(frame, {}))
        observer = bot.observer
        observer.detect.side_effect = [[], [self.center], [self.center]]
        def inventory(play, *, check_only, hover):
            self.assertFalse(hover)
            self.assertFalse(check_only)
            self.cursor.return_value = True
            return Inventory(('1', 'M416') if self.clock.return_value > 12 else None, ())
        def tap(key):
            self.cursor.return_value = False
            return True, True
        bot.human_key_tap.side_effect = tap
        with patch('logic.bot.cursor_visible', return_value=False), \
                patch('logic.bot.pydirectinput.keyDown', return_value=True) as down, \
                patch('logic.bot.pydirectinput.keyUp', return_value=True) as up, \
                patch.object(SoloPlay, 'active', return_value=True), \
                patch.object(SoloPlay, '_inventory', autospec=True, side_effect=inventory) as inspect:
            bot.start_auto_run(training=True)
        self.assertEqual(inspect.call_count, 2)
        self.assertEqual(bot.human_key_tap.call_args_list, [call('tab')] * 4 + [call('1'), call('r')])
        down.assert_any_call('w')
        up.assert_any_call('w', _pause=False)
        self.assertEqual([c.args[0] for c in self.mouse.call_args_list],
                         [win32con.MOUSEEVENTF_LEFTDOWN, win32con.MOUSEEVENTF_LEFTUP])
        for runner in (bot._circle_runner, bot._resource_walker, bot._damage_runner):
            runner.tick.assert_not_called()
