"""Windows 启动聚焦：只对指定窗口请求焦点，不模拟键鼠或附加线程。"""
import ctypes
from ctypes import wintypes

import pythoncom
import win32gui


class _GuiThreadInfo(ctypes.Structure):
    _fields_ = [
        ('cbSize', wintypes.DWORD), ('flags', wintypes.DWORD),
        ('hwndActive', wintypes.HWND), ('hwndFocus', wintypes.HWND),
        ('hwndCapture', wintypes.HWND), ('hwndMenuOwner', wintypes.HWND),
        ('hwndMoveSize', wintypes.HWND), ('hwndCaret', wintypes.HWND),
        ('rcCaret', wintypes.RECT),
    ]


def has_keyboard_focus(hwnd):
    # GetFocus 只能查询调用线程；线程 ID 0 表示当前前台线程。
    info = _GuiThreadInfo()
    info.cbSize = ctypes.sizeof(info)
    if not ctypes.windll.user32.GetGUIThreadInfo(0, ctypes.byref(info)):
        return False
    return bool(info.hwndActive == hwnd and info.hwndFocus and
                (info.hwndFocus == hwnd or win32gui.IsChild(hwnd, info.hwndFocus)))


def request_keyboard_focus(hwnd):
    """用 UI Automation 请求窗口焦点；成功与否由调用方复核。"""
    pythoncom.CoInitializeEx(pythoncom.COINIT_MULTITHREADED)
    try:
        uia = ctypes.WinDLL('UIAutomationCore.dll')
        node = ctypes.c_void_p()
        if uia.UiaNodeFromHandle(wintypes.HWND(hwnd), ctypes.byref(node)) < 0 or not node.value:
            return
        try:
            uia.UiaSetFocus(node)
        finally:
            uia.UiaNodeRelease(node)
    finally:
        pythoncom.CoUninitialize()
