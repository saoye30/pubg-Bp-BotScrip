"""各模式每局独立文本日志。与控制台队列分开，局内写入不依赖 Tk 消费进度。"""
from datetime import datetime
from pathlib import Path
import re
from threading import RLock
from time import monotonic


_KEEP_MATCHES = 3
_LOG_NAME = re.compile(r'[0-9]{8}-[0-9]{6}-[0-9]{6}\.log')
_LOG_HEADER = re.compile(r'^\[\d{2}:\d{2}:\d{2}\.\d{3}\] 对局开始：')
_PRIVATE = re.compile(r'密码|password|pin_code|GameUserSettings\.ini|strategy_settings\.json|\.afk-backup', re.I)
# 堆栈保留文件名、行号和函数名，不把本机用户目录写进对局文件。
_PATH = re.compile(r'(?i)(?:[a-z]:[\\/]|\\\\|/Users/|/home/)[^"\r\n]*[\\/]')


class MatchLog:
    def __init__(self, folder: Path, map_name: str, mode: str):
        self.folder = folder
        self.label = f'{map_name} · {mode}'
        self._lock = RLock()
        self._file = None
        self._started = None

    def begin(self, reason):
        with self._lock:
            if self._started is not None:  # 重试匹配不切文件，写入失败也只提示一次。
                return
            self._started = monotonic()
            now = datetime.now()
            try:
                self.folder.mkdir(parents=True, exist_ok=True)
                path = self.folder / f'{now:%Y%m%d-%H%M%S-%f}.log'
                self._file = path.open('x', encoding='utf-8', errors='replace', buffering=1)
            except OSError as exc:
                self._failed(exc)
                return
            self.write(f'对局开始：{self.label} · {reason}')
            if self._file is not None:
                print(f'对局日志：{path.name}')
                self._prune(path)

    def _prune(self, current):
        # 当前局占一个名额。只清理文件名和首行均符合格式的本机对局日志。
        remaining = _KEEP_MATCHES - 1
        try:
            for path in sorted(self.folder.iterdir(), reverse=True):
                if path == current or not _LOG_NAME.fullmatch(path.name):
                    continue
                if path.is_symlink() or not path.is_file():
                    continue
                with path.open(encoding='utf-8', errors='replace') as stream:
                    if not _LOG_HEADER.match(stream.readline(64)):
                        continue
                if remaining:
                    remaining -= 1
                else:
                    path.unlink()
        except OSError as exc:
            print(f'旧对局日志清理失败（{type(exc).__name__}），本局继续记录。')

    def write(self, text):
        with self._lock:
            if self._file is None:
                return
            stamp = datetime.now().strftime('%H:%M:%S.%f')[:-3]
            try:
                for line in text.strip().splitlines():
                    if not line.strip() or line.startswith('对局日志：') or _PRIVATE.search(line):
                        continue
                    line = _PATH.sub('', line)
                    line = re.sub(r'\d{6,}', '[数字已隐藏]', line)
                    self._file.write(f'[{stamp}] {line.rstrip()}\n')
            except OSError as exc:
                self._failed(exc)

    def finish(self, reason):
        with self._lock:
            if self._started is None:
                return
            self.write(f'对局结束：{reason} · 耗时 {monotonic() - self._started:.1f} 秒')
            self._started = None
            stream, self._file = self._file, None
            if stream is not None:
                try:
                    stream.close()
                except OSError as exc:
                    self._failed(exc)

    def _failed(self, exc):
        stream, self._file = self._file, None
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass  # 原始写入错误已在下方报告。
        print(f'对局日志写入失败（{type(exc).__name__}），本局仅保留控制台日志，请检查目录权限或磁盘空间。')
