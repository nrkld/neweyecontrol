"""CSV-лог сессии: gaze ~15Гц + dwell-события (дока 8.4).

Gaze-логи — чувствительные данные, хранятся локально. Не коммитить,
при передаче — шифровать."""
import csv
import json
import os
import threading
import time
import warnings
from .. import config as C


def _private_file(path):
    try:
        os.chmod(path, 0o600)
    except Exception:
        pass


class SessionLog:
    def __init__(self, name="session", meta=None, flush_every=30,
                 max_rows=200_000, max_bytes=50 * 1024 * 1024):
        C.ensure_profile_dir()
        warnings.warn("Gaze-логи содержат чувствительные данные: храните локально, не коммитьте", UserWarning, stacklevel=2)
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.path = C.PROFILE_DIR / f"{name}_{ts}.csv"
        self.f = open(self.path, "w", newline="", encoding="utf-8")
        _private_file(self.path)
        self.w = csv.writer(self.f)
        self.w.writerow(["t", "kind", "x", "y", "key", "text"])
        self._n = 0
        self._flush_every = max(1, int(flush_every))
        self._max_rows = max(1, int(max_rows))
        self._max_bytes = max(1024, int(max_bytes))
        self._lock = threading.Lock()
        self._closed = False
        self._capped = False
        if meta:
            try:
                mp = self.path.with_suffix(".json")
                mp.write_text(json.dumps({"ts": ts, **meta}, ensure_ascii=False), encoding="utf-8")
                _private_file(mp)
            except Exception:
                pass

    def gaze(self, x, y):
        with self._lock:
            if self._closed or self._capped:
                return False
            try:
                self.w.writerow([time.time(), "gaze", f"{x:.1f}", f"{y:.1f}", "", ""])
            except ValueError:
                return False
            self._n += 1
            stop = self._over_limit_locked()
            if stop:
                self._capped = True
            need_flush = self._n % self._flush_every == 0
        if stop or need_flush:
            self.flush()
        return True

    def event(self, key, text=""):
        with self._lock:
            if self._closed or self._capped:
                return False
            try:
                self.w.writerow([time.time(), "dwell", "", "", key, text])
            except ValueError:
                return False
            self._n += 1
            stop = self._over_limit_locked()
            if stop:
                self._capped = True
        self.flush()
        return True

    def _tick(self):
        self._n += 1
        if self._n % self._flush_every == 0:
            self.flush()

    def _over_limit_locked(self):
        if self._n >= self._max_rows:
            return True
        try:
            return self.f.tell() >= self._max_bytes
        except Exception:
            return False

    def flush(self):
        try:
            with self._lock:
                if self._closed:
                    return
                self.f.flush()
        except Exception:
            pass

    def close(self):
        with self._lock:
            if self._closed:
                return self.path
            self._closed = True
            try:
                self.f.flush()
            except Exception:
                pass
            try:
                self.f.close()
            except Exception:
                pass
        return self.path
