"""Захват камеры через OpenCV (дока 4.1, 6.3)."""

import os
import threading
import time
import cv2
from .. import config as C


class Camera:
    def __init__(
        self, index: int = C.CAM_INDEX, w: int = C.FRAME_W, h: int = C.FRAME_H
    ):
        self.index = index
        self.w, self.h = w, h
        self.cap = None
        self._released = False
        self._lock = threading.Lock()
        self._next_retry = 0.0
        self._backoff = 0.1
        self.cap = self._open(index)
        self._t0 = time.monotonic()
        self._n = 0
        self.fps = 0.0
        self._fails = 0

    def _open(self, index):
        if os.name == "nt":
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(index)
        try:
            # CAP_DSHOW быстрее на Windows; на Linux флаг игнорируется
            if not cap.isOpened():
                old_cap, cap = cap, None
                try:
                    old_cap.release()
                except Exception:
                    pass
                cap = cv2.VideoCapture(index)
            if not cap.isOpened():
                raise RuntimeError(
                    f"Камера {index} не открылась. Проверь подключение / индекс."
                )
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)
            cap.set(cv2.CAP_PROP_FPS, C.FPS_TARGET)
            return cap
        except Exception:
            try:
                if cap is not None:
                    cap.release()
            except Exception:
                pass
            raise

    def read(self):
        if self._released:
            return None
        with self._lock:
            if self._released:
                return None
            if self.cap is None:
                if time.monotonic() < self._next_retry:
                    return None
                try:
                    self.cap = self._open(self.index)
                except Exception:
                    self._next_retry = time.monotonic() + self._backoff
                    self._backoff = min(self._backoff * 2, 5.0)
                    return None
            cap = self.cap
        try:
            ok, frame = cap.read() if cap is not None else (False, None)
        except Exception:
            ok, frame = False, None
        if not ok or frame is None:
            self._fails += 1
            # до 30 битых кадров — терпим, дальше пробуем переоткрыть
            if self._fails >= 30:
                with self._lock:
                    try:
                        if self.cap is not None:
                            self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                    self._next_retry = time.monotonic() + self._backoff
                    self._backoff = min(self._backoff * 2, 5.0)
                self._fails = 0
            return None
        self._fails = 0
        self._backoff = 0.1
        self._next_retry = 0.0
        frame = cv2.flip(frame, 1)  # зеркалим как в selfie-режиме
        self._n += 1
        now = time.monotonic()
        dt = now - self._t0
        if dt >= 1.0:
            self.fps = self._n / dt
            self._n = 0
            self._t0 = now
        return frame

    def is_opened(self):
        with self._lock:
            if self._released or self.cap is None:
                return False
            cap = self.cap
        try:
            return bool(cap.isOpened())
        except Exception:
            return False

    def release(self):
        with self._lock:
            if self._released:
                return
            self._released = True
            cap, self.cap = self.cap, None
        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass


if __name__ == "__main__":
    cam = Camera()
    print("Нажми Q для выхода")
    while True:
        f = cam.read()
        if f is None:
            continue
        cv2.putText(
            f,
            f"FPS {cam.fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        cv2.imshow("EyeConnect capture (Q - выход)", f)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
            break
    cam.release()
    cv2.destroyAllWindows()
