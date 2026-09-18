"""Калибровка 25 равноудалённых точек serpentine: settle + 1.5с фиксация, robust-mean.

Рисерч-приемы: serpentine порядок (меньше длинные саккады, лучше circular/spiral),
delay после смены точки (Hannibal730), медиана+MAD вместо mean, резка саккад,
RANSAC-refit в регрессоре, LOO-валидация, drift-контроль.
"""
import time

import cv2
import numpy as np

from .. import config as C
from ..gaze.normalize import is_saccade, robust_mean


def grid_points(w, h, n=25, margin: float = 0.0, serpentine: bool = True):
    """25 основных точек на краю экрана (углы включены)."""
    try:
        total = int(n[1]) if isinstance(n, (tuple, list)) else int(n)
    except Exception:
        total = C.CALIB_POINTS
    if total < 5:
        total = C.CALIB_POINTS
    return auto_grid(w, h, total, margin=margin, serpentine=serpentine)


def auto_grid(w, h, n_total, margin=0.0, serpentine=True):
    """25 точек 5x5: края шариков касаются края дисплея (r=9/14 => отступ 9/14)."""
    if margin <= 1e-9:
        cols = rows = int(round(n_total ** 0.5))
        if cols * rows < n_total:
            cols += 1
        if cols * rows < n_total:
            rows += 1
        while cols * rows > n_total + 8 and cols > 2:
            cols -= 1
        if cols * rows < n_total:
            cols += 1
        if cols * rows != n_total:
            cols, rows = 5, 5
        pad_x, pad_y = 9, 9
        if w > 2 * pad_x and h > 2 * pad_y:
            sx = (w - 1 - 2 * pad_x) / (cols - 1) if cols > 1 else 0
            sy = (h - 1 - 2 * pad_y) / (rows - 1) if rows > 1 else 0
            pts = []
            for r in range(rows):
                y = pad_y + r * sy
                xs = [pad_x + c * sx for c in range(cols)]
                if serpentine and r % 2:
                    xs = xs[::-1]
                for x in xs:
                    pts.append((float(x), float(y)))
            return pts[:n_total]
        sx = (w - 1) / (cols - 1) if cols > 1 else 0
        sy = (h - 1) / (rows - 1) if rows > 1 else 0
        pts = []
        for r in range(rows):
            xs = [c * sx for c in range(cols)]
            if serpentine and r % 2:
                xs = xs[::-1]
            for x in xs:
                pts.append((float(x), float(r * sy)))
        return pts[:n_total]
    aspect = w / h
    best = None
    for cols in range(2, 41):
        for rows in range(2, 41):
            total = cols * rows
            if total < n_total or total > n_total + 12:
                continue
            sx = (w * (1 - 2 * margin)) / (cols - 1)
            sy = (h * (1 - 2 * margin)) / (rows - 1)
            s = min(sx, sy)
            xm = (w - s * (cols - 1)) / 2 / w
            ym = (h - s * (rows - 1)) / 2 / h
            cost = (max(xm, ym),
                    abs((cols - 1) / (rows - 1) - aspect) / aspect,
                    total)
            if best is None or cost < best[0]:
                best = (cost, cols, rows)
    if best is None:
        # Под этот margin прямоугольная сетка не легла — работаем от края.
        return auto_grid(w, h, n_total, margin=0.0, serpentine=serpentine)
    _, cols, rows = best
    sx = (w * (1 - 2 * margin)) / (cols - 1)
    sy = (h * (1 - 2 * margin)) / (rows - 1)
    s = min(sx, sy)
    x0 = (w - s * (cols - 1)) / 2
    y0 = (h - s * (rows - 1)) / 2
    pts = []
    for r in range(rows):
        xs = [x0 + c * s for c in range(cols)]
        if serpentine and r % 2:
            xs = xs[::-1]
        for x in xs:
            pts.append((float(x), float(y0 + r * s)))
    return pts


def wait_for_start(win, lines, w=640, h=200):
    """Стартовый экран: ПРОБЕЛ/Enter/клик — начать, Q/Esc — отмена."""
    clicked = {"v": False}

    def on_mouse(e, x, y, f, p):
        if e == cv2.EVENT_LBUTTONDOWN:
            clicked["v"] = True

    try:
        cv2.setMouseCallback(win, on_mouse)
    except Exception:
        pass
    while True:
        canvas = np.zeros((h, w, 3), np.uint8)
        for j, ln in enumerate(lines):
            cv2.putText(canvas, ln, (20, 40 + j * 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow(win, canvas)
        k = cv2.waitKey(100) & 0xFF
        if k in (32, 13) or clicked["v"]:
            try:
                cv2.setMouseCallback(win, lambda *a: None)
            except Exception:
                pass
            return True
        if k in (ord("q"), ord("Q"), 27):
            raise KeyboardInterrupt


def run_calibration(cam, tracker, filt, screen_w=1280, screen_h=720, avg_s=None,
                    grid=None, dwell_s=None, wait=True, margin=None, fullscreen=True,
                    saccade_thr=0.25):
    """Интерактив: смотри на точку. Возвращает (feats, screens, info).
    Всегда 25 точек на краю (углы на 0,0) serpentine на весь экран, кадр каждые 0.1с.
    info: {"eye_w": средняя ширина глаза в px (0.0 если трекер не отдаёт)} —
    пишется в профиль для детектора сдвига головы.
    Параметры grid/margin оставлены для совместимости и игнорируются."""
    nspec = ("auto", C.CALIB_POINTS)
    dense = True
    mgn = float(margin) if margin is not None else C.CALIB_MARGIN
    pts = grid_points(screen_w, screen_h, n=nspec, margin=mgn, serpentine=True)
    dwell = float(dwell_s) if dwell_s else C.CALIBDWELL_S
    feats, screens = [], []
    avg_window = float(avg_s) if avg_s else float(C.CALIB_AVG_S)
    if dwell <= C.CALIB_SETTLE_S:
        raise ValueError(f"dwell {dwell}с <= settle {C.CALIB_SETTLE_S}с: "
                         f"окно выборки пустое, все точки пропадут")
    bad_streak = 0
    all_samples = []  # (point_idx, feat) для gaze_samples_*.npz
    eye_ws = []  # ширина глаза по кадрам — в профиль (детектор сдвига головы)
    win = "EyeConnect калибровка (Q - отмена)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    if fullscreen:
        try:
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        except Exception:
            pass
    if wait:
        total = len(pts) * (dwell + 0.3)
        try:
            wait_for_start(win, [
                f"Points: {len(pts)}, ~{total:.0f} sec.",
                "Sit 60cm, look at RED dot.",
                "SPACE/click - start, Q/Esc - cancel.",
            ], w=screen_w, h=200)
        except KeyboardInterrupt:
            cv2.destroyWindow(win)
            print("Калибровка не начата")
            return np.array(feats), np.array(screens), {"eye_w": 0.0}
    try:
        for i, (sx, sy) in enumerate(pts):
            filt.reset()  # не тянуть хвост от прошлой саккады
            t_start = time.time()
            t_settle = t_start + C.CALIB_SETTLE_S
            t_end = t_start + dwell
            buf = []
            prev = None
            n_total, n_ok, n_cut = 0, 0, 0
            t_avg_start = t_end - avg_window
            prev_ft = None  # для честного dt фильтра Калмана
            while time.time() < t_end:
                loop_t0 = time.time()
                f = cam.read()
                if f is None:
                    dt = time.time() - loop_t0
                    if dt < 0.1:
                        time.sleep(0.1 - dt)
                    continue
                try:
                    feat, conf, dbg = tracker.process(f)
                    conf_v = float(conf)
                except Exception:
                    feat, conf_v, dbg = None, float("-inf"), {}
                n_total += 1
                now = time.time()
                sampling = now >= t_avg_start and now >= t_settle
                if feat is not None and conf_v >= C.MP_MIN_CONF:
                    # резка саккад/морганий до усреднения
                    if prev is not None and is_saccade(prev, feat, thr=saccade_thr):
                        n_cut += 1
                        filt.reset()
                        prev = None
                        continue
                    prev = feat
                    n_ok += 1
                    try:
                        dt = now - prev_ft if prev_ft is not None else 0.1
                        prev_ft = now
                        sm = filt.update(feat, dt=dt)
                    except Exception:
                        n_cut += 1
                        filt.reset()
                        prev = None
                        continue
                    all_samples.append((i, float(sm[0]), float(sm[1])))
                    try:
                        _ew = float((dbg or {}).get("eye_w", 0.0) or 0.0)
                    except Exception:
                        _ew = 0.0
                    if _ew > 0:
                        eye_ws.append(_ew)
                    if sampling:
                        buf.append(np.asarray(sm, dtype=float))
                else:
                    # лицо потеряно — сбросить фильтр, чтобы не было прыжка
                    filt.reset()
                    prev = None
                remain = max(0.0, t_end - now)
                phase_settle = now < t_settle
                canvas = np.zeros((screen_h, screen_w, 3), np.uint8)
                cx, cy = int(sx), int(sy)
                if phase_settle:
                    # кольцо — идёт саккада, данные не пишем (Hannibal delay)
                    cv2.circle(canvas, (cx, cy), 14, (0, 165, 255), 2)
                else:
                    # маленькая точка (r=9): точнее фиксация взгляда
                    cv2.circle(canvas, (cx, cy), 9, (0, 0, 255), -1)
                cv2.putText(canvas, f"{i+1}/{len(pts)} look {remain:.1f}s det {n_ok}/{max(1,n_total)} cut {n_cut}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow(win, canvas)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    raise KeyboardInterrupt
                dt = time.time() - loop_t0
                if dt < 0.1:
                    time.sleep(0.1 - dt)
            if buf:
                det_rate = n_ok / max(1, n_total)
                if det_rate < 0.3:
                    print(f"Точка {i+1}: мало детекций ({det_rate:.0%}) — пропущена")
                    bad_streak += 1
                    if bad_streak >= 10:
                        print("10 точек подряд без детекций — прерываю, проверь свет/посадку")
                        break
                    continue
                try:
                    m, s, nin, ntot = robust_mean(buf)
                except ValueError:
                    print(f"Точка {i+1}: пустой буфер — пропущена")
                    bad_streak += 1
                    if bad_streak >= 10:
                        print("10 точек подряд без детекций — прерываю, проверь свет/посадку")
                        break
                    continue
                if float(np.mean(s)) > 0.12:
                    print(f"Точка {i+1}: шумно (std {np.mean(s):.3f}) — взята медиана, держи голову ровнее")
                feats.append(m)
                screens.append((sx, sy))
                bad_streak = 0
            else:
                print(f"Точка {i+1}: лицо терялось — пропущена")
                bad_streak += 1
                if bad_streak >= 10:
                    print("10 точек подряд без детекций — прерываю, проверь свет/посадку")
                    break
    except KeyboardInterrupt:
        print("Калибровка прервана")
    finally:
        cv2.destroyWindow(win)
    # сырые сэмплы для анализа (как Hannibal data/gaze_samples_*.npz).
    # gaze = медданные: сразу приватные права + ротация (держим последние 5).
    try:
        if all_samples:
            import os
            C.ensure_profile_dir()
            ts = time.strftime("%Y%m%d_%H%M%S")
            dest = C.PROFILE_DIR / f"gaze_samples_{ts}.npz"
            a = np.array(all_samples, dtype=float)
            np.savez(dest,
                      samples=a, feats=np.array(feats), screens=np.array(screens))
            try:
                os.chmod(dest, 0o600)
            except Exception:
                pass
            try:
                olds = sorted(C.PROFILE_DIR.glob("gaze_samples_*.npz"),
                              key=lambda p: p.stat().st_mtime)
                for old in olds[:-5]:
                    try:
                        old.unlink()
                    except Exception:
                        pass
            except Exception:
                pass
    except Exception:
        pass
    try:
        eye_w = float(sum(eye_ws) / len(eye_ws)) if eye_ws else 0.0
    except Exception:
        eye_w = 0.0
    return np.array(feats), np.array(screens), {"eye_w": eye_w}


def calibrate_wink(cam, tracker, screen_w=1920, screen_h=1080, timeout_s=6.0):
    """Wink калибровка в конце основной: LEFT->LKM, RIGHT->PKM, авто-детект зеркала. -> wink_swap bool."""
    win = "Wink calibration (Q - skip)"
    try:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    except Exception:
        return False
    results = {}
    for eye_label, action in [("LEFT", "LEFT CLICK"), ("RIGHT", "RIGHT CLICK")]:
        expected = eye_label.lower()
        start = time.time()
        last_wink = None
        while time.time() - start < timeout_s:
            remain = max(0.0, timeout_s - (time.time() - start))
            f = None
            try:
                f = cam.read()
            except Exception:
                f = None
            wink = None
            if f is not None:
                try:
                    _, _, dbg = tracker.process(f)
                    wink = dbg.get("wink") if isinstance(dbg, dict) else None
                    if wink in ("left", "right"):
                        last_wink = wink
                except Exception:
                    pass
            canvas = np.zeros((screen_h, screen_w, 3), np.uint8)
            cv2.putText(canvas, f"Wink {eye_label} eye -> {action}", (int(screen_w*0.08), int(screen_h*0.45)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0,255,255), 3)
            cv2.putText(canvas, f"Time left: {remain:.1f}s  (detected: {last_wink or '---'})", (int(screen_w*0.08), int(screen_h*0.55)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
            cv2.putText(canvas, "Q/Esc - skip  |  Wink clearly, hold 0.3s", (int(screen_w*0.08), int(screen_h*0.62)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180,180,180), 2)
            cv2.imshow(win, canvas)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("q"), ord("Q"), 27):
                try:
                    cv2.destroyWindow(win)
                except Exception:
                    pass
                return False
            if wink == expected:
                results[eye_label] = wink
                break
            if wink is not None and wink != expected and last_wink == wink:
                # зафиксировали противоположный глаз — тоже считаем (зеркало)
                results[eye_label] = wink
                break
            time.sleep(0.01)
        else:
            results[eye_label] = last_wink
    try:
        cv2.destroyWindow(win)
    except Exception:
        pass
    left_got = results.get("LEFT")
    right_got = results.get("RIGHT")
    if left_got == "left" and right_got == "right":
        print("Wink: LEFT->LKM RIGHT->PKM (swap=False)")
        return False
    if left_got == "right" and right_got == "left":
        print("Wink: mirrored camera detected -> swap=True (LEFT->PKM RIGHT->LKM swapped to correct)")
        return True
    if left_got is None and right_got is None:
        print("Wink calibration skipped/no wink detected -> swap=False")
        return False
    print(f"Wink ambiguous {results} -> swap=False")
    return False
