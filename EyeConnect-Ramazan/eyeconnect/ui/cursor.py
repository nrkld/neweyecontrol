"""Полноэкранный курсор взгляда: калибровка на весь экран + крестик за взглядом.

Плюс опционально двигает настоящий системный курсор Windows (ctypes),
чтобы было видно точку взгляда поверх любых окон после выхода (Esc сворачивает).
"""
import ctypes
import json
import time

import cv2
import numpy as np

from .. import config as C
from ..gaze.normalize import FEATURE_VERSION, is_saccade
from ..gaze.regressor import load_mapper, select_mapper


# Фаза 1 (hybrid cursor-core): канон курсора — hybrid/win_cursor.py.
# Если hybrid найден рядом (корень Ramazan/), делегируем ему,
# иначе работаем локально как раньше (поведение не меняется).
def _load_hybrid_cursor():
    try:
        from hybrid import win_cursor as _wc
        return _wc
    except ImportError:
        pass
    try:
        import sys as _sys
        from pathlib import Path as _Path
        for _p in _Path(__file__).resolve().parents:
            if (_p / "hybrid" / "__init__.py").exists():
                if str(_p) not in _sys.path:
                    _sys.path.insert(0, str(_p))
                break
        from hybrid import win_cursor as _wc
        return _wc
    except Exception:
        return None


_wc = _load_hybrid_cursor()


def screen_size():
    if _wc is not None:
        try:
            return _wc.screen_size()
        except Exception:
            pass
    # Windows
    try:
        u = ctypes.windll.user32  # type: ignore[attr-defined]
        return int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1))
    except Exception:
        pass
    # Linux: xrandr без GUI-зависимостей
    try:
        import shutil
        import subprocess
        if shutil.which("xrandr"):
            out = subprocess.run(["xrandr"], capture_output=True, text=True, timeout=3).stdout
            import re
            m = re.search(r"current\s+(\d+)\s*x\s*(\d+)", out)
            if m:
                return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    try:
        import tkinter as tk
        r = tk.Tk()
        r.withdraw()
        w, h = int(r.winfo_screenwidth()), int(r.winfo_screenheight())
        r.destroy()
        return w, h
    except Exception:
        return 1920, 1080


def meta_path():
    return C.PROFILE_DIR / "gaze_meta.json"


def meta_eye_w() -> float:
    """Ширина глаза из профиля (0.0 если нет) — для детектора сдвига головы."""
    try:
        meta = json.loads(meta_path().read_text(encoding="utf-8"))
        return float(meta.get("eye_w", 0.0) or 0.0)
    except Exception:
        return 0.0


def _private_chmod(path):
    """Приватные права на профиль (POSIX; на Windows best-effort, не падаем)."""
    try:
        import os
        os.chmod(path, 0o600)
    except Exception:
        pass


def save_profile(reg, W, H, tracker="facemesh", wink_swap=False, calib_eye_w=0.0):
    """Единая точка сохранения профиля + meta (экран + трекер + маппер + wink_swap +
    версия нормализации feat_v + ширина глаза eye_w для детектора сдвига головы)."""
    C.PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    npz = C.PROFILE_DIR / "gaze.npz"
    reg.save(npz)
    _private_chmod(npz)
    meta = json.dumps({"screen_w": int(W), "screen_h": int(H), "tracker": tracker, "mapper": getattr(reg, "kind", "poly"), "wink_swap": bool(wink_swap), "feat_v": int(FEATURE_VERSION), "eye_w": float(calib_eye_w or 0.0)})
    meta_path().write_text(meta, encoding="utf-8")
    _private_chmod(meta_path())
    try:
        import sys as _S
        from pathlib import Path as _P
        for _p in _P(__file__).resolve().parents:
            if (_p / "hybrid" / "profiles.py").exists():
                if str(_p) not in _S.path:
                    _S.path.insert(0, str(_p))
                break
        from hybrid import profiles as _hp
        _hp.ensure_hybrid_dir()
        (_hp.gaze_meta_path()).write_text(meta, encoding="utf-8")
        import os
        import shutil
        src = C.PROFILE_DIR / "gaze.npz"
        dst = _hp.gaze_npz_path()
        if src.exists():
            shutil.copy2(src, dst)
            try: os.chmod(dst, 0o600)
            except Exception: pass
            try: os.chmod(_hp.gaze_meta_path(), 0o600)
            except Exception: pass
    except Exception:
        pass


def fullscreen_calibrate(cam, tracker, filt, tracker_name="facemesh", avg_s=None,
                         grid=None, dwell_s=None, wait=True, margin=None, wink_calibrate=True,
                         saccade_thr=0.25):
    """Калибровка serpentine на весь экран + wink LEFT->LKM / RIGHT->PKM в конце (авто-swap)."""
    from .calibration import grid_points, run_calibration
    W, H = screen_size()
    mgn = float(margin) if margin is not None else C.CALIB_MARGIN
    feats, screens, cinfo = run_calibration(cam, tracker, filt, screen_w=W, screen_h=H,
                                            avg_s=avg_s, grid=grid, dwell_s=dwell_s,
                                            wait=wait, margin=margin, fullscreen=True,
                                            saccade_thr=saccade_thr)
    n_pts = len(grid_points(W, H, n=("auto", C.CALIB_POINTS), margin=mgn, serpentine=True))
    need = max(4, n_pts // 4)
    if len(feats) < need:
        raise RuntimeError(f"Malo tochek ({len(feats)}/{n_pts}, nuzhno {need}): lico teryalos. Syad blizhe (60sm) i povtori.")
    # Тот же выбор маппера, что в eyeconnect.main.cmd_calibrate
    # (до этого здесь был голый poly-fit без RANSAC/RBF/LOO).
    reg, sel = select_mapper(np.array(feats), np.array(screens))
    print(f"Маппер: poly LOO {sel['poly_loo_px']:.1f}px vs rbf LOO {sel['rbf_loo_px']:.1f}px "
          f"-> выбран {sel['chosen']}")
    if sel.get("dropped"):
        nums = ", ".join(f"№{d + 1}" for d in sel["dropped"])
        print(f"RANSAC: выброшены как выбросы (моргания): {nums} — refit без них")
    wink_swap = False
    if wink_calibrate:
        wt = None
        try:
            from ..gaze.wink import WinkTracker
            from .calibration import calibrate_wink
            wt = tracker if isinstance(tracker, WinkTracker) else None
            if wt is None:
                try:
                    wt = WinkTracker(inner=tracker, wink_swap=False)
                except Exception:
                    wt = tracker
            wink_swap = bool(calibrate_wink(cam, wt, W, H))
            if isinstance(tracker, WinkTracker):
                tracker.wink_swap = bool(wink_swap)
        except Exception as e:
            print(f"Wink calibration skipped ({e}) -> swap=False")
            wink_swap = False
        finally:
            # Временный WinkTracker создаёт второй FaceTracker для EAR —
            # закрыть его, но НЕ трогать inner (основной трекер).
            if wt is not None and wt is not tracker:
                try:
                    ear = getattr(wt, "ear_tracker", None)
                    if ear is not None:
                        ear.close()
                except Exception:
                    pass
    save_profile(reg, W, H, tracker_name, wink_swap=wink_swap,
                 calib_eye_w=float(cinfo.get("eye_w", 0.0) or 0.0))
    print(f"Kalibrovka OK: {len(feats)}/{n_pts} tochek, ekran {W}x{H} wink_swap={wink_swap}")
    return reg, W, H


def load_or_calibrate(cam, tracker, filt, force=False, tracker_name="facemesh", avg_s=None,
                      grid=None, dwell_s=None, wait=True, margin=None, saccade_thr=0.25):
    prof = C.PROFILE_DIR / "gaze.npz"
    W, H = screen_size()
    if not force and prof.exists() and meta_path().exists():
        try:
            meta = json.loads(meta_path().read_text(encoding="utf-8"))
            if meta.get("screen_w") == W and meta.get("screen_h") == H and \
                    meta.get("tracker", "facemesh") == tracker_name:
                try:
                    feat_v = int(meta.get("feat_v", 1))
                except Exception:
                    feat_v = 1
                if feat_v != FEATURE_VERSION:
                    print(f"Profil ot staroy normalizatsii (feat_v={feat_v}, "
                          f"nuzhna v{FEATURE_VERSION}) — perekalibrovka")
                else:
                    return load_mapper(prof), W, H
            else:
                print(f"Profil ustarel ({meta} -> {W}x{H}/{tracker_name}), perekalibrovka")
        except Exception as e:
            print(f"Profil bityy ({e}), perekalibrivka")
    return fullscreen_calibrate(cam, tracker, filt, tracker_name, avg_s,
                                grid=grid, dwell_s=dwell_s, wait=wait, margin=margin,
                                saccade_thr=saccade_thr)


def set_sys_cursor(x, y):
    if _wc is not None:
        try:
            return bool(_wc.set_pos(x, y))
        except Exception:
            pass
    try:
        ctypes.windll.user32.SetCursorPos(int(x), int(y))  # type: ignore[attr-defined]
        return True
    except Exception:
        return False


def do_click(x, y, button="left"):
    """Клик: Windows — mouse_event, Linux — без зависимостей молча True/False."""
    if _wc is not None:
        try:
            return bool(_wc.do_click(x, y, button=button))
        except Exception:
            pass
    try:
        u = ctypes.windll.user32  # type: ignore[attr-defined]
        u.SetCursorPos(int(x), int(y))
        if button == "right":
            u.mouse_event(0x0008, 0, 0, 0, 0)  # RIGHTDOWN
            u.mouse_event(0x0010, 0, 0, 0, 0)  # RIGHTUP
        else:
            u.mouse_event(0x0002, 0, 0, 0, 0)  # LEFTDOWN
            u.mouse_event(0x0004, 0, 0, 0, 0)  # LEFTUP
        return True
    except Exception:
        return False


def run_cursor(cam, tracker, filt, reg, W, H, syscursor=True, click=False, click_dwell_ms=1200,
               overlay=True, jump_px=500, wink=True, saccade_thr=0.25, calib_eye_w=0.0):
    """Курсор взглядом.
    overlay=True — старое полноэкранное чёрное окно с крестиком.
    overlay=False — курсор-мышь поверх обычных окон: двигает системный курсор,
      показывает только маленькое окно камеры-статуса (не мешает работать).
    jump_px — если предсказание прыгнуло дальше (моргание/потеря), кадр
      пропускаем: системный курсор не дёргается.
    wink — подмигивания из dbg['wink']: left=ЛКМ, right=ПКМ (авто-dwell-клик
      для этого не нужен; click=... оставлен как опция).
    saccade_thr — порог резки морганий под трекер (saccade_thr_for).
    calib_eye_w — ширина глаза на калибровке (px): детектор сдвига головы
      (0 = выключен)."""
    win = "EyeConnect vzglyad (Q/Esc - vyhod)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    if overlay:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.resizeWindow(win, 640, 400)
    mode = " + dwell-click" if click else ""
    print(f"Kursor sledit za vzglyadom{mode}. Q/Esc — vyhod.")
    img = np.zeros((H, W, 3), np.uint8) if overlay else None  # переиспользуем буфер — не аллоцируем каждый кадр
    sm_x, sm_y = W / 2, H / 2  # сглаженный системный курсор
    has_pos = False  # первое предсказание — без jump-гейта (истории нет)
    jump_streak = 0
    prev_ff = None  # прошлая фича для гейта морганий (фильтр битым кадром не кормим)
    wink_msg, wink_until = "", 0.0  # последний ручной клик для статус-окна
    alpha = 0.45
    dwell_need = max(0.4, click_dwell_ms / 1000.0)
    dwell_radius = 45
    anchor = None
    anchor_t0 = 0.0
    eye_ema = None  # EMA ширины глаза — детектор сдвига головы
    last_shift_warn = 0.0
    try:
        while True:
            f = cam.read()
            if f is None:
                if cv2.waitKey(30) & 0xFF in (ord("q"), ord("Q"), 27):
                    break
                continue
            feat, conf, dbg = tracker.process(f)
            if overlay:
                img.fill(0)
            try:
                conf_v = float(conf)
            except Exception:
                conf_v = float("-inf")
            if feat is None or not conf_v >= C.MP_LOST_CONF:
                filt.reset()
                anchor = None
                prev_ff = None
                has_pos = False
                jump_streak = 0
                if overlay:
                    cv2.putText(img, "Lico ne naydeno — syad pered kameroy",
                                (60, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 165, 255), 3)
                else:
                    cv2.putText(f, "NO FACE", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            else:
                # гейт морганий на фичах: резкий скачок — кадр пропускаем
                # целиком (фильтр не травим, курсор стоит).
                # Опору обновляем: следующий steady-кадр сразу проходит.
                if prev_ff is not None and is_saccade(prev_ff, feat, thr=saccade_thr):
                    prev_ff = np.asarray(feat, dtype=float)
                    if not overlay:
                        cv2.putText(f, "blink?", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                        cv2.imshow(win, f)
                        if cv2.waitKey(30) & 0xFF in (ord("q"), ord("Q"), 27):
                            break
                    else:
                        cv2.imshow(win, img)
                        if cv2.waitKey(30) & 0xFF in (ord("q"), ord("Q"), 27):
                            break
                    continue
                prev_ff = np.asarray(feat, dtype=float)
                try:
                    _ew = float((dbg or {}).get("eye_w", 0.0) or 0.0)
                except Exception:
                    _ew = 0.0
                if _ew > 0:
                    eye_ema = _ew if eye_ema is None else 0.95 * eye_ema + 0.05 * _ew
                    if calib_eye_w > 0:
                        _ratio = abs(eye_ema - calib_eye_w) / calib_eye_w
                        if _ratio > C.HEAD_SHIFT_THR and time.time() - last_shift_warn > 30:
                            last_shift_warn = time.time()
                            print(f"VNIMANIE: golova smestilas (glaz {_ratio:.0%} ot kalibrovki) — "
                                  f"syad kak na kalibrovke (60sm) ili perekalibruy.")
                sm = filt.update(feat)
                gx, gy = reg.predict(sm)
                gx = float(np.clip(gx, 0, W - 1))
                gy = float(np.clip(gy, 0, H - 1))
                if not (np.isfinite(gx) and np.isfinite(gy)):
                    cv2.imshow(win, img if overlay else f)
                    if cv2.waitKey(30) & 0xFF in (ord("q"), ord("Q"), 27):
                        break
                    continue
                # анти-моргание: прыжок дальше jump_px за кадр — не двигаем курсор
                if has_pos:
                    jump = ((gx - sm_x) ** 2 + (gy - sm_y) ** 2) ** 0.5
                    if jump > jump_px:
                        jump_streak += 1
                        if jump_streak >= 3:
                            jump_streak = 0
                            sm_x, sm_y = gx, gy
                        else:
                            if not overlay:
                                cv2.putText(f, "blink?", (10, 30),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                            cv2.imshow(win, img if overlay else f)
                            if cv2.waitKey(30) & 0xFF in (ord("q"), ord("Q"), 27):
                                break
                            continue
                    else:
                        jump_streak = 0
                has_pos = True
                # EMA для системного курсора — убрать дрожь
                sm_x = alpha * gx + (1 - alpha) * sm_x
                sm_y = alpha * gy + (1 - alpha) * sm_y
                if syscursor:
                    set_sys_cursor(sm_x, sm_y)
                # ручные клики подмигиванием (из WinkTracker)
                wink_ev = dbg.get("wink") if wink else None
                if wink_ev in ("left", "right"):
                    ok = do_click(sm_x, sm_y, button=wink_ev)
                    wink_msg = ("LEFT CLICK!" if wink_ev == "left" else "RIGHT CLICK!") \
                        if ok else "click N/A"
                    wink_until = time.time() + 1.0
                if time.time() < wink_until and not overlay:
                    cv2.putText(f, wink_msg, (10, 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                if overlay:
                    # крестик + кольца на весь экран
                    x, y = int(gx), int(gy)
                    cv2.drawMarker(img, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 48, 3)
                    cv2.circle(img, (x, y), 26, (0, 255, 0), 3)
                    cv2.circle(img, (x, y), 6, (0, 0, 255), -1)
                    cv2.putText(img, f"x={x} y={y} fps={cam.fps:.0f}",
                                (60, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
                    if time.time() < wink_until:
                        cv2.putText(img, wink_msg, (60, 130),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                else:
                    # мышь поверх окон: в маленьком окне только статус
                    cv2.putText(f, f"x={int(gx)} y={int(gy)} fps={cam.fps:.0f}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                if click:
                    now = time.time()
                    if anchor is None or ((gx - anchor[0]) ** 2 + (gy - anchor[1]) ** 2) ** 0.5 > dwell_radius:
                        anchor = (gx, gy)
                        anchor_t0 = now
                    prog = min(1.0, (now - anchor_t0) / dwell_need)
                    if overlay:
                        cv2.ellipse(img, (x, y), (40, 40), 0, 0, int(360 * prog), (0, 255, 255), 4)
                        cv2.putText(img, f"click {prog:.0%}",
                                    (x + 50, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                    else:
                        bar = int(200 * prog)
                        cv2.rectangle(f, (10, 40), (10 + bar, 60), (0, 255, 255), -1)
                        cv2.putText(f, f"click {prog:.0%}", (220, 58),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    if prog >= 1.0:
                        ok = do_click(gx, gy)
                        if overlay:
                            cv2.putText(img, "CLICK!" if ok else "click N/A (Linux)",
                                        (x + 50, y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                        else:
                            cv2.putText(f, "CLICK!", (10, 90),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        anchor = None  # анти-даблклик: нужна новая фиксация
            cv2.imshow(win, img if overlay else f)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("q"), ord("Q"), 27):
                break
    finally:
        cv2.destroyWindow(win)
