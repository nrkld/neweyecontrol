"""Гибридный цикл (Фаза 3): provider -> snap -> один set_pos.

Владелец курсора здесь единственный: все движения идут через cursor.set_pos.
Источник — любой провайдер (Gaze/Mouse/Auto). Цели — magnetcursor.TargetCache
при наличии uiautomation, иначе пусто (цикл работает как чистый gaze-курсор).
Оверлей — magnetcursor.Overlay при наличии, иначе заглушка.

Клик подмигиванием — в СНАПНУТОЙ точке (выигрыш точности бесплатно).
Dwell-клик — в Фазе 4 (ClickRouter).
"""

import logging
import math
import threading
import time
from pathlib import Path

from . import profiles as _prof
from . import win_cursor as _wc
from .clicks import ClickRouter
from .config import get_preset
from .providers import AsyncGaze, AutoProvider, MouseProvider
from .snap_core import MagnetSnap

VK_F9 = 0x78
VK_F12 = 0x7B


class _CursorSmoother:
    """Плавный курсор с линейным ускорением как у мыши: PD + accel limit + friction."""
    def __init__(self, kp=20.0, accel=22000.0, max_speed=6000.0, friction=3.2):
        self.kp = kp
        self.accel = accel
        self.max_speed = max_speed
        self.friction = friction
        self.x = None
        self.y = None
        self.vx = 0.0
        self.vy = 0.0
    def reset(self, x, y):
        self.x, self.y = float(x), float(y)
        self.vx = self.vy = 0.0
    def update(self, tx, ty, dt, snapped=False):
        dt = float(max(0.001, min(0.05, dt)))
        if self.x is None:
            self.reset(tx, ty)
            return tx, ty
        dx, dy = float(tx) - self.x, float(ty) - self.y
        dist = math.hypot(dx, dy)
        if dist < 0.7:
            self.vx *= 0.82
            self.vy *= 0.82
            return self.x, self.y
        kp = self.kp * (1.6 if snapped else 1.0)
        accel = self.accel * (1.4 if snapped else 1.0)
        max_speed = self.max_speed * (1.15 if snapped else 1.0)
        dvx, dvy = dx * kp, dy * kp
        speed = math.hypot(dvx, dvy)
        if speed > max_speed:
            s = max_speed / speed
            dvx *= s
            dvy *= s
        ax, ay = dvx - self.vx, dvy - self.vy
        a = math.hypot(ax, ay)
        max_a = accel * dt
        if a > max_a and a > 1e-9:
            ax, ay = ax * max_a / a, ay * max_a / a
        self.vx += ax
        self.vy += ay
        self.vx -= self.vx * self.friction * dt
        self.vy -= self.vy * self.friction * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        return self.x, self.y


class _NullTargets:
    """Заглушка кэша целей: магнит тихо выключен, курсор едет как есть."""

    def __init__(self, interval=0.5, strict=None):
        self.interval = interval
        self.strict = bool(strict) if strict is not None else False
        self.last_ms = 0.0
        self.last_count = 0
        self.last_is_browser = False
        self.last_weblinks = 0
        self.last_fg = 0

    def start(self):
        pass

    def stop(self):
        pass

    def request_refresh(self):
        pass

    def clear(self):
        pass

    def get(self):
        return []


class _NullOverlay:
    def start(self):
        pass

    def stop(self):
        pass

    def set_target(self, key):
        pass

    def set_state(self, on):
        pass

    def set_count(self, n):
        pass

    def poll_action(self):
        return None


def _ensure_repo_dir(repo_dir, package):
    """Добавить корень соседнего репо на sys.path (ищем repo_dir/package/__init__.py вверх)."""
    try:
        import sys

        for p in Path(__file__).resolve().parents:
            if (p / repo_dir / package / "__init__.py").exists():
                root = str(p / repo_dir)
                if root not in sys.path:
                    sys.path.insert(0, root)
                # сам корень тоже (на случай плоской раскладки)
                if str(p) not in sys.path:
                    sys.path.insert(0, str(p))
                return True
    except Exception:
        pass
    return False


def load_targets(interval=0.5, strict=None):
    """(cache, foreground_hwnd_fn): настоящее UIA или заглушки."""
    try:
        _ensure_repo_dir("magnetcursor", "magnetcursor")
        from magnetcursor.targets import TargetCache, foreground_hwnd

        return TargetCache(interval=interval, strict=strict), foreground_hwnd
    except Exception:
        return _NullTargets(interval=interval, strict=strict), lambda: 0


def load_overlay():
    """Оверлей magnetcursor или заглушка (как service.main)."""
    try:
        _ensure_repo_dir("magnetcursor", "magnetcursor")
        from magnetcursor.overlay import NullOverlay, Overlay

        try:
            ov = Overlay()
            ov.start()
            return ov
        except Exception:
            return NullOverlay()
    except Exception:
        return _NullOverlay()


def pick_compute_device():
    """Явный выбор дискретной GPU: первая не-интегрированная cuda-карта.
    -> ("cuda:N"|"cpu", имя устройства). Встроенные (Intel/Radeon/UHD) пропускаем."""
    try:
        import torch

        n = torch.cuda.device_count()
        if n <= 0:
            return "cpu", "cuda-устройств нет"
        names = []
        for i in range(n):
            try:
                names.append(torch.cuda.get_device_name(i))
            except Exception:
                names.append(f"cuda:{i}")

        def _integrated(nm):
            nm = nm.lower()
            return any(
                k in nm
                for k in (
                    "intel",
                    "uhd",
                    "iris",
                    "radeon",
                    "vega",
                    "apple",
                    "integrated",
                )
            )

        order = sorted(range(n), key=lambda i: (_integrated(names[i]), i))
        return f"cuda:{order[0]}", names[order[0]]
    except Exception as e:
        return "cpu", f"torch/cuda недоступны ({e})"


def needs_calibration(tracker="unigaze", home=None):
    """Нужна ли калибровка: нет профиля или он от другого экрана/трекера/нормализации.
    -> причина строкой или None (профиль годится). home — для тестов."""
    if _prof.resolve_gaze_npz(home=home) is None:
        return "нет профиля"
    try:
        import json

        W, H = _wc.screen_size()
        m = _prof.resolve_gaze_meta(home=home)
        if m is None:
            return "нет метаданных"
        meta = json.loads(m.read_text(encoding="utf-8"))
    except Exception as e:
        return f"битые метаданные ({e})"
    if not isinstance(meta, dict):
        return "битые метаданные (не словарь)"
    if meta.get("screen_w") != W or meta.get("screen_h") != H:
        return f"профиль {meta.get('screen_w')}x{meta.get('screen_h')}, экран {W}x{H}"
    if meta.get("tracker", "facemesh") != tracker:
        return f"профиль от {meta.get('tracker')}, нужен {tracker}"
    try:
        from eyeconnect.gaze.normalize import FEATURE_VERSION
    except Exception:
        return None  # eyeconnect рядом нет — версию не проверяем
    try:
        feat_v = int(meta.get("feat_v", 1))
    except Exception:
        feat_v = 1
    if feat_v != int(FEATURE_VERSION):
        return (f"профиль от нормализации v{feat_v}, нужна v{FEATURE_VERSION} "
                "(перекалибруй: --recalib)")
    return None


def build_gaze_provider(tracker="unigaze", camera=0, no_wink=False, recalibrate=False):
    """Настоящий GazeProvider из eyeconnect (камера + калибровка/профиль).

    recalibrate=True -> fullscreen-калибровка (25 точек на краю на весь
    экран, края/углы включены) при каждом старте; отмена (Esc) или провал ->
    откат на сохранённый профиль. Профиля нет вообще -> RuntimeError с подсказкой.
    Возвращает (provider, close).
    """
    _ensure_repo_dir("EyeConnect-Ramazan", "eyeconnect")
    from eyeconnect import config as C  # noqa
    from eyeconnect.gaze.capture import Camera
    from eyeconnect.main import make_tracker
    from eyeconnect.gaze.filter import GazeFilter
    from eyeconnect.gaze.regressor import load_mapper

    W, H = _wc.screen_size()
    print(f"Экран: {W}x{H}")
    device, gpu_name = pick_compute_device()
    print(f"GPU-анализ: {gpu_name} [{device}]")
    if device.startswith("cuda"):
        try:
            import os

            os.environ.setdefault("CUDA_VISIBLE_DEVICES", device.split(":")[1])
        except Exception:
            pass
    cam = tr = None

    def close():
        nonlocal cam, tr
        tracker_resource, camera_resource = tr, cam
        tr = cam = None
        try:
            if tracker_resource is not None:
                tracker_resource.close()
        except Exception:
            logging.getLogger(__name__).exception("Tracker cleanup failed")
        finally:
            try:
                if camera_resource is not None:
                    camera_resource.release()
            except Exception:
                logging.getLogger(__name__).exception("Camera cleanup failed")

    try:
        try:
            cam = Camera(camera)
        except Exception as e0:
            # Запрошенной камеры нет (на этом ноуте жива только 0) — fallback 0/1/2.
            cam = None
            last_err = e0
            for alt in (0, 1, 2):
                if alt == camera:
                    continue
                try:
                    cam = Camera(alt)
                    print(f"Камера {camera} недоступна ({e0}) — использую камеру {alt}")
                    camera = alt
                    break
                except Exception as e1:
                    last_err = e1
            if cam is None:
                raise RuntimeError(f"Нет доступной камеры (пробовал {camera}/0/1/2): {last_err}")
        print(f"Загрузка трекера '{tracker}' — окно калибровки появится после прогрева "
              "(~1-2 мин для unigaze, не закрывай консоль)...", flush=True)
        # Heartbeat: загрузка модели + первые инференсы молчат минутами —
        # показываем, что живы, каждые 15с. Daemon-поток, гасим в finally.
        _hb_stop = threading.Event()
        _hb_t0 = time.monotonic()

        def _hb():
            while not _hb_stop.wait(15.0):
                try:
                    _dt = int(time.monotonic() - _hb_t0)
                    print(f"...трекер ещё грузится ({_dt}с, первый запуск долгий) — жди...",
                          flush=True)
                except Exception:
                    pass

        threading.Thread(target=_hb, daemon=True).start()
        try:
            tr = make_tracker(tracker)
            if not no_wink:
                from eyeconnect.gaze.wink import WinkTracker
                wink_swap_init = False
                try:
                    import json
                    mp = _prof.resolve_gaze_meta()
                    if mp is not None:
                        meta0 = json.loads(mp.read_text(encoding="utf-8"))
                        wink_swap_init = bool(meta0.get("wink_swap", False))
                except Exception:
                    wink_swap_init = False
                tr = WinkTracker(inner=tr, wink_swap=wink_swap_init)
            try:
                for _ in range(3):
                    f = cam.read()
                    if f is None:
                        break
                    tr.process(f)
                print("Прогрев детектора: OK")
            except Exception:
                pass
        finally:
            _hb_stop.set()
        filt = GazeFilter()
        reg = None
        if recalibrate:
            from eyeconnect.ui.cursor import fullscreen_calibrate

            avg_s = 1.0 if tracker in ("l2cs", "unigaze") else None
            print(
                "Калибровка: 25 точек на краю (углы на 0,0) на весь экран (~40с, 0.1с/кадр). "
                "Сядь 60см, смотри на красную точку. ПРОБЕЛ — начать, Esc — отмена."
            )
            try:
                reg, W, H = fullscreen_calibrate(
                    cam,
                    tr,
                    filt,
                    tracker,
                    avg_s,
                    grid=("auto", 25),
                    dwell_s=None,
                    wait=True,
                )
                try:
                    import json
                    import shutil
                    legacy_meta = C.PROFILE_DIR / "gaze_meta.json"
                    if legacy_meta.exists():
                        _prof.ensure_hybrid_dir()
                        hybrid_meta = _prof.gaze_meta_path()
                        if not hybrid_meta.exists() or hybrid_meta.read_text(encoding="utf-8") != legacy_meta.read_text(encoding="utf-8"):
                            shutil.copy2(legacy_meta, hybrid_meta)
                            try:
                                import os
                                os.chmod(hybrid_meta, 0o600)
                            except Exception:
                                pass
                except Exception:
                    pass
            except RuntimeError as e:
                print(f"Калибровка не удалась ({e}) — пробую сохранённый профиль")
                reg = None
        if reg is None:
            prof_npz = _prof.resolve_gaze_npz()
            if prof_npz is None:
                raise RuntimeError(
                    "Нет профиля gaze.npz — сначала калибровка:\n"
                    "  python -m eyeconnect.main --mode calibrate  (из EyeConnect-Ramazan/)"
                )
        calib_eye_w = 0.0
        saccade_thr = 0.25
        try:
            from eyeconnect.gaze.normalize import FEATURE_VERSION, saccade_thr_for
            saccade_thr = float(saccade_thr_for(tracker))
        except Exception:
            FEATURE_VERSION = 2
        try:
            import json
            meta_p = _prof.resolve_gaze_meta()
            if meta_p is not None:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if meta.get("screen_w") != W or meta.get("screen_h") != H:
                    print(
                        f"Профиль от экрана {meta.get('screen_w')}x{meta.get('screen_h')}, "
                        f"сейчас {W}x{H} — точность упадёт, перекалибруйте."
                    )
                if meta.get("tracker", "facemesh") != tracker:
                    print(
                        f"Профиль от трекера {meta.get('tracker')}, сейчас {tracker} — "
                        f"маппинг не совпадёт, перекалибруйте."
                    )
                if not no_wink and hasattr(tr, "wink_swap"):
                    try:
                        tr.wink_swap = bool(meta.get("wink_swap", False))
                        if meta.get("wink_swap"):
                            print("Wink swap ON (камера зеркалит) — LEFT↔RIGHT инвертированы")
                    except Exception:
                        pass
                try:
                    calib_eye_w = float(meta.get("eye_w", 0.0) or 0.0)
                except Exception:
                    calib_eye_w = 0.0
                try:
                    _fv = int(meta.get("feat_v", 1))
                except Exception:
                    _fv = 1
                if _fv != int(FEATURE_VERSION):
                    print(f"Профиль от нормализации v{_fv}, нужна v{FEATURE_VERSION} — "
                          f"маппинг не совпадёт, перекалибруйте.")
        except Exception:
            pass
        from .providers import GazeProvider

        if reg is None:
            reg = load_mapper(prof_npz)
        return GazeProvider(cam, tr, GazeFilter(), reg, W, H,
                            saccade_thr=saccade_thr,
                            calib_eye_w=calib_eye_w), close
    except BaseException:
        close()
        raise


def build_provider(
    source="auto", tracker="unigaze", camera=0, no_wink=False, recalibrate=False
):
    """(provider, close) под source: mouse|gaze|auto."""
    if source == "mouse":
        return MouseProvider(), lambda: None
    gaze, close_gaze = build_gaze_provider(tracker, camera, no_wink, recalibrate)
    closed = False
    close_lock = threading.Lock()

    def close_once():
        nonlocal closed
        with close_lock:
            if closed:
                return
            closed = True
            try:
                close_gaze()
            except Exception:
                logging.getLogger(__name__).exception("Gaze cleanup failed")

    ag = None

    def close():
        try:
            stopped = ag.stop()
        except Exception:
            logging.getLogger(__name__).exception(
                "Gaze stop failed; cleanup deferred to worker"
            )
            return
        if stopped:
            # Also covers start() failing before a worker was launched.
            close_once()
        else:
            logging.getLogger(__name__).warning(
                "Gaze stop timed out; cleanup deferred to worker"
            )

    try:
        ag = AsyncGaze(gaze, on_stop=close_once)
        print("Прогрев потока инференса (первые кадры медленные, ~1 мин)...")
        ag.start(warmup_polls=3)
        print("Поток инференса готов.")
        if source == "gaze":
            return ag, close
        return AutoProvider(ag, MouseProvider()), close
    except BaseException:
        if ag is None:
            close_once()
        else:
            close()
        raise


def run_loop(
    provider,
    source="auto",
    magnet=True,
    wink_click=True,
    strict=None,
    dwell_click=False,
    dwell_s=1.2,
    dwell_radius=45.0,
    targets=None,
    overlay=None,
    cursor=None,
    capture=None,
    release=None,
    flick=None,
    cooldown=None,
    away_frames=None,
    interval=1 / 120,
    max_iters=None,
    max_seconds=None,
    time_fn=None,
    sleep_fn=None,
    on_frame=None,
    smooth=True,
):
    """Главный цикл. cursor/targets/overlay инжектятся (тесты подсовывают фейки). smooth=True — плавный как мышью."""
    cur = cursor if cursor is not None else _wc
    tfn = time_fn or time.time
    sfn = sleep_fn or time.sleep
    preset_m = get_preset("mouse")
    preset_g = get_preset("gaze")
    base = preset_m if source == "mouse" else preset_g
    cap = capture if capture is not None else base["capture"]
    rel = release if release is not None else base["release"]
    cool = cooldown if cooldown is not None else base["cooldown"]
    snap_m = MagnetSnap(
        capture if capture is not None else preset_m["capture"],
        release if release is not None else preset_m["release"],
        flick if flick is not None else preset_m["flick"],
        away_frames if away_frames is not None else preset_m["away_frames"],
    )
    snap_g = MagnetSnap(
        capture if capture is not None else preset_g["capture"],
        release if release is not None else preset_g["release"],
        flick if flick is not None else preset_g["flick"],
        away_frames if away_frames is not None else preset_g["away_frames"],
    )
    snaps = (snap_m, snap_g)
    router = ClickRouter(
        dwell_s, dwell_radius, dwell_on=dwell_click, wink_on=wink_click, time_fn=tfn
    )

    own_cache = targets is None
    cache, fg_fn = (
        (targets, lambda: 0) if targets is not None else load_targets(strict=strict)
    )
    if targets is not None and not isinstance(targets, (list, tuple)):
        try:
            if not hasattr(targets, "last_fg"):
                cache.last_fg = 0
        except Exception:
            pass
    ov = overlay if overlay is not None else load_overlay()

    def note(x, y):
        fn = getattr(provider, "note_output", None)
        if callable(fn):
            try:
                fn(x, y)
            except Exception:
                pass

    def _fire(sample, snapped, out):
        """Решение роутера + физический клик (координаты — снапнутая точка)."""
        ev = router.update(sample, snapped, out[0], out[1])
        if ev is None or not getattr(cur, "IS_WIN", True):
            return None
        do_click = getattr(cur, "do_click", None)
        if not callable(do_click):
            return None
        ok = do_click(ev.x, ev.y, button="right" if ev.kind == "right" else "left")
        if ok is False:
            raise RuntimeError("Cursor click failed")
        label = {
            "right": "RIGHT CLICK!",
            "left": "LEFT CLICK!",
            "dwell": "DWELL CLICK!",
        }.get(ev.kind, "CLICK!")
        print(label if ok else "click N/A")
        return ev

    def _clear_shown():
        nonlocal shown
        shown = None
        try:
            ov.set_target(None)
        except Exception:
            pass

    def crash_log(ex):
        try:
            import traceback

            try:
                _prof.ensure_hybrid_dir()
            except Exception:
                pass
            lp = _prof.crash_log_path()
            try:
                if lp.exists() and lp.stat().st_size > 1000000:
                    lp.write_text("", encoding="utf-8")
            except Exception:
                pass
            with open(lp, "a", encoding="utf-8") as f:
                f.write(time.strftime("[%Y-%m-%d %H:%M:%S] ") + repr(ex) + "\n")
                traceback.print_exc(file=f)
        except Exception:
            pass

    try:
        try:
            cache.start()
        except Exception:
            pass
        try:
            ov.set_state(True)
        except Exception:
            pass
        try:
            fn = getattr(cur, "ensure_dpi_aware", None)
            if callable(fn):
                fn()
        except Exception:
            pass
        on = True
        last_key = 0.0
        shown = None
        hinted_browser = False
        next_hint_check = 0.0
        next_count_push = 0.0
        try:
            last_out = cur.get_pos()
        except Exception:
            last_out = (0.0, 0.0)
        cooldown_until = 0.0
        iters = 0
        t_start = tfn()
        deadline = None if max_seconds is None else t_start + max_seconds
        gaze_smoother = _CursorSmoother()
        try:
            gaze_smoother.reset(*last_out)
        except Exception:
            gaze_smoother.reset(last_out[0], last_out[1])
        prev_time = t_start
        print(
            f"Hybrid ON (source={source} magnet={'on' if magnet else 'off'}; "
            f"F9 toggle, F12 quit). capture={cap} release={rel}"
        )
        while True:
            if max_iters is not None and iters >= max_iters:
                break
            if deadline is not None and tfn() >= deadline:
                break
            iters += 1
            try:
                now = tfn()
                dt = max(0.001, min(0.05, now - prev_time))
                prev_time = now
                if cur.pressed(VK_F12):
                    break
                try:
                    action = ov.poll_action()
                except Exception:
                    action = None
                if action == "quit":
                    break
                if (cur.pressed(VK_F9) or action == "toggle") and now - last_key > 0.4:
                    on = not on
                    for s in snaps:
                        s.reset()
                    router.reset()
                    try:
                        ov.set_target(None)
                        ov.set_state(on)
                    except Exception:
                        pass
                    shown = None
                    print("Magnet", "ON" if on else "OFF")
                    last_key = now
                    last_out = cur.get_pos()
                    try:
                        gaze_smoother.reset(*last_out)
                    except Exception:
                        pass
                if not on:
                    last_out = cur.get_pos()
                    try:
                        gaze_smoother.reset(*last_out)
                    except Exception:
                        pass
                    note(*last_out)
                    router.note_invalid()
                    sfn(interval)
                    continue
                sample = provider.poll()
                if not sample.valid:
                    ax, ay = cur.get_pos()
                    note(ax, ay)
                    router.note_invalid()
                    sfn(interval)
                    continue
                ix, iy = sample.x, sample.y
                try:
                    fg = fg_fn()
                except Exception:
                    fg = 0
                if fg and fg != getattr(cache, "last_fg", 0):
                    for s in snaps:
                        s.reset()
                    try:
                        cache.clear()
                        cache.request_refresh()
                        ov.set_target(None)
                    except Exception:
                        pass
                    shown = None
                    try:
                        last_out = cur.get_pos()
                        gaze_smoother.reset(*last_out)
                    except Exception:
                        last_out = (ix, iy)
                        try:
                            gaze_smoother.reset(*last_out)
                        except Exception:
                            pass
                if now >= next_count_push:
                    next_count_push = now + 1.0
                    try:
                        ov.set_count(getattr(cache, "last_count", 0))
                    except Exception:
                        pass
                if now >= next_hint_check:
                    next_hint_check = now + 5.0
                    if (
                        not hinted_browser
                        and getattr(cache, "last_is_browser", False)
                        and getattr(cache, "last_weblinks", 0) <= 1
                    ):
                        hinted_browser = True
                        print(
                            "BROWSER: страница не видна (нет ссылок). "
                            "Chrome/Edge — с флагом --force-renderer-accessibility, "
                            "Firefox работает сразу."
                        )
                tgts = []
                if magnet and on:
                    try:
                        tgts = (
                            list(cache)
                            if isinstance(cache, (list, tuple))
                            else list(cache.get())
                        )
                    except Exception:
                        tgts = []
                if shown is not None and not any(
                    (t.left, t.top, t.right, t.bottom) == shown for t in tgts
                ):
                    _clear_shown()
                sn = snap_m if sample.src == "mouse" else snap_g
                if now < cooldown_until:
                    # пауза после вырывания — не трогаем; якорь = факт (как last_set)
                    ax, ay = cur.get_pos()
                    last_out = (ax, ay)
                    note(*last_out)
                    router.note_invalid()
                else:
                    if sample.src == "mouse":
                        ax, ay = cur.get_pos()
                        user_moved = math.hypot(ax - last_out[0], ay - last_out[1])
                        if sn.current is not None and sn.note_movement(
                            ax, ay, user_moved
                        ):
                            for s in snaps:
                                s.reset()
                            cooldown_until = now + cool
                            try:
                                ov.set_target(None)
                            except Exception:
                                pass
                            shown = None
                            print("отпустил — вырвались, пауза")
                            last_out = (ax, ay)
                            try:
                                gaze_smoother.reset(*last_out)
                            except Exception:
                                pass
                            note(*last_out)
                        else:
                            sx, sy, t, snapped = sn.update(ax, ay, tgts)
                            out = (sx, sy) if snapped else (ax, ay)
                            if (
                                math.hypot(out[0] - last_out[0], out[1] - last_out[1])
                                > 1
                            ):
                                # Строго: ОС не подтвердила движение — гасить цикл
                                # с краш-логом (иначе курсор «едет», а система стоит).
                                # Исключения set_pos не глотаем: уходят в общий
                                # handler ниже (reset + лог + raise).
                                ok = cur.set_pos(out[0], out[1])
                                if ok is False:
                                    raise RuntimeError(
                                        f"Cursor move failed at {out[0]:.1f},{out[1]:.1f}")
                            last_out = out
                            note(*last_out)
                            key = (t.left, t.top, t.right, t.bottom) if t else None
                            if key != shown:
                                shown = key
                                try:
                                    ov.set_target(key)
                                except Exception:
                                    pass
                                if t:
                                    print(
                                        f"snap: {t.name[:40]} ({int(out[0])},{int(out[1])})"
                                    )
                            if _fire(sample, snapped, out) is not None:
                                for s in snaps:
                                    s.reset()
                                _clear_shown()
                    else:  # gaze: плавный как мышью (линейное ускорение + friction) или телепорт для тестов
                        sx, sy, t, snapped = sn.update(ix, iy, tgts)
                        desired = (sx, sy) if snapped else (ix, iy)
                        if smooth:
                            if not (math.isfinite(desired[0]) and math.isfinite(desired[1])):
                                gaze_smoother.reset(*last_out)
                                note(*last_out)
                                sfn(interval)
                                continue
                            gx, gy = gaze_smoother.update(desired[0], desired[1], dt, snapped=snapped)
                            if not (math.isfinite(gx) and math.isfinite(gy)):
                                gaze_smoother.reset(*last_out)
                                note(*last_out)
                                sfn(interval)
                                continue
                            out = (gx, gy)
                            thr = 0.5
                        else:
                            out = desired
                            thr = 1.0
                        if math.hypot(out[0] - last_out[0], out[1] - last_out[1]) > thr:
                            ok = cur.set_pos(out[0], out[1])
                            if ok is False:
                                raise RuntimeError(
                                    f"Cursor move failed at {out[0]:.1f},{out[1]:.1f}")
                        last_out = out
                        note(*last_out)
                        key = (t.left, t.top, t.right, t.bottom) if t else None
                        if key != shown:
                            shown = key
                            try:
                                ov.set_target(key)
                            except Exception:
                                pass
                            if t:
                                print(
                                    f"snap: {t.name[:40]} ({int(out[0])},{int(out[1])})"
                                )
                        if _fire(sample, snapped, out) is not None:
                            for s in snaps:
                                s.reset()
                            _clear_shown()
                if on_frame is not None:
                    try:
                        on_frame(sample, last_out)
                    except Exception:
                        pass
                sfn(interval)
            except Exception as ex:
                logging.getLogger(__name__).exception(
                    "Hybrid loop failed; terminating safely"
                )
                crash_log(ex)
                for s in snaps:
                    s.reset()
                router.reset()
                _clear_shown()
                try:
                    ov.set_state(False)
                except Exception:
                    pass
                raise
    finally:
        for fin in (getattr(ov, "stop", None), cache.stop if own_cache else None):
            try:
                if callable(fin):
                    fin()
            except Exception:
                pass
        try:
            print(
                "targets_last:",
                getattr(cache, "last_count", 0),
                f"{getattr(cache, 'last_ms', 0.0):.0f}ms",
            )
        except Exception:
            pass
        try:
            el = max(tfn() - t_start, 1e-6)
            print(f"цикл: {iters} кадров, {iters / el:.1f} Гц")
            st = getattr(provider, "stats", None)
            if callable(st):
                d = st() or {}
                if d.get("polls"):
                    print(
                        f"gaze-инференс: {d['polls']} кадров, "
                        f"{d.get('hz', 0.0):.1f} Гц, "
                        f"кадр {d.get('last_ms', 0.0):.0f}мс, "
                        f"ошибок {d.get('errors', 0)}, поток жив={d.get('alive')}"
                    )
        except Exception:
            pass
        print("Выход.")
