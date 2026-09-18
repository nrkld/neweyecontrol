"""EyeConnect: preview | calibrate | cursor.

Примеры:
  python -m eyeconnect.main --mode preview
  python -m eyeconnect.main --mode calibrate
  python -m eyeconnect.main --mode cursor --click  (dwell-клик взглядом)
"""
import argparse
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import cv2

from . import config as C
from .eval.metrics import accuracy_precision
from .gaze.capture import Camera
from .gaze.filter import GazeFilter
from .gaze.normalize import saccade_thr_for
from .ui.calibration import run_calibration
from .ui.cursor import load_or_calibrate, meta_eye_w, run_cursor


def profile_path(name="gaze.npz"):
    return C.PROFILE_DIR / name


def _tracker_import_error(name, need, e):
    return RuntimeError(
        f"Трекер '{name}' не загрузился (нужно: {need}). "
        "На Pi/слабых машинах используй --tracker facemesh, "
        "на ноутбуке с GPU — --tracker l2cs. "
        f"Подробности: {e}")


def open_camera(index):
    """Камера с fallback: запрошенная -> 0/1/2 (на большинстве ноутов жива только 0)."""
    tried = []
    for cand in dict.fromkeys((index, 0, 1, 2)):
        try:
            cam = Camera(cand)
            if cand != index:
                print(f"Камера {index} недоступна — использую камеру {cand}")
            return cam
        except Exception as e:
            tried.append(str(cand))
    raise RuntimeError(
        f"Нет доступной камеры (пробовал {', '.join(tried)}). "
        "Проверь подключение / индекс --camera")


def make_tracker(name="l2cs"):
    """Фабрика трекеров: unigaze (ViT-H, самый точный) | l2cs (точный, pitch/yaw) | facemesh (лёгкий 2D)."""
    if name == "unigaze":
        try:
            from .gaze.unigaze_backend import UniGazeTracker
        except ImportError as e:
            raise _tracker_import_error(name, "torch + unigaze", e) from e
        print("Загрузка UniGaze ViT-H (веса ~2.5ГБ + прогрев CUDA)...", flush=True)
        return UniGazeTracker()
    if name == "l2cs":
        try:
            from .gaze.l2cs_backend import L2CSTracker
        except ImportError as e:
            raise _tracker_import_error(name, "torch + l2cs", e) from e
        print("Загрузка L2CS (веса 96МБ + прогрев CUDA)...", flush=True)
        return L2CSTracker()
    from .gaze.facemesh import FaceTracker
    return FaceTracker()


def calib_params(args):
    """Фиксированная калибровка 25 точек на краю."""
    grid = ("auto", C.CALIB_POINTS)
    dwell = float(args.calib_dwell) if args.calib_dwell else None
    avg_s = 1.0 if args.tracker in ("l2cs", "unigaze") else None
    return grid, dwell, avg_s, C.CALIB_POINTS


def cmd_preview(args):
    cam = open_camera(args.camera)
    tr = make_tracker(args.tracker)
    flt = GazeFilter()
    print("Q — выход")
    try:
        while True:
            f = cam.read()
            if f is None:
                continue
            feat, conf, dbg = tr.process(f)
            if feat is not None:
                sm = flt.update(feat)
                if "pitch_deg" in dbg:  # L2CS: углы вместо nx,ny
                    txt = (f"pitch {dbg['pitch_deg']:.1f} yaw {dbg['yaw_deg']:.1f} "
                           f"conf {conf:.2f} fps {cam.fps:.1f}")
                else:
                    txt = f"feat {feat[0]:.2f},{feat[1]:.2f} conf {conf:.2f} fps {cam.fps:.1f}"
                if "ear_l" in dbg:  # открытость глаз для подмигиваний
                    txt += f" ear {dbg['ear_l']:.2f}/{dbg['ear_r']:.2f}"
            else:
                txt = f"no face fps {cam.fps:.1f}"
            cv2.putText(f, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            for k in ("l_iris", "r_iris"):
                if k in dbg:
                    x, y = dbg[k]
                    h0, w0 = f.shape[:2]
                    sx = int(max(0, min(w0 - 1, x)))
                    sy = int(max(0, min(h0 - 1, y)))
                    cv2.circle(f, (sx, sy), 5, (0, 0, 255), -1)
            if "bbox" in dbg:  # L2CS: рамка лица
                x1, y1, x2, y2 = dbg["bbox"]
                cv2.rectangle(f, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.imshow("preview", f)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        try:
            tr.close()
        except Exception:
            pass
        try:
            cam.release()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


def _real_screen_size():
    """Реальный размер экрана (DPI-aware). Fallback — константы конфига."""
    try:
        from .ui.cursor import screen_size
        sw, sh = int(screen_size()[0]), int(screen_size()[1])
        if sw > 0 and sh > 0:
            return sw, sh
    except Exception:
        pass
    return int(C.SCREEN_W_PX), int(C.SCREEN_H_PX)


def cmd_calibrate(args):
    cam = open_camera(args.camera)
    tr = make_tracker(args.tracker)
    flt = GazeFilter()
    grid, dwell, avg_s, n_pts = calib_params(args)
    # Реальный размер экрана (DPI-aware): калибровать надо именно его,
    # иначе профиль ляжет мимо на любом экране кроме 1920x1080.
    sw, sh = _real_screen_size()
    try:
        feats, screens, cinfo = run_calibration(
            cam, tr, flt, screen_w=sw, screen_h=sh, avg_s=avg_s, grid=grid,
            dwell_s=dwell, wait=not args.no_wait, fullscreen=True,
            saccade_thr=saccade_thr_for(args.tracker))
        calib_eye_w = float(cinfo.get("eye_w", 0.0) or 0.0)
        need = max(4, n_pts // 4)
        if len(feats) < need:
            print(f"Мало точек ({len(feats)}/{n_pts}, нужно {need}) — калибровка не сохранена")
            return
        from .gaze.regressor import select_mapper
        reg, sel = select_mapper(feats, screens)
        print(f"Маппер: poly LOO {sel['poly_loo_px']:.1f}px vs rbf LOO {sel['rbf_loo_px']:.1f}px "
              f"-> выбран {sel['chosen']}")
        if sel.get("dropped"):
            nums = ", ".join(f"№{d + 1}" for d in sel["dropped"])
            print(f"RANSAC: выброшены как выбросы (моргания): {nums} — refit без них")
        preds = [reg.predict(f) for f in feats]
        m = accuracy_precision(screens, preds)
        loo = reg.loo_error(feats, screens)
        from .eval.metrics import px_to_deg
        loo_deg = px_to_deg(loo['loo_px']) if loo['n'] else float('nan')
        perr = reg.per_point_errors(feats, screens)
        worst = int(perr.argmax()) if len(perr) else -1
        print(f"train-fit: acc {m['acc_px']:.1f}px / {m['acc_deg']:.2f}° (оптимистично)")
        print(f"LOO-честная: {loo['loo_px']:.1f}px / {loo_deg:.2f}° n={loo['n']} (цель ≤{C.VALID_MAX_DEG:.1f}°)")
        if worst >= 0:
            print(f"Худшая точка: №{worst+1} err {perr[worst]:.1f}px — при повторе смотри ровнее на края")
        if loo_deg <= C.VALID_MAX_DEG:
            print("ВЕРДИКТ: OK — можно работать")
        elif loo_deg <= 3.0:
            print("ВЕРДИКТ: СРЕДНЕ — сядь 60см, ровный свет, перекалибруй края")
        else:
            print("ВЕРДИКТ: ПЛОХО — перекалибруй: свет в лицо, камера на уровне глаз, не двигай головой")
        if not (loo_deg == loo_deg and loo_deg <= 3.0):
            print("Профиль НЕ сохранён (вердикт ПЛОХО) — исправь условия и перекалибруй")
            return
        if getattr(reg, "kind", "poly") == "poly":
            print(f"alpha RidgeCV: {reg.alpha}")
        else:
            print(f"sigma RBF: {reg.sigma:.4f}")
        reg.save(profile_path())
        wink_swap = False
        if not getattr(args, "no_wink", False):
            wt = None
            try:
                from .gaze.wink import WinkTracker
                from .ui.calibration import calibrate_wink
                wt = WinkTracker(inner=tr, wink_swap=False) if not isinstance(tr, WinkTracker) else tr
                wink_swap = bool(calibrate_wink(cam, wt, sw, sh))
                if isinstance(tr, WinkTracker):
                    tr.wink_swap = bool(wink_swap)
            except Exception as e:
                print(f"Wink calibration skipped ({e}) -> swap=False")
            finally:
                # Временный WinkTracker создаёт второй FaceTracker для EAR —
                # закрыть его, но НЕ трогать inner (это наш основной трекер).
                if wt is not None and wt is not tr:
                    try:
                        ear = getattr(wt, "ear_tracker", None)
                        if ear is not None:
                            ear.close()
                    except Exception:
                        pass
        try:
            from .ui.cursor import save_profile
            save_profile(reg, sw, sh, args.tracker, wink_swap=wink_swap,
                         calib_eye_w=calib_eye_w)
        except Exception:
            pass
        print(f"Сохранено: {profile_path()} wink_swap={wink_swap} (+ gaze_samples_*.npz)")
    finally:
        try:
            tr.close()
        except Exception:
            pass
        try:
            cam.release()
        except Exception:
            pass


def cmd_cursor(args):
    cam = open_camera(args.camera)
    tr = make_tracker(args.tracker)
    if not args.no_wink:
        from .gaze.wink import WinkTracker
        tr = WinkTracker(inner=tr)  # левое подмигивание=ЛКМ, правое=ПКМ
    flt = GazeFilter()
    try:
        grid, dwell, avg_s, n_pts = calib_params(args)
        reg, W, H = load_or_calibrate(cam, tr, flt, force=args.recalib,
                                       tracker_name=args.tracker, avg_s=avg_s,
                                       grid=grid, dwell_s=dwell,
                                       wait=not args.no_wait,
                                       saccade_thr=saccade_thr_for(args.tracker))
        run_cursor(cam, tr, flt, reg, W, H, syscursor=not args.no_syscursor,
                   click=args.click, click_dwell_ms=args.click_dwell,
                   overlay=not args.no_overlay, wink=not args.no_wink,
                   saccade_thr=saccade_thr_for(args.tracker),
                   calib_eye_w=meta_eye_w())
    finally:
        tr.close()
        cam.release()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["preview", "calibrate", "cursor"], default="preview")
    ap.add_argument("--camera", type=int, default=C.CAM_INDEX)
    ap.add_argument("--recalib", action="store_true", help="перекалибровать заново")
    ap.add_argument("--no-syscursor", action="store_true", help="не двигать системный курсор")
    ap.add_argument("--click", action="store_true", help="dwell-клик в cursor-режиме (фиксация 1.2с)")
    ap.add_argument("--click-dwell", type=int, default=1200, help="dwell для клика, мс")
    ap.add_argument("--tracker", choices=["unigaze", "l2cs", "facemesh"], default="unigaze",
                    help="трекер взгляда: unigaze (ViT-H, самый точный) | l2cs (точный, torch) | facemesh (лёгкий)")
    ap.add_argument("--no-overlay", action="store_true",
                    help="cursor-режим: без чёрного fullscreen, просто мышь + маленькое окно статуса")
    ap.add_argument("--calib-dwell", type=float, default=None,
                    help="фиксация на точку, сек (дефолт 1.5)")
    ap.add_argument("--no-wait", action="store_true",
                    help="пропустить стартовый экран калибровки (сразу точки)")
    ap.add_argument("--no-wink", action="store_true",
                    help="выключить клики подмигиванием (левое=ЛКМ, правое=ПКМ)")
    args = ap.parse_args()
    {"preview": cmd_preview, "calibrate": cmd_calibrate,
     "cursor": cmd_cursor}[args.mode](args)


if __name__ == "__main__":
    main()
