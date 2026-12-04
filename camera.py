"""웹캠 열기: 최고 FPS 모드 자동 선택 + 모션블러를 줄이는 짧은 노출 + 밝기 자동 보정.

- 처음 실행 때 config.CAM_MODES 의 (가로, 세로, fps) 조합을 하나씩 열어 '실제로 나오는' fps를 재고,
  가장 빠른 모드(동률이면 해상도 큰 쪽)를 고른다. 결과는 calib/camera.json 에 저장되어 다음부터는 바로 사용.
  다시 재려면 --probe-cam 옵션 또는 config.CAM_REPROBE = True.
- 노출(config.CAM_EXPOSURE)
    None (기본)  : 카메라 자동 노출. 실행 중 [ 를 누르면 그때부터 수동으로 한 단계씩 짧게, 0 = 자동 복귀
    "auto_short" : fps에 맞는 가장 짧은 쪽 노출로 수동 고정 (60fps -> -7 ≈ 1/128초) 후,
                   화면이 어두우면 게인(감도)을 올리고, 그래도 어두우면 노출을 한 단계씩 늘린다.
    숫자         : 그 값으로 고정 (DirectShow 단위 = log2(초), -6 ≈ 1/64초, -7 ≈ 1/128초, -8 ≈ 1/256초)
- 실행 중 키:  [ / ] 노출 짧게/길게,  0 자동 노출로 복귀,  - / = 게인 내리기/올리기 (이번 실행에만 적용)
- 별도 스레드가 계속 최신 프레임을 받아둬서, 처리(MediaPipe)가 느려도 밀린 옛날 프레임을 쓰지 않는다.

단독 실행 (모드 측정 + 미리보기):
    python camera.py            # 저장된 설정 사용 (없으면 측정)
    python camera.py --probe    # 다시 측정
"""
import json
import math
import os
import threading
import time

import cv2
import numpy as np

import config

CAM_JSON = os.path.join(config.ROOT, "calib", "camera.json")
IS_WIN = os.name == "nt"


def _load():
    if os.path.exists(CAM_JSON):
        try:
            with open(CAM_JSON, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
    return {}


def _save(d):
    os.makedirs(os.path.dirname(CAM_JSON), exist_ok=True)
    with open(CAM_JSON, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)


def _open_raw(index):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if IS_WIN else cv2.VideoCapture(index)
    return cap


def _apply_mode(cap, w, h, fps):
    if config.CAM_FOURCC:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*config.CAM_FOURCC))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def _measure_fps(cap, n=24, warmup=6):
    for _ in range(warmup):
        if not cap.read()[0]:
            return 0.0, None
    t0, frame = time.perf_counter(), None
    for _ in range(n):
        ok, frame = cap.read()
        if not ok:
            return 0.0, None
    return n / (time.perf_counter() - t0), frame


def _short_exposure_for(fps):
    """프레임 시간보다 한 단계 짧은 노출 (DirectShow log2 초 단위)"""
    return math.floor(math.log2(1.0 / max(fps, 1.0))) - 1


def _max_exposure_for(fps):
    return math.floor(math.log2(1.0 / max(fps, 1.0)))


def _set_manual_exposure(cap, value):
    if IS_WIN:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)      # DirectShow: 0.25 = 수동, 0.75 = 자동
    else:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)         # V4L2: 1 = 수동
    cap.set(cv2.CAP_PROP_EXPOSURE, value)


def _set_auto_exposure(cap):
    """웹캠은 수동 노출 설정이 프로그램을 꺼도 남아 있는 경우가 많아서, 자동으로 쓸 때도 명시적으로 되돌린다."""
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75 if IS_WIN else 3)


def _signature():
    """측정 결과가 유효한 조건 (노출 설정/후보 모드가 바뀌면 다시 측정)"""
    return f"{config.CAM_EXPOSURE}|{config.CAM_FOURCC}|{list(map(list, config.CAM_MODES))}"


class Camera:
    """cv2.VideoCapture 대신 쓰는 래퍼. read() / isOpened() / get() / set() / release() 지원."""

    def __init__(self, index, probe=False):
        self.index = index
        self.store = _load()
        self.key = f"cam{index}"
        saved = self.store.get(self.key, {})
        self.exposure = None
        self.gain = None
        self.soft_gain = 1.0
        self.mode = None
        self.cap = None

        manual_exp = config.CAM_EXPOSURE not in (None, "auto_short")
        if config.CAM_AUTO_MODE and (probe or config.CAM_REPROBE or "mode" not in saved
                                     or saved.get("sig") != _signature()):
            self.mode = self._probe()
            saved = {"mode": self.mode, "sig": _signature()}
        elif config.CAM_AUTO_MODE:
            self.mode = saved["mode"]
        else:
            self.mode = [config.CAM_WIDTH, config.CAM_HEIGHT, config.CAM_FPS, None]
        self.cap = _open_raw(index)
        _apply_mode(self.cap, *self.mode[:3])
        if not self.cap.isOpened():
            raise RuntimeError(f"카메라 열기 실패: {index}")

        fps = self.mode[3] or self.mode[2]
        if config.CAM_EXPOSURE == "auto_short":
            self.set_exposure(_short_exposure_for(fps))
            self._auto_brightness(fps)
        elif manual_exp:
            self.set_exposure(config.CAM_EXPOSURE)
        else:
            _set_auto_exposure(self.cap)
        self.store[self.key] = {"mode": self.mode, "sig": saved.get("sig", _signature())}
        _save(self.store)

        w, h = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[camera] {w}x{h}  요청 {self.mode[2]}fps / 측정 {fps:.0f}fps  "
              f"노출 {self.exposure if self.exposure is not None else 'auto'}  "
              f"게인 {self.gain if self.gain is not None else '-'}  (설정 저장: calib/camera.json)")

        # 최신 프레임 스레드
        self.set_lock = threading.Lock()      # 설정 변경과 cap.read 가 겹치지 않게 (짧게만 잡힘)
        self.cv = threading.Condition()       # 최신 프레임 공유용
        self.frame, self.seq, self.read_seq, self.ok = None, 0, 0, True
        self.running = config.CAM_THREADED
        if self.running:
            threading.Thread(target=self._grab_loop, daemon=True).start()

    # ---------- 모드 측정 ----------
    def _probe(self):
        print("[camera] 지원 모드 측정 중 (처음 한 번, 10초 정도)...")
        results = []
        for w, h, fps in config.CAM_MODES:
            cap = _open_raw(self.index)
            if not cap.isOpened():
                cap.release()
                continue
            _apply_mode(cap, w, h, fps)
            # 자동노출이면 어두운 방에서 노출이 길어져 fps가 깎이므로 측정도 짧은 노출로
            if config.CAM_EXPOSURE is not None:
                exp = _short_exposure_for(fps) if config.CAM_EXPOSURE == "auto_short" \
                    else config.CAM_EXPOSURE
                _set_manual_exposure(cap, exp)
            else:
                _set_auto_exposure(cap)
            aw, ah = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            real, frame = _measure_fps(cap)
            cap.release()
            if frame is not None:
                aw, ah = frame.shape[1], frame.shape[0]
            print(f"   {w}x{h}@{fps:<3d} -> 실제 {aw}x{ah}  {real:5.1f} fps")
            if frame is not None and aw >= config.CAM_MIN_WIDTH:
                results.append((round(real / 5) * 5, aw * ah, [w, h, fps, round(real, 1)]))
        if not results:
            print("[camera] 측정 실패 -> config 기본값 사용")
            return [config.CAM_WIDTH, config.CAM_HEIGHT, config.CAM_FPS, None]
        best = max(results, key=lambda r: (r[0], r[1]))[2]
        print(f"[camera] 선택: {best[0]}x{best[1]} @ {best[3]} fps")
        return best

    # ---------- 노출 / 게인 ----------
    def set_exposure(self, value):
        _set_manual_exposure(self.cap, value)
        self.exposure = value

    def set_gain(self, value):
        self.cap.set(cv2.CAP_PROP_GAIN, value)
        got = self.cap.get(cv2.CAP_PROP_GAIN)
        self.gain = got if got != -1 else None
        return self.gain

    def _brightness(self, n=4):
        vals = []
        for _ in range(n):
            ok, f = self.cap.read()
            if ok:
                vals.append(float(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()))
        return np.mean(vals) if vals else 255.0

    def _auto_brightness(self, fps):
        """어두우면 게인부터 올리고(블러 없음, 노이즈 약간), 그래도 어두우면 노출을 한 단계씩 늘린다."""
        target = config.CAM_TARGET_BRIGHTNESS
        for _ in range(4):                     # 설정 반영 대기
            self.cap.read()
        b = self._brightness()
        g0 = self.cap.get(cv2.CAP_PROP_GAIN)
        if g0 != -1:
            self.gain = g0
            g = g0
            for _ in range(12):
                if b >= target:
                    break
                g = g + max(8.0, g * 0.25)
                if self.set_gain(g) is None or self.gain < g - 1:   # 드라이버 최대치
                    break
                b = self._brightness()
        while b < target * 0.8 and self.exposure < _max_exposure_for(fps):
            self.set_exposure(self.exposure + 1)
            b = self._brightness()
        if b < target * 0.8:
            print(f"[camera] 아직 어두움 (밝기 {b:.0f}/{target}). 조명을 밝게 하면 블러 없이 더 선명해집니다. "
                  f"소프트웨어 밝기 보정 사용.")
        print(f"[camera] 자동 밝기: 노출 {self.exposure}, 게인 {self.gain}, 밝기 {b:.0f}")

    def handle_key(self, key):
        """[ ] 노출, 0 자동 노출, - = 게인. 처리했으면 True (이번 실행에만 적용)"""
        if key not in (ord("["), ord("]"), ord("-"), ord("="), ord("0")):
            return False
        with self.set_lock:
            if key == ord("0"):
                _set_auto_exposure(self.cap)
                self.exposure = None
            elif key in (ord("["), ord("]")):
                cur = self.exposure
                if cur is None:                # 자동 -> 수동 전환: 지금 값에서 시작
                    got = self.cap.get(cv2.CAP_PROP_EXPOSURE)
                    cur = int(round(got)) if -13 <= got <= -1 else _max_exposure_for(self.mode[2])
                self.set_exposure(cur + (-1 if key == ord("[") else 1))
            else:
                cur = self.gain if self.gain is not None else self.cap.get(cv2.CAP_PROP_GAIN)
                if cur == -1:
                    print("[camera] 이 카메라는 게인 조절을 지원하지 않습니다")
                    return True
                self.set_gain(cur + (-8 if key == ord("-") else 8))
        print(f"[camera] {self.status()}")
        return True

    def status(self):
        return (f"cam {self.mode[0]}x{self.mode[1]}@{self.mode[3] or self.mode[2]} "
                f"exp {self.exposure if self.exposure is not None else 'auto'} "
                f"gain {'-' if self.gain is None else int(self.gain)}"
                + (f" x{self.soft_gain:.1f}" if self.soft_gain > 1.05 else ""))

    # ---------- 프레임 ----------
    def _grab_loop(self):
        while self.running:
            with self.set_lock:
                ok = self.cap.grab()              # 카메라 대기는 여기서 (다른 스레드를 막지 않음)
            ok, f = self.cap.retrieve() if ok else (False, None)
            with self.cv:
                self.ok = ok
                if ok:
                    self.frame = f
                    self.seq += 1
                self.cv.notify_all()
            if not ok:
                time.sleep(0.01)

    def _soft(self, frame):
        """하드웨어로 못 밝힌 만큼 소프트웨어로 밝기 보정 (MediaPipe가 어두운 영상에서 손을 더 놓친다)"""
        if config.CAM_SOFT_GAIN_MAX <= 1.0:
            return frame
        self._n = getattr(self, "_n", 0) + 1
        if self._n % 15 == 1:
            m = float(frame[::8, ::8].mean())
            want = float(np.clip(config.CAM_TARGET_BRIGHTNESS / max(m, 1.0), 1.0, config.CAM_SOFT_GAIN_MAX))
            want = 1.0 if want < 1.15 else want
            self.soft_gain = 0.7 * self.soft_gain + 0.3 * want
        if self.soft_gain > 1.05:
            return cv2.convertScaleAbs(frame, alpha=self.soft_gain)
        return frame

    def read(self):
        if not self.running:
            ok, f = self.cap.read()
            return ok, (self._soft(f) if ok else f)
        with self.cv:
            self.cv.wait_for(lambda: self.seq != self.read_seq or not self.ok, timeout=1.0)
            if self.frame is None:
                return False, None
            self.read_seq = self.seq
            frame = self.frame.copy()
        return True, self._soft(frame)

    def isOpened(self):
        return self.cap.isOpened()

    def get(self, prop):
        return self.cap.get(prop)

    def set(self, prop, value):
        with self.set_lock:
            return self.cap.set(prop, value)

    def release(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--index", type=int, default=config.CAM_INDEX)
    a = ap.parse_args()
    cam = Camera(a.index, probe=a.probe)
    fps, tp = 0.0, time.perf_counter()
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        t = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(t - tp, 1e-6)
        tp = t
        cv2.putText(frame, f"{fps:.0f} fps  {cam.status()}  [ ] exposure  - = gain  q quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        from utils import show, window_key
        show("camera", frame)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        cam.handle_key(k) or window_key("camera", k)
    cam.release()
