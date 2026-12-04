"""카메라 없이 돌려보는 단계별 자가 테스트 (합성 데이터).

    python test_offline.py
"""
import os

import cv2
import numpy as np

import config
from chord_recognizer import ChordRecognizer
from fretboard import Fretboard, StrumZone, detect_fretboard
from strum import StrumDetector


def test_fretboard_geometry():
    corners = [[900, 300], [600, 310], [605, 380], [905, 395]]   # 너트가 오른쪽
    fb = Fretboard(corners, far_fret=5)
    p = fb.to_plane(corners)
    assert np.allclose(p, [[0, 0], [1, 0], [1, 1], [0, 1]], atol=1e-6)
    assert np.allclose(fb.to_image(p), corners, atol=1e-6)
    assert abs(fb.x_to_fret(fb.fret_to_x(3.0)) - 3.0) < 1e-9
    fs = fb.to_fret_string(fb.to_image([[fb.fret_to_x(2.5), 0.4]]))[0]
    assert abs(fs[0] - 2.5) < 1e-6 and abs(fs[1] - 4.0) < 1e-6
    zone = StrumZone.from_fretboard(fb)
    uv = zone.to_uv(fb.to_image([[fb.fret_to_x(config.STRUM_FRET_START), 0.0]]))[0]
    assert np.allclose(uv, [0, 0], atol=1e-6)
    print("OK  지판 호모그래피 / 프렛 공식 / 스트럼존 자동 생성")


def test_hough_detection():
    img = np.full((480, 800, 3), 40, np.uint8)
    x_nut, x_far, y_top, y_bot = 650, 250, 200, 280
    cv2.rectangle(img, (x_far, y_top), (x_nut, y_bot), (60, 90, 120), -1)    # 지판
    for s in range(6):                                                       # 줄
        y = int(y_top + 5 + s * (y_bot - y_top - 10) / 5)
        cv2.line(img, (x_far - 30, y), (x_nut + 10, y), (220, 220, 220), 2)
    fb_true = Fretboard([[x_nut, y_top], [x_far, y_top], [x_far, y_bot], [x_nut, y_bot]], 5)
    for n in range(6):                                                       # 프렛
        x = int(fb_true.to_image([[fb_true.fret_to_x(n), 0]])[0, 0])
        cv2.line(img, (x, y_top), (x, y_bot), (200, 200, 200), 4 if n == 0 else 2)
    corners, _ = detect_fretboard(img, (x_far - 20, y_top - 25, x_nut - x_far + 40, y_bot - y_top + 50),
                                  nut_side="right")
    assert corners is not None, "Hough 검출 실패"
    err = np.linalg.norm(corners - fb_true.corners, axis=1).max()
    assert err < 15, f"코너 오차 {err:.1f}px"
    print(f"OK  Hough 자동 지판 검출 (코너 최대오차 {err:.1f}px)")


def test_chord_recognizer():
    templ = {
        "G":  [[2.6, 5.0], [3.0, 6.0], [3.0, 1.0], [3.5, 2.0]],
        "Em": [[1.6, 5.0], [1.7, 4.0], [3.5, 3.0], [4.0, 2.0]],
        "C":  [[0.8, 2.0], [1.6, 4.0], [2.6, 5.0], [3.5, 3.0]],
        "D":  [[1.6, 3.0], [2.6, 1.0], [2.6, 2.0], [4.0, 1.5]],
    }
    rec = ChordRecognizer(["G", "Em", "C", "D"], templ)
    rng = np.random.default_rng(0)
    seq = ["G"] * 10 + ["Em"] * 10 + ["C"] * 10 + ["D"] * 10 + ["G"] * 10
    out = [rec.update(np.array(templ[c]) + rng.normal(0, 0.25, (4, 2))) for c in seq]
    acc = np.mean([o == s for o, s in zip(out, seq)])
    assert acc > 0.8, acc
    # 모호한 입력: G와 Em 중간이면 진행상 다음 코드 쪽으로 기운다
    rec2 = ChordRecognizer(["G", "Em", "C", "D"], templ)
    mid = (np.array(templ["G"]) + np.array(templ["Em"])) / 2
    p = rec2.classify(mid)
    print(f"OK  왼손 코드 분류 (지연 포함 정확도 {acc:.2f}, 모호한 입력 확률 "
          + ", ".join(f"{k}={v:.2f}" for k, v in p.items()) + ")")


def test_strum_detector():
    det = StrumDetector()
    fps, events = 30.0, []
    # 0.5초 주기 위아래 스트럼 (다운->업 반복), 진폭 -0.3~1.3
    for i in range(int(3 * fps)):
        t = i / fps
        v = 0.5 - 0.8 * np.cos(2 * np.pi * t / 0.5)
        ev = det.update((0.5, v), t)
        if ev:
            events.append(ev)
    dirs = [e.direction for e in events]
    assert len(events) >= 10, events
    assert all(a != b for a, b in zip(dirs, dirs[1:])), dirs
    # 느린 움직임(손을 그냥 옮김)은 무시
    det2 = StrumDetector()
    slow = [det2.update((0.5, -0.3 + 1.6 * i / 90), i / 30) for i in range(90)]
    assert not any(slow)
    # 떨림(중앙선 근처 진동)은 히스테리시스로 무시
    det3 = StrumDetector()
    jit = [det3.update((0.5, 0.5 + 0.08 * (-1) ** i), i / 30) for i in range(60)]
    assert not any(jit)
    print(f"OK  스트럼 검출 ({len(events)}회, 방향 교대 {dirs[:4]}..., 느린 이동/떨림 무시)")


def _run(det, vs, fps=30.0):
    return [e for i, v in enumerate(vs)
            if (e := det.update(None if v is None else (0.5, v), i / fps))]


def test_strum_direction_rules():
    # 빠른 다운 (1/30초에 0.25씩) 후 손을 천천히 되돌림(업, 속도 ~2.4) -> 다운 1번만
    down = list(np.linspace(-0.3, 1.3, 7))
    back = list(np.linspace(1.3, -0.3, 20))
    ev = _run(StrumDetector(mode="both", trigger="center"), down + back)
    assert [e.direction for e in ev] == ["down"], ev
    # 같은 동작을 빠르게 올리면 업으로 인정
    ev = _run(StrumDetector(mode="both", trigger="center"), down + down[::-1])
    assert [e.direction for e in ev] == ["down", "up"], ev
    # 다운 전용 모드: 빠른 업도 무음
    ev = _run(StrumDetector(mode="down", trigger="center"), (down + down[::-1]) * 3)
    assert [e.direction for e in ev] == ["down"] * 3, ev
    # 중앙선 근처에서 작게(이동거리 < STRUM_MIN_TRAVEL) 빠르게 까딱 -> 무시
    small = [0.3, 0.3, 0.68, 0.3, 0.68, 0.3]
    assert not _run(StrumDetector(trigger="center"), small)
    # 모션블러로 손을 2프레임 놓친 사이에 중앙선을 지나감 -> 다시 잡혔을 때 다운으로 처리
    gap = [-0.3, -0.2, -0.1, None, None, 1.1, 1.2]
    ev = _run(StrumDetector(trigger="center"), gap)
    assert [e.direction for e in ev] == ["down"], ev
    # 너무 오래(> STRUM_LOST_HOLD_S) 놓치면 리셋 -> 스트럼 아님
    long_gap = [-0.3, -0.2, -0.1] + [None] * 8 + [1.1, 1.2]
    assert not _run(StrumDetector(trigger="center"), long_gap)
    # 세기: 빠를수록 큼
    slow_dn = _run(StrumDetector(trigger="center"), list(np.linspace(-0.3, 1.3, 12)))[0]
    fast_dn = _run(StrumDetector(trigger="center"), list(np.linspace(-0.3, 1.3, 4)))[0]
    assert fast_dn.velocity > slow_dn.velocity, (slow_dn, fast_dn)
    print(f"OK  [center 방식] 다운/업 규칙 (느린 되돌리기 무시, 다운 전용 모드, 작은 까딱 무시, "
          f"2프레임 손실 복구, 세기 {slow_dn.velocity}<{fast_dn.velocity})")


def test_strum_line_trigger():
    off = config.STRUM_LINE_OFFSET
    lo, hi = -off - 0.1, 1 + off + 0.1          # 빨간 판정선 위 / 파란 판정선 아래
    def stroke(a, b, n=5):
        return list(np.linspace(a, b, n))[1:]
    # 다운(파란선 아래까지) -> 위로 돌아오지만 빨간 판정선까지 안 감 -> 업 무음 -> 다시 다운
    seq = stroke(0.2, hi) + stroke(hi, 0.0) + stroke(0.0, hi) + stroke(hi, lo)
    ev = _run(StrumDetector(trigger="line"), [0.2] + seq)
    assert [e.direction for e in ev] == ["down", "down", "up"], ev
    # 판정선을 넘은 채로 머물거나 떨려도 한 번만 울림 (중앙선을 다시 지나야 재장전)
    seq = [0.2] + stroke(0.2, hi) + [hi, hi - 0.05, hi, hi - 0.05, hi]
    ev = _run(StrumDetector(trigger="line"), seq)
    assert [e.direction for e in ev] == ["down"], ev
    # 빨간/파란 선은 넘었지만 판정선(offset)까지는 안 감 -> 무음
    seq = [0.5] + stroke(0.5, 1 + off * 0.5) + stroke(1 + off * 0.5, -off * 0.5) + stroke(-off * 0.5, 0.5)
    assert not _run(StrumDetector(trigger="line"), seq)
    # 다운 전용 모드: 빨간선 위로 가도 업 무음
    ev = _run(StrumDetector(trigger="line", mode="down"), [0.2] + (stroke(0.2, hi) + stroke(hi, lo) + stroke(lo, 0.2)) * 2)
    assert [e.direction for e in ev] == ["down", "down"], ev
    print(f"OK  [line 방식] 판정선 넘을 때만 업/다운 (선 offset {off}, 덜 올리면 무음, 머물러도 1회)")


def test_strum_sound_plan():
    from sound import strum_plan
    dn = strum_plan("G", "down", 100)
    up = strum_plan("G", "up", 100)
    assert [k for _, k, _ in dn] == sorted(k for _, k, _ in dn)          # 저음 -> 고음
    assert len(up) == config.STRUM_UP_STRINGS < len(dn)
    assert [k for _, k, _ in up] == sorted((k for _, k, _ in dn), reverse=True)[:len(up)]
    assert max(v for *_, v in up) < max(v for *_, v in dn)
    assert up[-1][0] < dn[-1][0]
    print(f"OK  다운/업 소리 차이 (다운 {len(dn)}줄 {dn[-1][0] * 1000:.0f}ms, "
          f"업 고음 {len(up)}줄 {up[-1][0] * 1000:.0f}ms, 세기 {up[0][2]}/{dn[0][2]})")


def test_camera_auto_mode():
    """가짜 웹캠으로 최고 FPS 모드 선택 / 짧은 노출 / 밝기 보정 로직 확인"""
    import camera
    clock = [0.0]
    support = {(1280, 720): 30, (960, 540): 60, (848, 480): 60, (640, 480): 60}

    class FakeCap:
        def __init__(self, *a):
            self.p = {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480,
                      cv2.CAP_PROP_FPS: 30, cv2.CAP_PROP_EXPOSURE: -4, cv2.CAP_PROP_GAIN: 0}

        def isOpened(self):
            return True

        def set(self, k, v):
            if k == cv2.CAP_PROP_GAIN:
                v = min(v, 64)                      # 드라이버 최대 게인
            self.p[k] = v
            return True

        def get(self, k):
            return self.p.get(k, 0)

        def read(self):
            w, h = int(self.p[cv2.CAP_PROP_FRAME_WIDTH]), int(self.p[cv2.CAP_PROP_FRAME_HEIGHT])
            fps = min(support.get((w, h), 30), self.p[cv2.CAP_PROP_FPS])
            clock[0] += 1.0 / fps
            # 밝기 = 노출 시간 x (1 + 게인/32)
            b = 40 * 2 ** (self.p[cv2.CAP_PROP_EXPOSURE] + 6) * (1 + self.p[cv2.CAP_PROP_GAIN] / 32)
            return True, np.full((h, w, 3), min(255, int(b)), np.uint8)

        def release(self):
            pass

    old = (camera._open_raw, camera.time.perf_counter, camera.CAM_JSON, config.CAM_THREADED)
    camera._open_raw = lambda i: FakeCap()
    camera.time.perf_counter = lambda: clock[0]
    import tempfile
    camera.CAM_JSON = os.path.join(tempfile.gettempdir(), "dormtar_test_camera.json")
    config.CAM_THREADED = False
    old_exp = config.CAM_EXPOSURE
    config.CAM_EXPOSURE = "auto_short"
    try:
        cam = camera.Camera(0, probe=True)
        assert cam.mode[:2] == [960, 540] and cam.mode[3] >= 55, cam.mode   # 60fps 중 가장 큰 해상도
        assert cam.exposure <= camera._max_exposure_for(60), cam.exposure   # 프레임 시간보다 짧은 노출
        assert cam.gain and cam.gain > 0                                    # 어두워서 게인을 올림
        ok, f = cam.read()
        assert ok and f.shape[:2] == (540, 960)
        cam2 = camera.Camera(0)                                             # 저장된 설정 재사용 (재측정 X)
        assert cam2.mode == cam.mode and cam2.exposure == cam.exposure
        config.CAM_EXPOSURE = None                                          # 기본: 자동 노출
        cam3 = camera.Camera(0)                                             # 설정이 바뀌면 다시 측정
        assert cam3.exposure is None and cam3.cap.get(cv2.CAP_PROP_AUTO_EXPOSURE) in (0.75, 3)
        cam3.handle_key(ord("["))                                           # [ -> 수동으로 한 단계 짧게
        assert cam3.exposure is not None
        cam3.handle_key(ord("0"))
        assert cam3.exposure is None
        print(f"OK  카메라 자동 모드 (가짜 웹캠: {cam.status()})")
    finally:
        camera._open_raw, camera.time.perf_counter, camera.CAM_JSON, config.CAM_THREADED = old
        config.CAM_EXPOSURE = old_exp
        p = os.path.join(tempfile.gettempdir(), "dormtar_test_camera.json")
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass


def test_sound_render():
    if not os.path.exists(config.SOUNDFONT_PATH):
        print("SKIP 소리 렌더 (assets/FluidR3_GM.sf2 없음)")
        return
    from sound import GuitarSynth
    s = GuitarSynth(realtime=False)
    for n in [43, 47, 50, 55, 59, 67]:
        s._noteon(n, 100)
    a = np.frombuffer(s.render(0.5), dtype=np.float32)
    assert np.abs(a).max() > 0.01
    print(f"OK  사운드폰트 렌더 (G코드, 최대 진폭 {np.abs(a).max():.3f})")


if __name__ == "__main__":
    test_fretboard_geometry()
    test_hough_detection()
    test_chord_recognizer()
    test_strum_detector()
    test_strum_direction_rules()
    test_strum_line_trigger()
    test_strum_sound_plan()
    test_camera_auto_mode()
    test_sound_render()
    print("모든 테스트 통과")
