"""카메라 없이 돌려보는 단계별 자가 테스트 (합성 데이터).

    python test_offline.py
"""
import os

import cv2
import numpy as np

import config
from chord_recognizer import ChordRecognizer
from fretboard import UNIT_SQUARE, Fretboard, StrumZone, detect_fretboard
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


# ---------------- hand 모드 (지판 캘리브레이션 없는 코드 인식) ----------------
_MCP = {5: (1.0, 1.0), 9: (0.35, 1.08), 13: (-0.3, 1.02), 17: (-0.9, 0.9)}
_FINGERS = [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]


def _synth_hand(shape):
    """손 기준 좌표(검지쪽 +x, 손가락쪽 +y)의 21점. shape: 손가락별 (끝 dx, 끝 dy)"""
    P = np.zeros((21, 2))
    P[1:5] = [(0.8, 0.3), (1.3, 0.6), (1.6, 0.9), (1.8, 1.2)]       # 엄지
    for (m, pip, dip, tip), (dx, dy) in zip(_FINGERS, shape):
        P[m] = _MCP[m]
        P[tip] = P[m] + (dx, dy)
        P[pip] = P[m] + (0.45 * dx + 0.15, 0.55 * dy)
        P[dip] = P[m] + (0.8 * dx + 0.05, 0.85 * dy)
    return P


def _place(P, angle, scale, t, mirror=False, shear=0.0, rng=None, noise=0.0):
    """손 좌표 -> 이미지 좌표 (회전/크기/이동/좌우반전/약한 원근(전단) + 픽셀 노이즈)"""
    c, s_ = np.cos(angle), np.sin(angle)
    A = scale * np.array([[c, -s_], [s_, c]]) @ np.array([[1, shear], [0, 1]]) @ np.diag([1, -1])
    if mirror:
        A = np.diag([-1, 1]) @ A
    out = P @ A.T + t
    if rng is not None:
        out = out + rng.normal(0, noise, out.shape)
    return out


def test_hand_frame_chords():
    from chord_recognizer import chord_features
    from hands import Hand
    shapes = {   # 손가락별 손끝 위치 (손 크기 단위). 실제 코드처럼 서로 조금씩만 다름
        "G":  [(0.1, 1.0), (-0.35, 1.5), (0.0, 1.5), (0.45, 1.3)],
        "Em": [(0.3, 1.2), (0.3, 1.3), (0.0, 1.5), (-0.1, 1.2)],
        "C":  [(-0.2, 1.3), (0.15, 1.4), (0.35, 1.3), (0.0, 1.0)],
        "D":  [(0.3, 1.4), (-0.2, 1.3), (0.4, 1.4), (0.0, 1.0)],
    }
    rng = np.random.default_rng(1)
    # 1) 화면 한 곳에서 등록 (지판 캘리브레이션 없음)
    templ = {}
    for name, sh in shapes.items():
        feats = [chord_features(Hand(_place(_synth_hand(sh), 0.3, 80, (900, 300), rng=rng, noise=1.5),
                                     "Left", 1.0), frame="hand") for _ in range(config.REGISTER_FRAMES)]
        templ[name] = np.median(np.stack(feats), axis=0)
    # 2) 기타/손이 크게 움직인 상태(위치, 각도 ±25도, 크기 0.7~1.3배, 원근 전단)에서 인식
    rec = ChordRecognizer(["G", "Em", "C", "D"], templ, "hand")
    seq = ["G"] * 15 + ["Em"] * 15 + ["C"] * 15 + ["D"] * 15 + ["G"] * 15
    out, raw_ok = [], []
    for c in seq:
        P = _place(_synth_hand(shapes[c]), 0.3 + rng.uniform(-0.45, 0.45), 80 * rng.uniform(0.7, 1.3),
                   rng.uniform([200, 100], [1100, 600]), shear=rng.uniform(-0.1, 0.1), rng=rng, noise=2.0)
        f = chord_features(Hand(P, "Left", 1.0), frame="hand")
        p = rec.classify(f)
        raw_ok.append(max(p, key=p.get) == c)
        out.append(rec.update(f))
    acc = np.mean([o == s for o, s in zip(out, seq)])
    raw = np.mean(raw_ok)
    assert raw > 0.9, raw
    assert acc > 0.8, acc
    # 3) 좌우반전(--mirror)해도 같은 특징
    P = _synth_hand(shapes["C"])
    f1 = chord_features(Hand(_place(P, 0.2, 90, (500, 300)), "Left", 1.0), frame="hand")
    f2 = chord_features(Hand(_place(P, 0.2, 90, (500, 300), mirror=True), "Left", 1.0), frame="hand",
                        nut_side="left")
    assert np.allclose(f1, f2, atol=1e-9)
    # 4) 회귀: 넥을 감싼 손처럼 손목이 뿌리관절 선 위에 겹쳐 보여도 축이 뒤집히지 않음 (첫 버전 버그)
    Q = _synth_hand(shapes["G"])
    fs = []
    for wy in (-0.05, 0.05):
        Q2 = Q.copy()
        Q2[0] = (0.0, 1.0 + wy)                 # 손목이 뿌리관절 높이(1.0) 바로 위/아래
        fs.append(chord_features(Hand(_place(Q2, 0.3, 80, (500, 300)), "Left", 1.0), frame="hand"))
    assert np.abs(fs[0][:, 1] - fs[1][:, 1]).max() < 0.5, "y축 부호 뒤집힘"
    print(f"OK  hand 모드 코드 인식 (손 이동/회전/크기 변화, 프레임 단위 {raw:.2f}, 지연 포함 {acc:.2f}, "
          "좌우반전 불변)")


def _synth_hand3d(shape, curl):
    """3D 손 (m 단위 비슷하게): xy = 2D 손 모양, z = 손가락별 굽힘 깊이(curl)"""
    P2 = _synth_hand(shape) * 0.04
    P = np.zeros((21, 3))
    P[:, :2] = P2
    for (m, pip, dip, tip), c in zip(_FINGERS, curl):
        P[pip, 2], P[dip, 2], P[tip, 2] = 0.4 * c, 0.8 * c, c
    return P


def _rot3(rng, max_deg):
    """임의 축 회전 (최대 max_deg 도)"""
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    th = np.radians(rng.uniform(-max_deg, max_deg))
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def test_hand3d_chords():
    """hand3d: 손을 카메라 쪽으로 기울여도(화면 밖 회전 ±40도) 같은 코드. 2D hand 모드와 비교"""
    from chord_recognizer import chord_features
    from hands import Hand
    shapes = {
        "G":  ([(0.1, 1.0), (-0.35, 1.5), (0.0, 1.5), (0.45, 1.3)], [0.02, 0.03, 0.03, 0.01]),
        "Em": ([(0.3, 1.2), (0.3, 1.3), (0.0, 1.5), (-0.1, 1.2)], [0.03, 0.03, 0.0, 0.0]),
        "C":  ([(-0.2, 1.3), (0.15, 1.4), (0.35, 1.3), (0.0, 1.0)], [0.03, 0.03, 0.02, 0.0]),
        "D":  ([(0.3, 1.4), (-0.2, 1.3), (0.4, 1.4), (0.0, 1.0)], [0.02, 0.03, 0.03, 0.0]),
    }
    rng = np.random.default_rng(2)

    def make(name, R, noise):
        W = _synth_hand3d(*shapes[name]) @ R.T + rng.normal(0, noise, (21, 3))
        pts = W[:, :2] * 2000 + (600, 300)        # 약원근 투영 = 2D 랜드마크
        return Hand(pts, "Left", 1.0, W - W.mean(axis=0))

    res = {}
    for frame in ("hand3d", "hand"):
        R0 = _rot3(rng, 0)
        templ = {c: np.median(np.stack([chord_features(make(c, R0, 0.001), frame=frame)
                                        for _ in range(20)]), axis=0) for c in shapes}
        rec = ChordRecognizer(list(shapes), templ, frame)
        ok = []
        for _ in range(200):
            c = list(shapes)[rng.integers(4)]
            p = rec.classify(chord_features(make(c, _rot3(rng, 40), 0.001), frame=frame))
            ok.append(max(p, key=p.get) == c)
        res[frame] = np.mean(ok)
    assert res["hand3d"] > 0.9 and res["hand3d"] > res["hand"], res
    print(f"OK  hand3d 모드: 손을 ±40도 기울여도 프레임 단위 정확도 {res['hand3d']:.2f} "
          f"(같은 조건 2D hand 모드 {res['hand']:.2f})")


def test_board_mode_off_board():
    from chord_recognizer import chord_features
    from hands import Hand
    fb = Fretboard([[900, 300], [600, 310], [605, 380], [905, 395]], far_fret=5)
    P = np.zeros((21, 2))
    P[:] = fb.to_image([[fb.fret_to_x(2.0), 0.5]])[0]
    assert chord_features(Hand(P, "Left", 1.0), fb, "board") is not None
    P2 = P + (-700, 0)                                   # 지판 밖으로 크게 벗어남
    assert chord_features(Hand(P2, "Left", 1.0), fb, "board") is None
    print("OK  board 모드: 손이 지판 밖이면 인식 멈춤 (현재 코드 유지)")


def test_split_hands_without_fretboard():
    from hands import Hand, split_hands
    left = Hand(_place(_synth_hand([(0, 1)] * 4), 0, 80, (1000, 300)), "Left", 1.0)
    right = Hand(_place(_synth_hand([(0, 1)] * 4), 0, 80, (400, 450)), "Right", 1.0)
    f, s_ = split_hands([right, left], None, None, "right")
    assert f is left and s_ is right
    f, s_ = split_hands([right, left], None, None, "left")
    assert f is right and s_ is left
    zone = StrumZone.from_clicks([[350, 380], [480, 380], [480, 520], [350, 520]])
    f, s_ = split_hands([left, right], None, zone)
    assert f is left and s_ is right
    print("OK  지판 없이 왼손/오른손 구분 (너트 방향 / 스트럼존 거리)")


# ---------------- 지판 추적 (board_tracker) ----------------
def _guitar_scene():
    """합성 장면: 고정 배경 + 기타 텍스처(넥: 나뭇결/프렛/줄/인레이, 헤드, 바디). 기타 평면 좌표의 지판 코너도 반환"""
    rng = np.random.default_rng(5)
    bg = cv2.GaussianBlur(rng.integers(0, 255, (720, 1280), np.uint8), (0, 0), 3)
    bg = cv2.cvtColor(cv2.normalize(bg, None, 30, 120, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
    G = np.zeros((360, 1400, 3), np.uint8)
    mask = np.zeros(G.shape[:2], np.uint8)
    grain = cv2.GaussianBlur(rng.integers(0, 255, (360, 1400), np.uint8), (0, 0), sigmaX=6, sigmaY=1)
    grain = cv2.normalize(grain, None, 40, 110, cv2.NORM_MINMAX)
    cv2.rectangle(mask, (60, 140), (1000, 220), 255, -1)                 # 넥
    cv2.rectangle(mask, (0, 120), (70, 240), 255, -1)                    # 헤드
    cv2.ellipse(mask, (1180, 180), (220, 175), 0, 0, 360, 255, -1)       # 바디
    for c in range(3):
        G[..., c] = grain * (0.6 + 0.2 * c)
    cv2.circle(G, (1150, 180), 60, (10, 10, 10), -1)                     # 사운드홀
    for k in range(12):
        cv2.circle(G, (int(rng.integers(0, 60)), int(rng.integers(125, 235))), 4, (200, 200, 200), -1)  # 헤드 줄감개
    # 너트 x=900, 프렛은 왼쪽(바디 반대쪽)으로... 여기선 너트가 왼쪽 x=80, 바디 쪽이 오른쪽
    fb_true = Fretboard([[80, 145], [380, 145], [380, 215], [80, 215]], 5)
    for n in range(0, 15):
        x = int(fb_true.to_image([[fb_true.fret_to_x(n), 0]])[0, 0])
        if x < 1000:
            cv2.line(G, (x, 140), (x, 220), (210, 210, 210), 4 if n == 0 else 2)
    for n in (3, 5, 7, 9, 12):
        x = int(fb_true.to_image([[fb_true.fret_to_x(n - 0.5), 0]])[0, 0])
        cv2.circle(G, (x, 180), 5, (230, 230, 230), -1)
    for sidx in range(6):
        y = int(147 + sidx * 13.2)
        cv2.line(G, (60, y), (1300, y), (190, 190, 190), 1)
    return bg, G, mask, fb_true.corners


def _render(bg, G, mask, H, hand_pts=None):
    img = bg.copy()
    w = cv2.warpPerspective(G, H, (bg.shape[1], bg.shape[0]))
    m = cv2.warpPerspective(mask, H, (bg.shape[1], bg.shape[0])) > 127
    img[m] = w[m]
    if hand_pts is not None:     # 손 = 살색 볼록다각형 (손가락 그림자 대신 랜덤 무늬로 특징점이 생기게)
        cv2.fillConvexPoly(img, cv2.convexHull(hand_pts.astype(np.int32)), (120, 160, 210))
        for p in hand_pts:
            cv2.circle(img, tuple(p.astype(int)), 6, (90, 120, 170), -1)
    return img


def _pose(t, whole=False):
    """t(0..1)에 따라 기타가 이동/회전/살짝 원근. whole=True: 바디(스트럼존)까지 화면 안에 들어오게 작게"""
    ang = np.radians(-12 * t)
    c, s_ = np.cos(ang), np.sin(ang)
    S = (0.6 if whole else 0.8) * (1 + 0.15 * t)
    tx, ty = (60 + 150 * t, 260 + 90 * t) if whole else (150 + 220 * t, 200 + 90 * t)
    H = np.array([[S * c, -S * s_, tx], [S * s_, S * c, ty], [0, 0, 1]])
    P = np.array([[1, 0, 0], [0, 1, 0], [2e-5 * t, 0, 1]])
    return P @ H


def _hand_on_neck(H, u):
    """넥 위 u(0..1) 위치에 있는 왼손 랜드마크 21점 (이미지 좌표)"""
    from utils import warp_points
    rng = np.random.default_rng(int(u * 1000))
    cx = 120 + 500 * u
    local = np.c_[cx + rng.uniform(-60, 60, 21), 180 + rng.uniform(-70, 60, 21)]
    return warp_points(H, local)


def test_board_tracking():
    from board_tracker import BoardTracker
    from hands import Hand
    from utils import warp_points
    bg, G, mask, corners_g = _guitar_scene()
    tr = BoardTracker()
    H0 = _pose(0)
    hand0 = _hand_on_neck(H0, 0.3)
    f0 = _render(bg, G, mask, H0, hand0)
    c0 = warp_points(H0, corners_g)
    tr.set_reference(f0, c0, [Hand(hand0, "Left", 1)])
    fb = Fretboard(c0, 5)
    errs = []
    N = 90
    for i in range(1, N + 1):
        t = i / N
        H = _pose(t)
        hp = _hand_on_neck(H, 0.3 + 0.4 * np.sin(i / 6.0) ** 2)     # 왼손이 넥 위에서 계속 왔다갔다
        img = _render(bg, G, mask, H, hp)
        c = tr.update(img, fb, [Hand(hp, "Left", 1)])
        if c is not None:
            fb.set_corners(c)
        errs.append(np.linalg.norm(fb.corners - warp_points(H, corners_g), axis=1).max())
    move = np.linalg.norm(warp_points(_pose(1), corners_g) - c0, axis=1).max()
    assert max(errs) < 8, f"추적 오차 {max(errs):.1f}px"
    # 놓친 상태(또는 프로그램 재시작)에서 기준 사진으로 다시 찾기: 이전 프레임 없이 멀리 떨어진 위치
    tr2 = BoardTracker()
    tr2.set_reference(f0, c0)
    tr2.prev_gray, tr2.pts, tr2.lost = None, None, 99
    Hj = _pose(1.0)
    c = tr2.update(_render(bg, G, mask, Hj), Fretboard(c0, 5))
    assert c is not None, "재정렬 실패"
    e2 = np.linalg.norm(c - warp_points(Hj, corners_g), axis=1).max()
    assert e2 < 8, f"재정렬 오차 {e2:.1f}px"
    print(f"OK  지판 추적: 기타 {move:.0f}px 이동+12도 회전, 왼손이 넥 위를 계속 움직여도 코너 최대오차 "
          f"{max(errs):.1f}px / 놓친 뒤 기준 사진으로 재정렬 오차 {e2:.1f}px")


def _zone_uv_err(zone, true_corners):
    """추정 스트럼존 기준으로 본 실제 스트럼존 점들의 (u, v) 오차 최대값 (스트럼 판정에 직접 영향)"""
    tz = StrumZone.from_clicks(true_corners)
    ref = np.array([[0.5, 0.5], [0.2, 0.0], [0.8, 1.0], [0.5, -0.2], [0.5, 1.2]])
    return float(np.abs(zone.to_uv(tz.to_image(ref)) - ref).max())


def _zone_center_err(zone, true_corners):
    """실제 스트럼존 중심이 추정 스트럼존에서 (0.5, 0.5)에서 얼마나 벗어났나"""
    c = StrumZone.from_clicks(true_corners).to_image([[0.5, 0.5]])
    return float(np.abs(zone.to_uv(c)[0] - 0.5).max())


def _zone_spacing(zone):
    """스트럼존 가운데에서 6번줄 선(v=0) ~ 1번줄 선(v=1) 사이 거리(px) = 위아래 간격"""
    a, b = zone.to_image([[0.5, 0.0], [0.5, 1.0]])
    return float(np.linalg.norm(b - a))


def test_strum_zone_follow():
    """z로 찍은 스트럼존이 지판 추적과 같이 움직이는지 (오른손이 스트럼존을 계속 가려도), 재시작 때도 맞는지"""
    import tempfile
    from fretboard import GeometryState
    from hands import Hand
    from utils import warp_points
    old = config.CALIB_PATH, config.BOARD_REF_PATH
    d = tempfile.mkdtemp()
    config.CALIB_PATH, config.BOARD_REF_PATH = os.path.join(d, "c.json"), os.path.join(d, "ref.png")
    try:
        bg, G, mask, corners_g = _guitar_scene()
        zone_g = np.array([[1060, 150], [1240, 150], [1240, 210], [1060, 210]], np.float64)  # 사운드홀 위 (기타 좌표)
        H0 = _pose(0, True)
        f0 = _render(bg, G, mask, H0)
        geo = GeometryState()
        geo.fb = Fretboard(warp_points(H0, corners_g), 5)
        geo._new_reference(f0)
        geo.zone = StrumZone.from_clicks(warp_points(H0, zone_g))
        geo._attach_zone()
        geo.save()

        def right_hand(H, i):          # 스트럼하는 오른손: 사운드홀 위에서 위아래로
            rng = np.random.default_rng(i)
            c = np.array([1150, 180 + 60 * np.sin(i / 2.0)])
            return warp_points(H, c + rng.uniform(-50, 50, (21, 2)))

        errs, spacing = [], []
        sp0 = _zone_spacing(geo.zone)
        N = 90
        for i in range(1, N + 1):
            H = _pose(i / N, True)
            lh, rh = _hand_on_neck(H, 0.3 + 0.4 * np.sin(i / 6.0) ** 2), right_hand(H, i)
            img = _render(bg, G, mask, H, lh)
            cv2.fillConvexPoly(img, cv2.convexHull(rh.astype(np.int32)), (120, 160, 210))
            geo.update_tracking(img, [Hand(lh, "Left", 1), Hand(rh, "Right", 1)])
            errs.append(_zone_center_err(geo.zone, warp_points(H, zone_g)))
            spacing.append(_zone_spacing(geo.zone))
        # 재시작: 저장된 지판 사진 + 평면 좌표로 스트럼존 위치 복원
        Hr = _pose(0.6, True)
        geo2 = GeometryState()
        for _ in range(3):
            geo2.update_tracking(_render(bg, G, mask, Hr), None)
        e2 = _zone_center_err(geo2.zone, warp_points(Hr, zone_g))
        fixed = _zone_center_err(StrumZone.from_clicks(warp_points(H0, zone_g)),
                                 warp_points(_pose(1, True), zone_g))
        dsp = max(abs(np.array(spacing) / sp0 - 1))
        assert max(errs) < 0.1, f"스트럼존 추적 오차 {max(errs):.3f}"
        assert e2 < 0.1, f"재시작 스트럼존 오차 {e2:.3f}"
        if config.STRUM_ZONE_KEEP_SIZE:
            assert dsp < 0.01, f"위아래 간격 변화 {dsp:.3f}"
        print(f"OK  스트럼존 따라가기: 기타 이동/회전 + 오른손이 계속 가려도 중심 위치 오차 최대 {max(errs):.2f} "
              f"(스트럼존 높이 비율), 재시작 후 {e2:.2f}, 위아래 간격 변화 {dsp * 100:.1f}% "
              f"/ 고정 스트럼존이었다면 {fixed:.1f}")
    finally:
        config.CALIB_PATH, config.BOARD_REF_PATH = old


if __name__ == "__main__":
    test_fretboard_geometry()
    test_hough_detection()
    test_chord_recognizer()
    test_hand_frame_chords()
    test_hand3d_chords()
    test_board_mode_off_board()
    test_board_tracking()
    test_strum_zone_follow()
    test_split_hands_without_fretboard()
    test_strum_detector()
    test_strum_direction_rules()
    test_strum_line_trigger()
    test_strum_sound_plan()
    test_camera_auto_mode()
    test_sound_render()
    print("모든 테스트 통과")
