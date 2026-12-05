"""MediaPipe Hands 래퍼 (Tasks API: HandLandmarker, VIDEO 모드).

단독 테스트:
    python hands.py            # 손 랜드마크 + FPS 표시
"""
import argparse
import os
import time
import urllib.request

import cv2
import numpy as np

import config
from utils import add_common_args, camera_key, camera_status, draw_label, open_capture, show, window_key

CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
               (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
               (17, 18), (18, 19), (19, 20)]


def ensure_model():
    if not os.path.exists(config.MODEL_PATH):
        os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)
        print(f"[hands] 모델 다운로드: {config.MODEL_URL}")
        urllib.request.urlretrieve(config.MODEL_URL, config.MODEL_PATH)
    return config.MODEL_PATH


class Hand:
    def __init__(self, pts, label, score, world=None):
        self.pts = pts          # (21,2) 픽셀 좌표
        self.world = world      # (21,3) MediaPipe 3D 월드 좌표(m, 손 중심 원점) 또는 None
        self.label = label      # MediaPipe 'Left'/'Right' (카메라 반전 여부에 따라 뒤집힐 수 있음)
        self.score = score

    def pick_point(self):
        """피크 잡는 위치 근사: 엄지끝(4)과 검지 PIP(6)/끝(8) 사이"""
        return (self.pts[4] + self.pts[8]) / 2.0

    def palm_center(self):
        return self.pts[[0, 5, 9, 13, 17]].mean(axis=0)

    def strum_point(self, mode=None):
        """스트럼 판정용 기준점 (config.STRUM_POINT).
        손끝(4, 8)은 줄에 가려지거나 손목 회전으로 많이 흔들리므로,
        덜 흔들리는 검지 뿌리관절(5)과 손바닥 중심을 섞어 안정화한다."""
        mode = mode or config.STRUM_POINT
        if mode == "pick":
            return self.pick_point()
        if mode == "palm":
            return self.palm_center()
        w = np.asarray(config.STRUM_FUSE_WEIGHTS, dtype=np.float64)
        pts = np.stack([self.pick_point(), self.pts[5], self.palm_center()])
        return (w[:, None] * pts).sum(axis=0) / w.sum()


class HandTracker:
    def __init__(self, num_hands=2, det_conf=None, presence_conf=None, track_conf=None):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        import mediapipe as mp
        self.mp = mp
        self.vision = vision
        self.mp_python = mp_python
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=det_conf or config.HAND_DET_CONF,
            min_hand_presence_confidence=presence_conf or config.HAND_PRESENCE_CONF,
            min_tracking_confidence=track_conf or config.HAND_TRACK_CONF)
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self.roi_landmarker = None        # 오른손 재탐색용 (IMAGE 모드, 필요할 때 생성)
        self.t0 = time.perf_counter()
        self.last_ts = -1

    def _to_mp_image(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

    @staticmethod
    def _hands_from_result(res, w, h, ox=0.0, oy=0.0):
        hands = []
        worlds = getattr(res, "hand_world_landmarks", None) or [None] * len(res.hand_landmarks)
        for lms, hd, wl in zip(res.hand_landmarks, res.handedness, worlds):
            pts = np.array([[ox + lm.x * w, oy + lm.y * h] for lm in lms], dtype=np.float64)
            world = (np.array([[lm.x, lm.y, lm.z] for lm in wl], dtype=np.float64)
                     if wl is not None and len(wl) == 21 else None)
            hands.append(Hand(pts, hd[0].category_name, hd[0].score, world))
        return hands

    def process(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        small = frame_bgr
        pw = config.HAND_PROC_WIDTH
        if pw and w > pw:                 # 랜드마크는 정규화 좌표라 원본 크기로 그대로 환산된다
            small = cv2.resize(frame_bgr, (pw, int(round(h * pw / w))), interpolation=cv2.INTER_AREA)
        img = self._to_mp_image(small)
        ts = int((time.perf_counter() - self.t0) * 1000)
        if ts <= self.last_ts:            # VIDEO 모드는 타임스탬프가 단조 증가해야 함
            ts = self.last_ts + 1
        self.last_ts = ts
        res = self.landmarker.detect_for_video(img, ts)
        return self._hands_from_result(res, w, h)

    def process_roi(self, frame_bgr, rect):
        """rect=(x0,y0,x1,y1) 영역만 잘라서 손 1개 탐색. 전체 화면에서 작게 보이던 손이
        크게 보여서 손바닥 검출기가 더 잘 찾는다. 결과 좌표는 원본 프레임 기준."""
        x0, y0, x1, y1 = rect
        crop = frame_bgr[y0:y1, x0:x1]
        if crop.shape[0] < 32 or crop.shape[1] < 32:
            return None
        if self.roi_landmarker is None:
            opts = self.vision.HandLandmarkerOptions(
                base_options=self.mp_python.BaseOptions(model_asset_path=ensure_model()),
                running_mode=self.vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=config.HAND_DET_CONF,
                min_hand_presence_confidence=config.HAND_PRESENCE_CONF)
            self.roi_landmarker = self.vision.HandLandmarker.create_from_options(opts)
        res = self.roi_landmarker.detect(self._to_mp_image(crop))
        hands = self._hands_from_result(res, crop.shape[1], crop.shape[0], x0, y0)
        return hands[0] if hands else None

    def close(self):
        self.landmarker.close()
        if self.roi_landmarker is not None:
            self.roi_landmarker.close()


def draw_hand(img, hand, color=(0, 255, 0)):
    for a, b in CONNECTIONS:
        cv2.line(img, tuple(hand.pts[a].astype(int)), tuple(hand.pts[b].astype(int)), color, 2)
    for p in hand.pts:
        cv2.circle(img, tuple(p.astype(int)), 3, (255, 255, 255), -1)


def split_hands(hands, fb, zone, nut_side="right"):
    """왼손(코드)/오른손(스트럼)을 MediaPipe handedness가 아니라 '위치'로 구분. 왼손잡이/화면반전에도 동작.
    - 지판 있음  : 지판 평면 x좌표(너트 쪽=작음)가 작은 손 = 코드 잡는 손
    - 스트럼존만 : 스트럼존 중심에서 먼 손 = 코드 잡는 손 (손 1개면 존 근처인지로 판단)
    - 둘 다 없음 : 화면에서 너트 쪽(nut_side)에 있는 손 = 코드 잡는 손 (지판 캘리브레이션 없는 hand 모드용)"""
    if not hands:
        return None, None
    if fb is not None:
        xs = fb.to_plane([h.palm_center() for h in hands])[:, 0]
        if zone is not None:
            xz = fb.to_plane(zone.to_image([[0.5, 0.5]]))[0, 0]
        else:
            xz = float(fb.fret_to_x(config.STRUM_FRET_START))
        thr = (0.5 + xz) / 2.0                  # 지판 중앙과 스트럼존 중앙의 중간
        order = np.argsort(xs)
        if len(hands) >= 2:
            return hands[order[0]], hands[order[-1]]
        h = hands[0]
        return (h, None) if xs[0] < thr else (None, h)
    if zone is not None:
        c = zone.to_image([[0.5, 0.5]])[0]
        span = np.linalg.norm(zone.to_image([[0, 0.5]])[0] - zone.to_image([[1, 0.5]])[0])
        d = np.array([np.linalg.norm(h.palm_center() - c) for h in hands])
        order = np.argsort(d)
        if len(hands) >= 2:
            return hands[order[-1]], hands[order[0]]
        h = hands[0]
        return (None, h) if d[0] < 1.5 * max(span, 1.0) else (h, None)
    xs = np.array([h.palm_center()[0] for h in hands])
    sign = 1.0 if nut_side == "right" else -1.0
    order = np.argsort(-sign * xs)               # 너트 쪽부터
    if len(hands) >= 2:
        return hands[order[0]], hands[order[-1]]
    return hands[0], None                        # 손 1개 + 기준 없음: 코드 손으로 간주


if __name__ == "__main__":
    ap = add_common_args(argparse.ArgumentParser())
    a = ap.parse_args()
    cap = open_capture(a.src)
    tracker = HandTracker()
    t_prev = time.perf_counter()
    fps = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if a.mirror:
            frame = cv2.flip(frame, 1)
        hands = tracker.process(frame)
        for hnd in hands:
            draw_hand(frame, hnd)
            draw_label(frame, f"{hnd.label} {hnd.score:.2f}", tuple(hnd.pts[0].astype(int)))
        t = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(t - t_prev, 1e-6)
        t_prev = t
        draw_label(frame, f"FPS {fps:.1f}  hands={len(hands)}  q:quit", (10, 30))
        draw_label(frame, camera_status(cap) + "   [ ] exposure  - = gain", (10, 60), 0.5)
        show("hands", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        camera_key(cap, key) or window_key("hands", key)
    tracker.close()
