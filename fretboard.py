"""1) 지판 / 스트럼존 단계.

- Hough 직선 검출로 줄(긴 평행선)과 프렛(그에 거의 수직인 선)을 찾고,
  가장자리 직선들의 교점 4개로 호모그래피를 구해 지판을 정류(rectify)한다.
- 자동 검출이 불안하면 4점 클릭 캘리브레이션으로 대체 (초안 기본값).
- 스트럼존은 지판 평면을 사운드홀 쪽으로 연장해서 자동으로 잡거나 (12-TET 프렛 공식 사용),
  4점 클릭으로 직접 지정.

좌표계 (지판 평면):
    x : 너트=0, FAR_FRET 프렛=1 로 정규화한 줄 방향 좌표
    y : 6번줄=0, 1번줄=1
    fret(x) = -12*log2(1 - x*(1-2^(-F/12)))   # 연속 프렛 번호

단독 테스트:
    python fretboard.py                    # f/a/z/x/t/s/q 키로 캘리브레이션, 정류 영상 확인
    python fretboard.py --src test.mp4     # 녹화 영상으로
"""
import argparse

import cv2
import numpy as np

import config
from utils import (add_common_args, collect_clicks, draw_label, load_calib, make_window, open_capture,
                   save_calib, show, to_int, warp_points, window_key)

FB_PROMPTS = ["1/4 click: NUT x string6 (low E)", "2/4 click: FRET%d x string6",
              "3/4 click: FRET%d x string1 (high e)", "4/4 click: NUT x string1"]
ZONE_PROMPTS = ["1/4 click: string6, neck side of soundhole",
                "2/4 click: string6, bridge side", "3/4 click: string1, bridge side",
                "4/4 click: string1, neck side"]
UNIT_SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)


# =====================================================================
# 지판
# =====================================================================
class Fretboard:
    def __init__(self, corners, far_fret=config.FAR_FRET):
        """corners: 이미지 좌표 4점 [너트-6번줄, F프렛-6번줄, F프렛-1번줄, 너트-1번줄]"""
        self.far_fret = far_fret
        self.set_corners(corners)

    def set_corners(self, corners):
        self.corners = np.asarray(corners, dtype=np.float64).reshape(4, 2)
        self.H = cv2.getPerspectiveTransform(self.corners.astype(np.float32),
                                             UNIT_SQUARE.astype(np.float32)).astype(np.float64)
        self.Hinv = np.linalg.inv(self.H)

    # ---- 12-TET 프렛 공식 ----
    def _k(self):
        return 1.0 - 2.0 ** (-self.far_fret / 12.0)

    def fret_to_x(self, n):
        return (1.0 - 2.0 ** (-np.asarray(n, dtype=np.float64) / 12.0)) / self._k()

    def x_to_fret(self, x):
        z = 1.0 - np.asarray(x, dtype=np.float64) * self._k()
        return -12.0 * np.log2(np.clip(z, 1e-6, None))

    # ---- 좌표 변환 ----
    def to_plane(self, pts):
        return warp_points(self.H, pts)

    def to_image(self, plane_pts):
        return warp_points(self.Hinv, plane_pts)

    def to_fret_string(self, pts):
        """이미지 좌표 -> (연속 프렛 번호, 연속 줄 번호 6..1)"""
        p = self.to_plane(pts)
        return np.stack([self.x_to_fret(p[:, 0]), 6.0 - 5.0 * p[:, 1]], axis=1)

    def rectify(self, frame, w=config.RECT_W, h=config.RECT_H):
        S = np.array([[w, 0, 0], [0, h, 0], [0, 0, 1]], dtype=np.float64)
        return cv2.warpPerspective(frame, S @ self.H, (w, h))

    # ---- 시각화 ----
    def draw(self, img, max_fret=None):
        max_fret = max_fret or self.far_fret
        for s in range(6):                                 # 줄 6개
            y = s / 5.0
            a, b = self.to_image([[0, y], [self.fret_to_x(max_fret), y]])
            cv2.line(img, to_int(a), to_int(b), (0, 200, 255), 1, cv2.LINE_AA)
        for n in range(0, max_fret + 1):                   # 프렛선
            x = float(self.fret_to_x(n))
            a, b = self.to_image([[x, -0.05], [x, 1.05]])
            cv2.line(img, to_int(a), to_int(b), (255, 120, 0), 2 if n == 0 else 1, cv2.LINE_AA)
            cv2.putText(img, str(n), to_int(b), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 120, 0), 1)

    def to_dict(self):
        return {"corners": self.corners.tolist(), "far_fret": self.far_fret}

    @staticmethod
    def from_dict(d):
        return Fretboard(d["corners"], d.get("far_fret", config.FAR_FRET))


# =====================================================================
# 스트럼존: 이미지 -> (u, v),  u: 넥쪽 0 ~ 브릿지쪽 1,  v: 6번줄 0 ~ 1번줄 1
# =====================================================================
class StrumZone:
    def __init__(self, H, mode, corners=None):
        self.H = np.asarray(H, dtype=np.float64)
        self.Hinv = np.linalg.inv(self.H)
        self.mode = mode
        self.corners = corners

    @staticmethod
    def from_fretboard(fb, f0=config.STRUM_FRET_START, f1=config.STRUM_FRET_END):
        xa, xb = float(fb.fret_to_x(f0)), float(fb.fret_to_x(f1))
        A = np.array([[1.0 / (xb - xa), 0, -xa / (xb - xa)], [0, 1, 0], [0, 0, 1]])
        return StrumZone(A @ fb.H, "auto")

    @staticmethod
    def from_clicks(pts):
        H = cv2.getPerspectiveTransform(np.float32(pts), UNIT_SQUARE.astype(np.float32))
        return StrumZone(H, "manual", np.asarray(pts).tolist())

    def to_uv(self, pts):
        return warp_points(self.H, pts)

    def to_image(self, uv):
        return warp_points(self.Hinv, uv)

    def draw(self, img, margin=config.STRUM_V_MARGIN):
        outer = self.to_image([[0, -margin], [1, -margin], [1, 1 + margin], [0, 1 + margin]])
        cv2.polylines(img, [outer.astype(np.int32)], True, (120, 120, 120), 1)
        for v, col in [(0.0, (0, 0, 255)), (1.0, (255, 0, 0)), (0.5, (0, 255, 255))]:
            a, b = self.to_image([[0, v], [1, v]])
            cv2.line(img, to_int(a), to_int(b), col, 2 if v != 0.5 else 1, cv2.LINE_AA)
        a = self.to_image([[0, 0]])[0]
        cv2.putText(img, "6", to_int(a), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        a = self.to_image([[0, 1]])[0]
        cv2.putText(img, "1", to_int(a), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    def warp_matrix(self, w, h, margin=config.STRUM_V_MARGIN):
        """이미지 -> 스트럼존 정류 영상(w x h) 변환 행렬 (배경차분용)"""
        S = np.array([[w, 0, 0], [0, h / (1 + 2 * margin), h * margin / (1 + 2 * margin)],
                      [0, 0, 1]], dtype=np.float64)
        return S @ self.H

    def to_dict(self):
        return {"mode": self.mode, "corners": self.corners}

    @staticmethod
    def from_dict(d, fb):
        if d and d.get("mode") == "manual" and d.get("corners"):
            return StrumZone.from_clicks(d["corners"])
        return StrumZone.from_fretboard(fb) if fb is not None else None


# =====================================================================
# Hough 기반 자동 검출
# =====================================================================
def _intersect(p1, d1, p2, d2):
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    t = np.linalg.solve(A, p2 - p1)
    return p1 + t[0] * d1


def _fit_line(segs):
    pts = np.concatenate([segs[:, :2], segs[:, 2:]], axis=0).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return np.array([x0, y0], dtype=np.float64), np.array([vx, vy], dtype=np.float64)


def detect_fretboard(frame, roi, nut_side="right", string6_top=True):
    """roi=(x,y,w,h): 너트~FAR_FRET 구간을 대략 감싼 박스.
    반환: (corners[4x2] 또는 None, 디버그 영상)"""
    x0, y0, w, h = [int(v) for v in roi]
    crop = frame[y0:y0 + h, x0:x0 + w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, config.CANNY_LO, config.CANNY_HI)
    dbg = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    # 프렛선은 짧고 줄에 의해 끊겨 있으므로 ROI 크기에 맞춰 최소 길이/투표수를 낮춘다
    short = max(10, int(0.3 * min(w, h)))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, min(config.HOUGH_THRESH, short),
                            minLineLength=min(config.HOUGH_MIN_LEN, short),
                            maxLineGap=config.HOUGH_MAX_GAP)
    if lines is None or len(lines) < 4:
        return None, dbg
    segs = lines.reshape(-1, 4).astype(np.float64)
    segs[:, [0, 2]] += x0
    segs[:, [1, 3]] += y0
    dx, dy = segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]
    ang = np.degrees(np.arctan2(dy, dx)) % 180.0
    length = np.hypot(dx, dy)

    # 길이 가중 각도 히스토그램의 최빈 방향 = 줄 방향
    hist, _ = np.histogram(ang, bins=60, range=(0, 180), weights=length)
    hist = hist + np.roll(hist, 1) + np.roll(hist, -1)
    theta = (np.argmax(hist) + 0.5) * 3.0
    diff = np.abs((ang - theta + 90) % 180 - 90)          # 0..90
    is_str = diff < 8
    is_fret = diff > 65
    if is_str.sum() < 2 or is_fret.sum() < 2:
        return None, dbg

    t = np.radians(theta)
    d = np.array([np.cos(t), np.sin(t)])
    n = np.array([-np.sin(t), np.cos(t)])
    mids = (segs[:, :2] + segs[:, 2:]) / 2

    # 줄: 법선 방향 오프셋의 양 끝 그룹 -> 지판 위/아래 가장자리 (6번줄/1번줄 근처)
    s_segs, s_off = segs[is_str], mids[is_str] @ n
    lo, hi = np.percentile(s_off, 3), np.percentile(s_off, 97)
    span = max(hi - lo, 1.0)
    top = _fit_line(s_segs[s_off <= lo + 0.12 * span])
    bot = _fit_line(s_segs[s_off >= hi - 0.12 * span])

    # 프렛: 줄 방향 위치의 양 끝 그룹 -> 너트 / FAR_FRET
    f_segs, f_pos = segs[is_fret], mids[is_fret] @ d
    order = np.argsort(f_pos)
    tol = 0.04 * max(f_pos.max() - f_pos.min(), 1.0)
    left = _fit_line(f_segs[f_pos <= f_pos[order[0]] + tol])
    right = _fit_line(f_segs[f_pos >= f_pos[order[-1]] - tol])

    for s in segs[is_str]:
        cv2.line(dbg, (int(s[0] - x0), int(s[1] - y0)), (int(s[2] - x0), int(s[3] - y0)), (0, 200, 255), 1)
    for s in segs[is_fret]:
        cv2.line(dbg, (int(s[0] - x0), int(s[1] - y0)), (int(s[2] - x0), int(s[3] - y0)), (255, 120, 0), 1)

    # 이미지 좌표에서 위쪽 줄선(y 작음) 판정
    if top[0] @ np.array([0, 1]) > bot[0] @ np.array([0, 1]):
        top, bot = bot, top
    # 왼쪽 프렛선(x 작음) 판정
    if left[0][0] > right[0][0]:
        left, right = right, left
    tl, tr = _intersect(*top, *left), _intersect(*top, *right)
    br, bl = _intersect(*bot, *right), _intersect(*bot, *left)
    if any(p is None for p in (tl, tr, br, bl)):
        return None, dbg
    s6 = (tl, tr) if string6_top else (bl, br)   # (왼, 오)
    s1 = (bl, br) if string6_top else (tl, tr)
    if nut_side == "left":
        corners = [s6[0], s6[1], s1[1], s1[0]]
    else:
        corners = [s6[1], s6[0], s1[0], s1[1]]
    return np.array(corners), dbg


# =====================================================================
# 캘리브레이션 상태 + 키 처리 (fretboard.py / main.py 공용)
# =====================================================================
class GeometryState:
    def __init__(self, nut_side="right"):
        self.calib = load_calib()
        self.nut_side = nut_side
        self.fb = Fretboard.from_dict(self.calib["fretboard"]) if "fretboard" in self.calib else None
        self.zone = StrumZone.from_dict(self.calib.get("strum_zone"), self.fb)
        self.tracking = False
        self.show_hough = False

    def save(self):
        self.calib = load_calib()           # 다른 단계에서 저장한 값(코드 템플릿 등) 보존
        if self.fb is not None:
            self.calib["fretboard"] = self.fb.to_dict()
        if self.zone is not None:
            self.calib["strum_zone"] = self.zone.to_dict()
        save_calib(self.calib)

    def handle_key(self, key, frame, win):
        """처리한 키면 True"""
        F = config.FAR_FRET
        if key == ord("f"):
            prompts = [FB_PROMPTS[0], FB_PROMPTS[1] % F, FB_PROMPTS[2] % F, FB_PROMPTS[3]]
            pts = collect_clicks(win, frame.copy(), 4, prompts)
            if pts is not None:
                self.fb = Fretboard(pts, F)
                if self.zone is None or self.zone.mode == "auto":
                    self.zone = StrumZone.from_fretboard(self.fb)
                self.save()
            return True
        if key == ord("a"):
            self.auto_detect(frame, win)
            return True
        if key == ord("z"):
            pts = collect_clicks(win, frame.copy(), 4, ZONE_PROMPTS)
            if pts is not None:
                self.zone = StrumZone.from_clicks(pts)
                self.save()
            return True
        if key == ord("x") and self.fb is not None:
            self.zone = StrumZone.from_fretboard(self.fb)
            self.save()
            return True
        if key == ord("t"):
            self.tracking = not self.tracking
            print(f"[fretboard] Hough 추적 {'ON' if self.tracking else 'OFF'}")
            return True
        if key == ord("h"):
            self.show_hough = not self.show_hough
            if not self.show_hough:
                cv2.destroyWindow("hough")
            return True
        return False

    def auto_detect(self, frame, win):
        draw_label(frame, "drag box: NUT ~ FRET%d, ENTER" % config.FAR_FRET, (10, 60))
        roi = cv2.selectROI(win, frame, showCrosshair=False)
        if roi[2] < 20 or roi[3] < 10:
            return
        corners, dbg = detect_fretboard(frame, roi, self.nut_side)
        cv2.imshow("hough", dbg)
        if corners is None:
            print("[fretboard] 자동 검출 실패 -> 'f' 키로 수동 4점 캘리브레이션 하세요")
            return
        cand = Fretboard(corners)
        vis = frame.copy()
        cand.draw(vis)
        draw_label(vis, "auto result  ENTER: accept  other: reject", (10, 30))
        show(win, vis)
        if cv2.waitKey(0) & 0xFF in (13, 10):
            self.fb = cand
            if self.zone is None or self.zone.mode == "auto":
                self.zone = StrumZone.from_fretboard(self.fb)
            self.save()

    def update_tracking(self, frame):
        """기타가 조금씩 움직일 때: 현재 지판 주변에서 Hough 재검출 -> 가까우면 EMA로 갱신"""
        if not self.tracking or self.fb is None:
            return
        x, y, w, h = cv2.boundingRect(self.fb.corners.astype(np.float32))
        mx, my = int(0.15 * w), int(0.6 * h)
        H, W = frame.shape[:2]
        x0, y0 = max(0, x - mx), max(0, y - my)
        roi = (x0, y0, min(W, x + w + mx) - x0, min(H, y + h + my) - y0)
        corners, dbg = detect_fretboard(frame, roi, self.nut_side)
        if self.show_hough:
            cv2.imshow("hough", dbg)
        if corners is None:
            return
        if np.max(np.linalg.norm(corners - self.fb.corners, axis=1)) < 0.25 * max(w, h):
            self.fb.set_corners(0.7 * self.fb.corners + 0.3 * corners)
            if self.zone is not None and self.zone.mode == "auto":
                self.zone = StrumZone.from_fretboard(self.fb)

    def draw(self, img):
        if self.fb is not None:
            self.fb.draw(img)
        if self.zone is not None:
            self.zone.draw(img)


HELP = "f:fretboard 4-click  a:auto(Hough)  z:strum zone 4-click  x:zone from fretboard  t:track  h:hough win  q:quit"


if __name__ == "__main__":
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--nut-side", choices=["left", "right"], default=None,
                    help="화면에서 너트(헤드) 쪽. 기본: 반전 안 하면 right, --mirror면 left")
    a = ap.parse_args()
    nut = a.nut_side or ("left" if a.mirror else "right")
    cap = open_capture(a.src)
    geo = GeometryState(nut)
    win = "fretboard"
    make_window(win)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if a.mirror:
            frame = cv2.flip(frame, 1)
        geo.update_tracking(frame)
        vis = frame.copy()
        geo.draw(vis)
        draw_label(vis, HELP, (10, vis.shape[0] - 15), scale=0.45)
        show(win, vis)
        if geo.fb is not None:
            rect = geo.fb.rectify(frame)
            for s in range(6):
                y = int(s / 5 * (config.RECT_H - 1))
                cv2.line(rect, (0, y), (config.RECT_W, y), (0, 200, 255), 1)
            for n in range(config.FAR_FRET + 1):
                xx = int(geo.fb.fret_to_x(n) * (config.RECT_W - 1))
                cv2.line(rect, (xx, 0), (xx, config.RECT_H), (255, 120, 0), 1)
            cv2.imshow("rectified fretboard", rect)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        geo.handle_key(key, frame, win) or window_key(win, key)
