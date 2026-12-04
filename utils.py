"""공통 유틸: 카메라/비디오 열기, 캘리브레이션 저장/로드, 마우스 클릭 수집, 좌표 변환."""
import json
import os

import cv2
import numpy as np

import config


def open_capture(source=None):
    """source: None/숫자 -> 웹캠 (camera.Camera: 최고 FPS 자동 선택 + 짧은 노출),
    문자열 -> 동영상 파일 (녹화본으로 반복 테스트할 때 편함)."""
    if source is None:
        source = config.CAM_INDEX
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    if isinstance(source, int):
        import sys
        from camera import Camera
        return Camera(source, probe="--probe-cam" in sys.argv)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"카메라/영상 열기 실패: {source}")
    return cap


def camera_key(cap, key):
    """웹캠이면 [ ] 노출, - = 게인 키 처리. 처리했으면 True"""
    return hasattr(cap, "handle_key") and cap.handle_key(key)


def camera_status(cap):
    return cap.status() if hasattr(cap, "status") else ""


def add_common_args(ap):
    ap.add_argument("--src", default=None, help="카메라 번호(기본 0) 또는 동영상 파일 경로")
    ap.add_argument("--mirror", action="store_true", help="화면 좌우 반전(셀카 모드)")
    ap.add_argument("--probe-cam", action="store_true", help="웹캠 최고 FPS 모드 다시 측정")
    return ap


# ---------------- 캘리브레이션 파일 ----------------
def load_calib():
    if os.path.exists(config.CALIB_PATH):
        with open(config.CALIB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_calib(calib):
    os.makedirs(os.path.dirname(config.CALIB_PATH), exist_ok=True)
    with open(config.CALIB_PATH, "w", encoding="utf-8") as f:
        json.dump(calib, f, ensure_ascii=False, indent=2)
    print(f"[calib] 저장: {config.CALIB_PATH}")


# ---------------- 좌표 변환 ----------------
def warp_points(H, pts):
    """pts: (N,2) -> (N,2), 3x3 호모그래피 적용"""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(H, dtype=np.float64)).reshape(-1, 2)


def to_int(p):
    return int(round(float(p[0]))), int(round(float(p[1])))


# ---------------- 마우스 클릭 수집 ----------------
def collect_clicks(win, frame, n, prompts):
    """화면에 n개 점을 순서대로 클릭받는다. ESC=취소(None), BACKSPACE=되돌리기."""
    pts = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            pts.append((x, y))

    cv2.setMouseCallback(win, on_mouse)
    while True:
        vis = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(vis, p, 6, (0, 255, 255), -1)
            cv2.putText(vis, str(i + 1), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255), 2)
        if len(pts) > 1:
            cv2.polylines(vis, [np.array(pts, np.int32)], len(pts) == n, (0, 255, 255), 1)
        msg = prompts[len(pts)] if len(pts) < n else "ENTER: OK   BACKSPACE: undo   ESC: cancel"
        draw_label(vis, msg, (10, 30), scale=0.7)
        show(win, vis)
        k = cv2.waitKey(20) & 0xFF
        if k == 27:
            cv2.setMouseCallback(win, lambda *a: None)
            return None
        if k == 8 and pts:
            pts.pop()
        if k in (13, 10) and len(pts) == n:
            cv2.setMouseCallback(win, lambda *a: None)
            return np.array(pts, dtype=np.float64)


# ---------------- 화면 표시 (크게 보기) ----------------
_WINDOWS = {}          # 창 이름 -> 처음 크기 맞췄는지


def make_window(win):
    """크기 조절 가능한 창 (WINDOW_NORMAL). 이미지를 늘려 보여줘도 마우스 좌표는 원본 프레임 기준으로 들어온다."""
    if win not in _WINDOWS:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        _WINDOWS[win] = False


def show(win, img):
    """cv2.imshow 대신 사용: 첫 프레임 때 창을 영상 크기(또는 config.DISPLAY_WIDTH)로 맞춘다.
    그 뒤에는 사용자가 창 모서리를 끌어서 자유롭게 크기 조절."""
    make_window(win)
    if not _WINDOWS[win]:
        h, w = img.shape[:2]
        dw = int(config.DISPLAY_WIDTH or w)
        cv2.resizeWindow(win, dw, int(round(h * dw / w)))
        if config.DISPLAY_FULLSCREEN:
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        _WINDOWS[win] = True
    cv2.imshow(win, img)


def window_key(win, key):
    """'w' = 전체화면 전환. 처리했으면 True"""
    if key != ord("w"):
        return False
    make_window(win)
    full = cv2.getWindowProperty(win, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)
    return True


def draw_label(img, text, org, scale=0.6, color=(255, 255, 255), bg=(0, 0, 0)):
    """배경 박스가 있는 글자 (OpenCV putText는 한글 불가 -> 화면 표시는 영어)"""
    (w, h), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = org
    cv2.rectangle(img, (x - 3, y - h - 5), (x + w + 3, y + b + 1), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
