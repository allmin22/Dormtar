"""3) 오른손 스트럼 단계.

- 오른손 기준점(config.STRUM_POINT, 기본 = 엄지끝·검지끝 중간 노란점)을 스트럼존 좌표 (u, v)로 변환
    v = 0 : 6번줄 선(빨강),  v = 1 : 1번줄 선(파랑)
- [기본: STRUM_TRIGGER="line"] 판정선 방식
    노란점이 빨간선보다 STRUM_LINE_OFFSET 위로 넘어가면 업, 파란선보다 STRUM_LINE_OFFSET 아래로 넘어가면 다운.
    선까지 안 가고 돌아오면 무음. 같은 방향이 다시 울리려면 중앙선을 반대로 지나야 함.
- [STRUM_TRIGGER="center"] 이전 방식 (아래 설명)
- 프레임 간 '중앙선(v=0.5) 기준 어느 쪽에 있는지'가 바뀌면(side change) 스트럼 후보
    v 증가 = 다운스트로크(6->1번줄), v 감소 = 업스트로크
    30fps에서는 한 프레임에 손이 6번줄 위 -> 1번줄 아래로 한 번에 넘어가도 side change로 잡힘
- 후보가 진짜 스트럼이 되려면
    * 속도: 다운 >= STRUM_VEL_THRESH, 업 >= STRUM_UP_VEL_THRESH (업을 더 높게 = 손 되돌리기 무시)
    * 이동거리: 이번 스트로크가 시작된 곳부터 STRUM_MIN_TRAVEL 이상 (작은 흔들림 무시)
    * 방향 모드: STRUM_MODE="down" 이면 업은 무음
    * 디바운스 80~100ms
  세기 = 이번 스트로크의 최고 속도
- 손을 잠깐(STRUM_LOST_HOLD_S) 놓쳐도 상태 유지: 빠른 스트럼은 모션블러로 손이 사라지는 일이 많은데,
  다시 잡혔을 때 중앙선 반대편이면 그 사이에 지나간 스트럼으로 처리
- 손을 놓치면 스트럼존 주변만 잘라서 재탐색 (find_strum_hand, config.HAND_ROI_RESCUE)
- (백업) 손이 안 잡힐 때 스트럼존 안 배경차분(MOG2) 전경 무게중심으로 같은 로직 수행

단독 테스트 (지판/스트럼존 캘리브레이션 필요):
    python strum.py               # 이벤트 로그 + 화면 표시
    python strum.py --sound       # 실제 기타 소리까지 (코드는 G 고정, 또는 --chord)
    b: 배경차분 백업 on/off,  o: 방향 모드(both/down) 전환,  q: 종료
"""
import argparse
import time

import cv2
import numpy as np

import config
from utils import draw_label, to_int


class StrumEvent:
    def __init__(self, t, direction, speed, velocity, source):
        self.t = t
        self.direction = direction    # 'down' / 'up'
        self.speed = speed            # |dv/dt| (줄간 정규화 단위/초)
        self.velocity = velocity      # MIDI 1~127
        self.source = source          # 'hand' / 'bgsub'

    def __repr__(self):
        return (f"Strum({self.direction}, speed={self.speed:.1f}, vel={self.velocity}, "
                f"src={self.source})")


def speed_to_velocity(speed, thresh=None):
    thresh = config.STRUM_VEL_THRESH if thresh is None else thresh
    a = (speed - thresh) / max(config.STRUM_VEL_MAX - thresh, 1e-6)
    return int(np.clip(50 + 77 * a, 50, 127))


STRUM_MODES = ("both", "down")


class StrumDetector:
    def __init__(self, source="hand", mode=None, trigger=None):
        self.source = source
        self.mode = mode or config.STRUM_MODE
        self.trigger = trigger or config.STRUM_TRIGGER     # "line" / "center"
        self.reset()
        self.last_event_t = -1e9
        self.history = []             # (t, v) 디버그용 궤적
        self.last_reject = ""         # 디버그: 마지막으로 무시된 후보와 이유

    def reset(self):
        self.prev = None              # (t, u, v)
        self.side = 0                 # -1: 6번줄 쪽, +1: 1번줄 쪽, 0: 미정
        self.vel = 0.0
        self.lost_since = None
        self.stroke_dir = 0           # 현재 스트로크 방향 (+1 다운, -1 업)
        self.stroke_start_v = None
        self.stroke_peak = 0.0
        self.armed = {"down": False, "up": False}   # line 방식: 해당 방향이 울릴 준비가 됐는지

    def cycle_mode(self):
        self.mode = STRUM_MODES[(STRUM_MODES.index(self.mode) + 1) % len(STRUM_MODES)] \
            if self.mode in STRUM_MODES else STRUM_MODES[0]
        return self.mode

    def update(self, uv, t=None):
        """uv: (u, v) 또는 None(손 없음). 스트럼이면 StrumEvent 반환."""
        t = time.perf_counter() if t is None else t
        if uv is None:
            # 짧게 놓친 건 모션블러일 가능성이 높다 -> 상태 유지
            if self.prev is not None:
                if self.lost_since is None:
                    self.lost_since = t
                if t - self.lost_since > config.STRUM_LOST_HOLD_S:
                    self.reset()
            return None
        u, v = float(uv[0]), float(uv[1])
        if config.STRUM_INVERT:
            v = 1.0 - v
        m = config.STRUM_V_MARGIN
        in_zone = -0.25 <= u <= 1.25 and -m - 0.5 <= v <= 1 + m + 0.5
        self.history = (self.history + [(t, v)])[-60:]
        if not in_zone:
            self.reset()
            return None
        self.lost_since = None
        event = None
        if self.prev is not None:
            pv = self.prev[2]
            dt = max(t - self.prev[0], 1e-3)
            inst = (v - pv) / dt
            self.vel = config.VEL_EMA * inst + (1 - config.VEL_EMA) * self.vel
            # 스트로크 추적: 움직이는 방향이 바뀌면 새 스트로크 시작
            d = 1 if inst > 0.5 else (-1 if inst < -0.5 else 0)
            if d != 0 and d != self.stroke_dir:
                self.stroke_dir, self.stroke_start_v, self.stroke_peak = d, pv, 0.0
            if d != 0:
                self.stroke_peak = max(self.stroke_peak, abs(inst), abs(self.vel))
            if self.trigger == "line":
                event = self._line_update(t, v, inst)
                self.prev = (t, u, v)
                return event
            # 히스테리시스 있는 side 판정
            hb = config.STRUM_DEADBAND
            new_side = -1 if v < 0.5 - hb else (1 if v > 0.5 + hb else self.side)
            if self.side != 0 and new_side != self.side:
                event = self._candidate(t, v, inst, "down" if new_side > self.side else "up")
            self.side = new_side
        else:
            self.side = -1 if v < 0.5 else 1
            self.armed = {"down": v < 0.5, "up": v > 0.5}
        self.prev = (t, u, v)
        return event

    def _line_update(self, t, v, inst):
        """line 방식: 판정선(빨간선 위 / 파란선 아래)을 넘으면 스트럼.
        같은 방향이 다시 울리려면 노란점이 중앙선을 반대편으로 지나가야 한다(재장전)."""
        if v < 0.5:
            self.armed["down"] = True
        if v > 0.5:
            self.armed["up"] = True
        off = config.STRUM_LINE_OFFSET
        direction = "down" if v > 1 + off else ("up" if v < -off else None)
        if direction is None or not self.armed[direction]:
            return None
        self.armed[direction] = False
        speed = max(abs(self.vel), abs(inst), self.stroke_peak)
        reason = None
        if self.mode == "down" and direction == "up":
            reason = "down-only mode"
        elif speed < config.STRUM_LINE_MIN_VEL:
            reason = f"slow {speed:.1f}<{config.STRUM_LINE_MIN_VEL:.1f}"
        elif t - self.last_event_t < config.STRUM_DEBOUNCE_S:
            reason = "debounce"
        if reason:
            self.last_reject = f"{direction} ignored: {reason}"
            return None
        self.last_event_t = t
        self.last_reject = ""
        return StrumEvent(t, direction, speed, speed_to_velocity(speed, config.STRUM_LINE_MIN_VEL),
                          self.source)

    def _candidate(self, t, v, inst, direction):
        # 한 프레임에 크게 건너뛰는 경우 EMA가 덜 따라오므로 순간속도도 같이 본다
        speed = max(abs(self.vel), abs(inst))
        sign = 1 if direction == "down" else -1
        start = self.stroke_start_v if self.stroke_dir == sign and self.stroke_start_v is not None \
            else self.prev[2]
        travel = abs(v - start)
        thresh = config.STRUM_VEL_THRESH if direction == "down" else config.STRUM_UP_VEL_THRESH
        reason = None
        if self.mode == "down" and direction == "up":
            reason = "down-only mode"
        elif speed < thresh:
            reason = f"slow {speed:.1f}<{thresh:.1f}"
        elif travel < config.STRUM_MIN_TRAVEL:
            reason = f"short {travel:.2f}<{config.STRUM_MIN_TRAVEL:.2f}"
        elif t - self.last_event_t < config.STRUM_DEBOUNCE_S:
            reason = "debounce"
        if reason:
            self.last_reject = f"{direction} ignored: {reason}"
            return None
        peak = max(speed, self.stroke_peak)
        self.last_event_t = t
        self.last_reject = ""
        return StrumEvent(t, direction, peak, speed_to_velocity(peak, thresh), self.source)


def zone_roi(zone, frame_shape, pad=None):
    """스트럼존(+여유) 을 감싸는 이미지 사각형 (x0, y0, x1, y1)"""
    pad = config.HAND_ROI_PAD if pad is None else pad
    m = config.STRUM_V_MARGIN
    c = zone.to_image([[0, -m], [1, -m], [1, 1 + m], [0, 1 + m]])
    (x0, y0), (x1, y1) = c.min(axis=0), c.max(axis=0)
    s = max(x1 - x0, y1 - y0)
    px, py = pad * s / 2, pad * s / 2
    H, W = frame_shape[:2]
    return (int(max(0, x0 - px)), int(max(0, y0 - py)),
            int(min(W, x1 + px)), int(min(H, y1 + py)))


def check_zone_orientation(zone):
    """보통 자세(기타를 안고 카메라가 앞에서 봄)에서는 6번줄이 화면 위쪽에 있다.
    반대면 스트럼존을 1번줄부터 찍었을 가능성이 높아서 다운/업이 뒤바뀐다 -> 경고."""
    (_, y6), (_, y1) = zone.to_image([[0.5, 0.0], [0.5, 1.0]])
    flipped = y6 > y1
    if flipped != config.STRUM_INVERT:
        print("※ 스트럼존의 6번줄 선(빨강)이 1번줄 선(파랑)보다 화면 아래에 있습니다. "
              "다운/업이 반대로 나오면 'z'로 6번줄부터 다시 찍거나 config.STRUM_INVERT 를 바꾸세요.")
    return not flipped


def draw_trigger_lines(img, zone, det):
    """line 방식 판정선을 영상 위에 굵게 표시: 빨간선 위 = UP 선, 파란선 아래 = DOWN 선"""
    if det.trigger != "line":
        return
    off = config.STRUM_LINE_OFFSET
    for v, col, name in [(-off, (0, 0, 255), "UP"), (1 + off, (255, 0, 0), "DOWN")]:
        a, b = zone.to_image([[-0.1, v], [1.1, v]])
        cv2.line(img, to_int(a), to_int(b), col, 3, cv2.LINE_AA)
        cv2.putText(img, name, (to_int(b)[0] + 6, to_int(b)[1] + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, col, 2)


def strum_uv(hand, zone):
    return zone.to_uv([hand.strum_point()])[0]


def find_strum_hand(tracker, frame, strum_hand, zone):
    """오른손을 놓쳤으면 스트럼존 주변만 잘라서 다시 찾는다.
    반환: (hand 또는 None, rescued 여부)"""
    if strum_hand is not None or zone is None or not config.HAND_ROI_RESCUE:
        return strum_hand, False
    h = tracker.process_roi(frame, zone_roi(zone, frame.shape))
    if h is None:
        return None, False
    u, v = strum_uv(h, zone)
    m = config.STRUM_V_MARGIN
    if -0.25 <= u <= 1.25 and -m - 0.5 <= v <= 1 + m + 0.5:
        return h, True
    return None, False


class BgSubStrum:
    """백업: 스트럼존 정류 영상에서 MOG2 배경차분 -> 가장 큰 전경 덩어리의 무게중심 v"""

    def __init__(self, w=160, h=160):
        self.w, self.h = w, h
        self.mog = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25,
                                                      detectShadows=False)
        self.det = StrumDetector("bgsub")
        self.mask = None

    def update(self, frame, zone, t=None, learn=True):
        M = zone.warp_matrix(self.w, self.h)
        warped = cv2.warpPerspective(frame, M, (self.w, self.h))
        mask = self.mog.apply(warped, learningRate=-1 if learn else 0)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        self.mask = mask
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
        if n <= 1:
            return self.det.update(None, t)
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[i, cv2.CC_STAT_AREA] < config.BGSUB_MIN_AREA * self.w * self.h:
            return self.det.update(None, t)
        cx, cy = cents[i]
        m = config.STRUM_V_MARGIN
        u = cx / self.w
        v = cy / self.h * (1 + 2 * m) - m
        return self.det.update((u, v), t)


def draw_strum_debug(img, det, last_event, org):
    """v 궤적 미니 그래프 + 마지막 이벤트"""
    x0, y0, W, H = org[0], org[1], 220, 90
    cv2.rectangle(img, (x0, y0), (x0 + W, y0 + H), (40, 40, 40), -1)
    m = config.STRUM_V_MARGIN

    def ymap(v):
        return int(y0 + H * (v + m) / (1 + 2 * m))

    for v, col in [(0, (0, 0, 255)), (1, (255, 0, 0)), (0.5, (0, 255, 255))]:
        cv2.line(img, (x0, ymap(v)), (x0 + W, ymap(v)), col, 1)
    if det.trigger == "line":             # 판정선 (굵게)
        off = config.STRUM_LINE_OFFSET
        cv2.line(img, (x0, ymap(-off)), (x0 + W, ymap(-off)), (0, 0, 255), 3)
        cv2.line(img, (x0, ymap(1 + off)), (x0 + W, ymap(1 + off)), (255, 0, 0), 3)
    hist = det.history[-W // 4:]
    for i in range(1, len(hist)):
        cv2.line(img, (x0 + 4 * (i - 1), ymap(np.clip(hist[i - 1][1], -m, 1 + m))),
                 (x0 + 4 * i, ymap(np.clip(hist[i][1], -m, 1 + m))), (255, 255, 255), 1)
    txt = f"vel {det.vel:+.1f}  {det.trigger}/{det.mode}"
    if last_event is not None and time.perf_counter() - last_event.t < 0.4:
        down = last_event.direction == "down"
        col = (0, 255, 0) if down else (255, 0, 255)
        cv2.rectangle(img, (x0, y0), (x0 + W, y0 + H), col, 3)
        # 큰 화살표: 다운 = 아래(1번줄 쪽), 업 = 위
        cx = x0 - 40
        a, b = (y0 + 10, y0 + H - 10) if down else (y0 + H - 10, y0 + 10)
        cv2.arrowedLine(img, (cx, a), (cx, b), col, 6, tipLength=0.35)
        draw_label(img, f"{last_event.direction.upper()} v={last_event.velocity}",
                   (x0, y0 + H + 45), 0.7, color=col)
    draw_label(img, txt, (x0, y0 + H + 20), 0.5)
    if det.last_reject:
        draw_label(img, det.last_reject, (x0, y0 + H + 70), 0.45, color=(150, 150, 150))


if __name__ == "__main__":
    from fretboard import GeometryState
    from hands import HandTracker, draw_hand, split_hands
    from utils import add_common_args, camera_key, camera_status, open_capture, show, window_key

    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--sound", action="store_true")
    ap.add_argument("--chord", default="G")
    a = ap.parse_args()
    geo = GeometryState("left" if a.mirror else "right")
    if geo.zone is None:
        raise SystemExit("스트럼존이 없습니다. 먼저 python fretboard.py 에서 'f'(지판) 또는 'z'(스트럼존)")
    synth = None
    if a.sound:
        from sound import make_synth
        synth = make_synth()
    cap = open_capture(a.src)
    check_zone_orientation(geo.zone)
    tracker = HandTracker()
    det, bg = StrumDetector(), BgSubStrum()
    use_bg, last = False, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if a.mirror:
            frame = cv2.flip(frame, 1)
        t = time.perf_counter()
        hands = tracker.process(frame)
        geo.update_tracking(frame, hands)          # 지판 추적 -> 스트럼존도 같이 이동 (STRUM_ZONE_FOLLOW)
        _, strum_hand = split_hands(hands, geo.fb, geo.zone) if geo.fb is not None else (None, None)
        if geo.fb is None and hands:      # 지판 없이 스트럼존만 있을 때: 존에 가까운 손
            strum_hand = min(hands, key=lambda h: abs(strum_uv(h, geo.zone)[1] - 0.5))
        strum_hand, rescued = find_strum_hand(tracker, frame, strum_hand, geo.zone)
        uv = strum_uv(strum_hand, geo.zone) if strum_hand is not None else None
        ev = det.update(uv, t)
        ev_bg = bg.update(frame, geo.zone, t, learn=strum_hand is None) if use_bg else None
        if ev is None and strum_hand is None and ev_bg is not None:
            ev = ev_bg
        if ev is not None:
            last = ev
            print(ev)
            if synth:
                synth.strum(a.chord, ev.direction, ev.velocity)
        vis = frame.copy()
        geo.draw(vis)
        draw_trigger_lines(vis, geo.zone, det)
        if strum_hand is not None:
            draw_hand(vis, strum_hand, (0, 165, 255) if rescued else (255, 0, 255))
            cv2.circle(vis, tuple(strum_hand.strum_point().astype(int)), 8, (0, 255, 255), -1)
        draw_strum_debug(vis, det, last, (vis.shape[1] - 240, 20))
        draw_label(vis, f"b: bg-sub [{'ON' if use_bg else 'OFF'}]  o: mode [{det.mode}]  q: quit",
                   (10, vis.shape[0] - 15), 0.5)
        draw_label(vis, camera_status(cap) + "   [ ] exposure  - = gain", (10, 25), 0.5)
        show("strum", vis)
        if use_bg and bg.mask is not None:
            cv2.imshow("bgsub mask", bg.mask)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        camera_key(cap, key) or window_key("strum", key)
        if key == ord("b"):
            use_bg = not use_bg
        if key == ord("o"):
            bg.det.mode = det.cycle_mode()
            print("스트럼 모드:", det.mode)
    tracker.close()
    if synth:
        synth.close()
