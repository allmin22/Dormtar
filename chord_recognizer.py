"""2) 왼손 코드 인식 단계.

- 특징 좌표계 3가지 (config.CHORD_FRAME, 실행 중 'c' 키로 전환):
  * "hand3d" (기본): MediaPipe 3D 월드 랜드마크를 손에 붙은 3D 좌표계로 변환 (보는 각도 무관).
  * "hand"  : 화면 2D 랜드마크를 손 기준 좌표로 (손가락 뿌리관절 중심 원점, 손 크기 정규화).
              둘 다 지판 캘리브레이션 없이 동작: 기타가 움직이거나 손이 화면 어디로 가도 같은 코드 모양 = 같은 특징.
  * "board" : MediaPipe 손가락 끝(검지~새끼)을 지판 호모그래피로 (연속 프렛 번호, 연속 줄 번호)로 변환
- 사용자가 각 코드 모양을 한 번씩 등록(템플릿) -> 입력한 진행 안의 후보 코드들 중에서만 최근접 분류
- 코드 진행 순서를 사전확률(prior)로 사용: 현재 코드/다음 코드에 가중치
- N프레임 연속 같은 결과일 때만 코드 변경 (깜빡임 방지)

단독 테스트 (먼저 fretboard.py로 지판 캘리브레이션 필요):
    python chord_recognizer.py --prog "G Em C D"
    1~9 : 해당 코드 모양 등록 (왼손으로 코드 잡고 누르면 20프레임 평균)
    c   : 좌표계 전환 hand3d -> hand -> board
    n/p : 진행 위치 수동 이동,  q : 종료
    (hand 모드는 지판 캘리브레이션 없이 바로 됨. board 모드는 먼저 fretboard.py 로 'f' 또는 'a')
"""
import argparse

import cv2
import numpy as np

import config
from chords import parse_progression, unique_in_order
from utils import draw_label, load_calib, save_calib


# hand(2D) 템플릿 키를 바꾼 이유: 처음 버전은 y축 방향을 손목 위치로 정했는데, 넥을 감싼 왼손은
# 화면에서 손목이 뿌리관절 선과 거의 일직선이라 프레임마다 y축이 뒤집혔다 (등록된 G가 뒤집혀 저장됨) -> 버림
TEMPLATE_KEYS = {"board": "chord_templates", "hand": "chord_templates_hand2d",
                 "hand3d": "chord_templates_hand3d"}
FRAMES = ("hand3d", "hand", "board")


def fingertip_features(hand, fb):
    """(len(FINGERTIPS), 2) = 각 손가락 끝의 (프렛 번호, 줄 번호 6..1)"""
    return fb.to_fret_string(hand.pts[config.FINGERTIPS])


def _mirror_sign(nut_side):
    """너트가 화면 왼쪽(--mirror)이면 -1: 좌우반전해도 같은 특징값이 나오게 축 방향을 맞춤"""
    return -1.0 if nut_side == "left" else 1.0


def hand_frame(hand, nut_side="right"):
    """왼손 기준 2D 좌표계: (원점, x축, y축, 크기) 또는 손이 너무 작거나 옆으로 누웠으면 None.
    원점 = 손가락 뿌리관절(5,9,13,17) 중심 (손목보다 덜 꺾임)
    x축  = 새끼 뿌리(17) -> 검지 뿌리(5) 방향 (코드 잡는 손에서는 대략 너트 쪽, 넥과 나란함)
    y축  = x축을 고정 방향으로 90도 돌린 것 (너트가 오른쪽이면 x축이 → 일 때 y축 ↑)
           ※ 손목 방향으로 정하면 넥을 감싼 손에서 손목이 뿌리관절 선 위에 거의 겹쳐 부호가 뒤집힘
    크기 = (뿌리관절 폭 + 손목~중지뿌리 길이)/2"""
    P = hand.pts
    o = P[[5, 9, 13, 17]].mean(axis=0)
    ex = P[5] - P[17]
    width = float(np.linalg.norm(ex))
    length = float(np.linalg.norm(P[9] - P[0]))
    if width < config.HAND_MIN_SIZE_PX or width < 0.25 * length:
        return None
    ex = ex / width
    ey = _mirror_sign(nut_side) * np.array([ex[1], -ex[0]])
    return o, ex, ey, 0.5 * (width + length)


def hand_features(hand, nut_side="right"):
    """(len(HAND_FEAT_POINTS), 2): 손 기준 2D 좌표계에서 손끝/마디 위치 (지판 캘리브레이션 불필요)"""
    fr = hand_frame(hand, nut_side)
    if fr is None:
        return None
    o, ex, ey, size = fr
    q = hand.pts[config.HAND_FEAT_POINTS] - o
    return np.stack([q @ ex, q @ ey], axis=1) / size * config.HAND_FEAT_SCALE


def hand3d_frame(world, nut_side="right"):
    """MediaPipe 3D 월드 좌표에서 손 자체에 붙은 좌표계 (원점, 3x3 축 행렬[x;y;z], 크기).
    x = 새끼 뿌리 -> 검지 뿌리, y = 손목 -> 중지 뿌리 (x에 직교화), z = 손바닥 법선 (x × y).
    카메라가 손을 어느 각도에서 보든 같은 손 모양이면 같은 값 (2D 투영처럼 겹치거나 찌그러지지 않음)."""
    o = world[[5, 9, 13, 17]].mean(axis=0)
    ex = world[5] - world[17]
    width = float(np.linalg.norm(ex))
    v = world[9] - world[0]
    length = float(np.linalg.norm(v))
    if width < 1e-4 or length < 1e-4:
        return None
    ex = ex / width
    ey = v - (v @ ex) * ex
    n = float(np.linalg.norm(ey))
    if n < 1e-6:
        return None
    ey = ey / n
    ez = np.cross(ex, ey) * _mirror_sign(nut_side)
    return o, np.stack([ex, ey, ez]), 0.5 * (width + length)


def hand3d_features(hand, nut_side="right"):
    """(len(HAND_FEAT_POINTS), 3): 손 기준 3D 좌표계에서 손끝/마디 위치. 월드 좌표가 없으면 None"""
    if hand.world is None:
        return None
    fr = hand3d_frame(hand.world, nut_side)
    if fr is None:
        return None
    o, R, size = fr
    q = hand.world[config.HAND_FEAT_POINTS] - o
    return (q @ R.T) / size * config.HAND3D_FEAT_SCALE


def board_features(hand, fb):
    """지판 좌표 특징. 손끝이 지판 밖이면 None (엉뚱한 코드로 바뀌지 않고 현재 코드 유지)"""
    if fb is None:
        return None
    f = fingertip_features(hand, fb)
    (f0, f1), (s0, s1) = config.BOARD_FRET_RANGE, config.BOARD_STRING_RANGE
    if np.any((f[:, 0] < f0) | (f[:, 0] > f1) | (f[:, 1] < s0) | (f[:, 1] > s1)):
        return None
    return f


def chord_features(hand, fb=None, frame=None, nut_side="right"):
    """현재 좌표계(frame, 기본 config.CHORD_FRAME)로 왼손 특징 계산. 못 구하면 None"""
    if hand is None:
        return None
    frame = frame or config.CHORD_FRAME
    if frame == "board":
        return board_features(hand, fb)
    if frame == "hand3d":
        return hand3d_features(hand, nut_side)
    return hand_features(hand, nut_side)


def load_templates(calib, frame):
    return calib.get(TEMPLATE_KEYS[frame])


class ChordRecognizer:
    def __init__(self, progression, templates=None, frame="board"):
        """templates: frame 좌표계로 등록된 {코드: 특징} (calib 의 TEMPLATE_KEYS[frame])"""
        self.prog = list(progression)
        self.cands = unique_in_order(self.prog)
        self.frame = frame
        self.set_templates(templates)
        self.idx = 0                       # 진행에서 현재 위치
        self.current = self.prog[0]
        self._pending, self._count = None, 0
        self.probs = {}
        self._reg_name, self._reg_buf = None, []

    def set_templates(self, templates):
        self.templates = {k: np.asarray(v, dtype=np.float64)
                          for k, v in (templates or {}).items() if k in self.cands}

    def set_frame(self, frame):
        """좌표계 전환 (hand <-> board). 템플릿도 그 좌표계로 등록된 것으로 교체"""
        self.frame = frame
        self.set_templates(load_templates(load_calib(), frame))
        self._reg_name, self._reg_buf = None, []
        self._pending, self._count = None, 0
        self.probs = {}

    def toggle_frame(self, allow_board=True):
        """hand3d -> hand -> board -> ... (지판 캘리브 없으면 board 건너뜀)"""
        frames = [f for f in FRAMES if allow_board or f != "board"]
        i = frames.index(self.frame) if self.frame in frames else -1
        self.set_frame(frames[(i + 1) % len(frames)])
        print(f"[chord] 좌표계: {self.frame}")
        return self.frame

    # ---------------- 진행 위치 ----------------
    def expected_next(self):
        return self.prog[(self.idx + 1) % len(self.prog)]

    def step(self, k=1):
        self.idx = (self.idx + k) % len(self.prog)
        self.current = self.prog[self.idx]

    def _advance_to(self, chord):
        """진행에서 현재 위치 이후 가장 가까운 chord 위치로 이동"""
        n = len(self.prog)
        for k in range(1, n + 1):
            if self.prog[(self.idx + k) % n] == chord:
                self.idx = (self.idx + k) % n
                return

    # ---------------- 등록 ----------------
    def start_register(self, name):
        self._reg_name, self._reg_buf = name, []
        print(f"[chord] '{name}' 등록 시작: 코드 모양 유지하세요...")

    @property
    def registering(self):
        return self._reg_name

    def feed_register(self, feat):
        """등록 중이면 프레임 누적, 완료 시 템플릿 저장하고 이름 반환"""
        if self._reg_name is None or feat is None:
            return None
        self._reg_buf.append(feat)
        if len(self._reg_buf) < config.REGISTER_FRAMES:
            return None
        name = self._reg_name
        self.templates[name] = np.median(np.stack(self._reg_buf), axis=0)
        self._reg_name = None
        calib = load_calib()
        calib.setdefault(TEMPLATE_KEYS[self.frame], {})[name] = self.templates[name].tolist()
        save_calib(calib)
        print(f"[chord] '{name}' 등록 완료 ({self.frame}):\n{np.round(self.templates[name], 2)}")
        return name

    # ---------------- 분류 ----------------
    def classify(self, feat):
        """feat -> {코드: 확률} (사전확률 포함). 등록된 템플릿이 없으면 빈 dict"""
        if feat is None:
            return {}
        # 특징점 설정(HAND_FEAT_POINTS)을 바꾼 뒤의 옛 템플릿은 모양이 달라서 제외 -> 다시 등록
        names = [c for c in self.cands if c in self.templates and self.templates[c].shape == feat.shape]
        if not names:
            return {}
        cost = np.array([np.linalg.norm(feat - self.templates[c], axis=1).mean() for c in names])
        cur, nxt = self.prog[self.idx], self.expected_next()
        n_other = max(len(names) - (cur in names) - (nxt in names and nxt != cur), 1)
        prior = []
        for c in names:
            if c == cur and c == nxt:
                prior.append(config.PRIOR_CURRENT + config.PRIOR_NEXT)
            elif c == cur:
                prior.append(config.PRIOR_CURRENT)
            elif c == nxt:
                prior.append(config.PRIOR_NEXT)
            else:
                prior.append(max(1.0 - config.PRIOR_CURRENT - config.PRIOR_NEXT, 0.02) / n_other)
        logit = -cost / config.CHORD_TEMPERATURE + np.log(np.array(prior))
        p = np.exp(logit - logit.max())
        p /= p.sum()
        self.last_cost = dict(zip(names, cost))
        return dict(zip(names, p))

    def update(self, feat):
        """매 프레임 호출. 현재 확정된 코드 이름을 반환."""
        self.probs = self.classify(feat)
        if not self.probs:
            return self.current
        best = max(self.probs, key=self.probs.get)
        if best == self.current:
            self._pending, self._count = None, 0
        elif best == self._pending:
            self._count += 1
            if self._count >= config.CHORD_STABLE_FRAMES:
                self.current = best
                if self.prog[self.idx] != best:
                    self._advance_to(best)
                self._pending, self._count = None, 0
        else:
            self._pending, self._count = best, 1
        return self.current

    def draw(self, img, org=(10, 60)):
        x, y = org
        line = "  ".join(f"[{c}]" if i == self.idx else c for i, c in enumerate(self.prog))
        draw_label(img, "PROG: " + line, (x, y))
        draw_label(img, f"CHORD: {self.current}", (x, y + 40), scale=1.1, color=(0, 255, 0))
        cv2.putText(img, f"frame: {self.frame} (c)", (x + 200, y + 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
        for i, c in enumerate(self.cands):
            p = self.probs.get(c, 0.0)
            yy = y + 75 + i * 22
            reg = "" if c in self.templates else " (not registered)"
            cv2.rectangle(img, (x, yy - 12), (x + int(150 * p), yy + 4), (0, 200, 0), -1)
            cv2.putText(img, f"{i + 1}:{c} {p:.2f}{reg}", (x + 155, yy), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if self._reg_name:
            draw_label(img, f"REGISTERING {self._reg_name}: {len(self._reg_buf)}/"
                            f"{config.REGISTER_FRAMES}", (x, y + 80 + 22 * len(self.cands)),
                       color=(0, 0, 255))


def draw_hand_frame(img, hand, nut_side="right"):
    """hand 모드 좌표계 표시: 원점(뿌리관절 중심) + x축(검지 쪽, 노랑) + y축(하늘)"""
    fr = hand_frame(hand, nut_side)
    if fr is None:
        draw_label(img, "hand too small / sideways", tuple(hand.pts[0].astype(int)), 0.45,
                   color=(0, 0, 255))
        return
    o, ex, ey, size = fr
    L = 0.6 * size
    cv2.arrowedLine(img, tuple(o.astype(int)), tuple((o + L * ex).astype(int)), (0, 255, 255), 2,
                    tipLength=0.2)
    cv2.arrowedLine(img, tuple(o.astype(int)), tuple((o + L * ey).astype(int)), (255, 255, 0), 2,
                    tipLength=0.2)
    for p in hand.pts[config.HAND_FEAT_POINTS]:
        cv2.circle(img, tuple(p.astype(int)), 5, (0, 0, 255), -1)


def draw_fingertips(img, hand, fb, frame="board", nut_side="right"):
    if frame in ("hand", "hand3d"):
        if frame == "hand3d" and hand.world is None:
            draw_label(img, "no 3D landmarks", tuple(hand.pts[0].astype(int)), 0.45, color=(0, 0, 255))
            return
        draw_hand_frame(img, hand, nut_side)
        return
    if fb is None:
        return
    feats = fingertip_features(hand, fb)
    for i, (p, fs) in enumerate(zip(hand.pts[config.FINGERTIPS], feats)):
        cv2.circle(img, tuple(p.astype(int)), 6, (0, 0, 255), -1)
        cv2.putText(img, f"{fs[0]:.1f}/{fs[1]:.1f}", (int(p[0]) + 6, int(p[1]) - 6 - 12 * (i % 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)


if __name__ == "__main__":
    from fretboard import GeometryState
    from hands import HandTracker, draw_hand, split_hands
    from utils import add_common_args, open_capture, show, window_key

    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--prog", default=None, help='예: "G Em C D"')
    a = ap.parse_args()
    calib = load_calib()
    prog = parse_progression(a.prog or calib.get("progression") or input("코드 진행 입력: "))
    calib["progression"] = " ".join(prog)
    save_calib(calib)

    nut = "left" if a.mirror else "right"
    geo = GeometryState(nut)
    frame_mode = config.CHORD_FRAME
    if frame_mode == "board" and geo.fb is None:
        print("※ board 모드인데 지판 캘리브레이션이 없어 hand 모드로 시작합니다 (fretboard.py 에서 'f'/'a')")
        frame_mode = "hand"
    rec = ChordRecognizer(prog, load_templates(calib, frame_mode), frame_mode)
    cap = open_capture(a.src)
    tracker = HandTracker()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if a.mirror:
            frame = cv2.flip(frame, 1)
        hands = tracker.process(frame)
        geo.update_tracking(frame, hands)
        fret_hand, strum_hand = split_hands(hands, geo.fb, geo.zone, nut)
        feat = chord_features(fret_hand, geo.fb, rec.frame, nut)
        rec.feed_register(feat)
        rec.update(feat)
        vis = frame.copy()
        geo.draw(vis)
        if fret_hand is not None:
            draw_hand(vis, fret_hand, (0, 255, 0))
            draw_fingertips(vis, fret_hand, geo.fb, rec.frame, nut)
        if strum_hand is not None:
            draw_hand(vis, strum_hand, (255, 0, 255))
        rec.draw(vis)
        draw_label(vis, "1-9: register chord  c: hand/board frame  n/p: prog step  q: quit", (10, vis.shape[0] - 15), 0.5)
        show("chord", vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if ord("1") <= key <= ord("9") and key - ord("1") < len(rec.cands):
            rec.start_register(rec.cands[key - ord("1")])
        elif key == ord("c"):
            rec.toggle_frame(allow_board=geo.fb is not None)
        elif key == ord("n"):
            rec.step(1)
        elif key == ord("p"):
            rec.step(-1)
        else:
            window_key("chord", key)
    tracker.close()
