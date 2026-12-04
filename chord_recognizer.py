"""2) 왼손 코드 인식 단계.

- MediaPipe 손가락 끝(검지~새끼)을 지판 호모그래피로 (연속 프렛 번호, 연속 줄 번호)로 변환
- 사용자가 각 코드 모양을 한 번씩 등록(템플릿) -> 입력한 진행 안의 후보 코드들 중에서만 최근접 분류
- 코드 진행 순서를 사전확률(prior)로 사용: 현재 코드/다음 코드에 가중치
- N프레임 연속 같은 결과일 때만 코드 변경 (깜빡임 방지)

단독 테스트 (먼저 fretboard.py로 지판 캘리브레이션 필요):
    python chord_recognizer.py --prog "G Em C D"
    1~9 : 해당 코드 모양 등록 (왼손으로 코드 잡고 누르면 20프레임 평균)
    n/p : 진행 위치 수동 이동,  q : 종료
"""
import argparse

import cv2
import numpy as np

import config
from chords import parse_progression, unique_in_order
from utils import draw_label, load_calib, save_calib


def fingertip_features(hand, fb):
    """(len(FINGERTIPS), 2) = 각 손가락 끝의 (프렛 번호, 줄 번호 6..1)"""
    return fb.to_fret_string(hand.pts[config.FINGERTIPS])


class ChordRecognizer:
    def __init__(self, progression, templates=None):
        self.prog = list(progression)
        self.cands = unique_in_order(self.prog)
        self.templates = {k: np.asarray(v, dtype=np.float64)
                          for k, v in (templates or {}).items() if k in self.cands}
        self.idx = 0                       # 진행에서 현재 위치
        self.current = self.prog[0]
        self._pending, self._count = None, 0
        self.probs = {}
        self._reg_name, self._reg_buf = None, []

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
        calib.setdefault("chord_templates", {})[name] = self.templates[name].tolist()
        save_calib(calib)
        print(f"[chord] '{name}' 등록 완료:\n{np.round(self.templates[name], 2)}")
        return name

    # ---------------- 분류 ----------------
    def classify(self, feat):
        """feat -> {코드: 확률} (사전확률 포함). 등록된 템플릿이 없으면 빈 dict"""
        names = [c for c in self.cands if c in self.templates]
        if feat is None or not names:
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


def draw_fingertips(img, hand, fb):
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

    geo = GeometryState("left" if a.mirror else "right")
    if geo.fb is None:
        raise SystemExit("지판 캘리브레이션이 없습니다. 먼저 python fretboard.py 실행 후 'f' 또는 'a'")
    rec = ChordRecognizer(prog, calib.get("chord_templates"))
    cap = open_capture(a.src)
    tracker = HandTracker()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if a.mirror:
            frame = cv2.flip(frame, 1)
        hands = tracker.process(frame)
        fret_hand, strum_hand = split_hands(hands, geo.fb, geo.zone)
        feat = fingertip_features(fret_hand, geo.fb) if fret_hand is not None else None
        rec.feed_register(feat)
        rec.update(feat)
        vis = frame.copy()
        geo.draw(vis)
        if fret_hand is not None:
            draw_hand(vis, fret_hand, (0, 255, 0))
            draw_fingertips(vis, fret_hand, geo.fb)
        if strum_hand is not None:
            draw_hand(vis, strum_hand, (255, 0, 255))
        rec.draw(vis)
        draw_label(vis, "1-9: register chord  n/p: prog step  q: quit", (10, vis.shape[0] - 15), 0.5)
        show("chord", vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if ord("1") <= key <= ord("9") and key - ord("1") < len(rec.cands):
            rec.start_register(rec.cands[key - ord("1")])
        elif key == ord("n"):
            rec.step(1)
        elif key == ord("p"):
            rec.step(-1)
        else:
            window_key("chord", key)
    tracker.close()
