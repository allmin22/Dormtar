"""전체 통합: 지판/스트럼존 -> 왼손 코드 인식 -> 오른손 스트럼 -> 기타 소리.

실행:
    python main.py --prog "G Em C D"
    python main.py --prog "G Em C D" --mirror     # 셀카처럼 좌우반전해서 보고 싶을 때
    python main.py --src my_test.mp4              # 녹화 영상으로 테스트

키:
    f / a : 지판 캘리브레이션 (4점 클릭 / Hough 자동)
    z / x : 스트럼존 (4점 클릭 / 지판에서 자동)
    t     : 지판 Hough 추적 on/off     h : Hough 디버그 창
    1~9   : 코드 모양 등록 (진행에 나온 순서)
    n / p : 진행 위치 수동 이동
    SPACE / u : 키보드로 다운 / 업 스트럼 (소리 테스트)
    m     : 뮤트(울림 끊기)           b : 배경차분 백업 on/off
    [ / ] : 카메라 노출 짧게/길게 (짧을수록 모션블러 ↓, 어두워짐)  0 : 자동 노출  - / = : 게인
    o     : 스트럼 방향 모드 전환 (both = 다운+업 / down = 다운만)
    w     : 전체화면 전환             d     : 디버그 오버레이 on/off     q / ESC : 종료
"""
import argparse
import time

import cv2

from chord_recognizer import ChordRecognizer, draw_fingertips, fingertip_features
from chords import parse_progression
from fretboard import GeometryState
from hands import HandTracker, draw_hand, split_hands
from sound import make_synth
from strum import (BgSubStrum, StrumDetector, StrumEvent, check_zone_orientation, draw_strum_debug,
                   find_strum_hand, draw_trigger_lines, strum_uv)
from utils import (add_common_args, camera_key, camera_status, draw_label, load_calib, make_window,
                   open_capture, save_calib, show, window_key)


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--prog", default=None, help='코드 진행, 예: "G Em C D"')
    ap.add_argument("--nut-side", choices=["left", "right"], default=None)
    a = ap.parse_args()

    # ---------- 0) 셋업: 코드 진행 입력 ----------
    calib = load_calib()
    text = a.prog or calib.get("progression")
    if not text:
        text = input("코드 진행을 입력하세요 (예: G Em C D): ")
    prog = parse_progression(text)
    calib["progression"] = " ".join(prog)
    save_calib(calib)
    print("코드 진행:", prog)

    geo = GeometryState(a.nut_side or ("left" if a.mirror else "right"))
    rec = ChordRecognizer(prog, calib.get("chord_templates"))
    missing = [c for c in rec.cands if c not in rec.templates]
    if geo.fb is None:
        print("※ 지판 캘리브레이션이 없습니다: 'f'(4점 클릭) 또는 'a'(Hough 자동)")
    if missing:
        print(f"※ 등록 안 된 코드 {missing}: 왼손으로 잡고 숫자키 "
              + ", ".join(f"{rec.cands.index(c) + 1}={c}" for c in missing))

    if geo.zone is not None:
        check_zone_orientation(geo.zone)
    synth = make_synth()
    cap = open_capture(a.src)
    tracker = HandTracker()
    det, bg = StrumDetector(), BgSubStrum()
    use_bg, show_dbg = False, True
    last_ev = None
    win = "air guitar"
    make_window(win)
    fps, t_prev = 0.0, time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if a.mirror:
            frame = cv2.flip(frame, 1)
        t = time.perf_counter()

        # ---------- 1) 지판 / 스트럼존 ----------
        geo.update_tracking(frame)
        hands = tracker.process(frame)
        fret_hand, strum_hand = split_hands(hands, geo.fb, geo.zone)

        # ---------- 2) 왼손 코드 ----------
        feat = fingertip_features(fret_hand, geo.fb) if fret_hand is not None else None
        rec.feed_register(feat)
        chord = rec.update(feat)

        # ---------- 3) 오른손 스트럼 ----------
        ev = None
        rescued = False
        if geo.zone is not None:
            strum_hand, rescued = find_strum_hand(tracker, frame, strum_hand, geo.zone)
            uv = strum_uv(strum_hand, geo.zone) if strum_hand is not None else None
            ev = det.update(uv, t)
            if use_bg:
                ev_bg = bg.update(frame, geo.zone, t, learn=strum_hand is None)
                if ev is None and strum_hand is None:
                    ev = ev_bg

        # ---------- 4) 소리 ----------
        if ev is not None:
            synth.strum(chord, ev.direction, ev.velocity)
            last_ev = ev
            print(f"{chord:6s} {ev}")

        # ---------- 화면 ----------
        vis = frame.copy()
        if show_dbg:
            geo.draw(vis)
            if geo.zone is not None:
                draw_trigger_lines(vis, geo.zone, det)
            if fret_hand is not None:
                draw_hand(vis, fret_hand, (0, 255, 0))
                if geo.fb is not None:
                    draw_fingertips(vis, fret_hand, geo.fb)
            if strum_hand is not None:
                # 주황 = 스트럼존 확대 재탐색으로 찾은 손
                draw_hand(vis, strum_hand, (0, 165, 255) if rescued else (255, 0, 255))
                cv2.circle(vis, tuple(strum_hand.strum_point().astype(int)), 8, (0, 255, 255), -1)
            draw_strum_debug(vis, det, last_ev, (vis.shape[1] - 240, 20))
            if use_bg and bg.mask is not None:
                cv2.imshow("bgsub mask", bg.mask)
        rec.draw(vis)
        fps = 0.9 * fps + 0.1 / max(t - t_prev, 1e-6)
        t_prev = t
        draw_label(vis, f"FPS {fps:.0f}  hands {len(hands)}  bg {'ON' if use_bg else 'OFF'}  strum {det.trigger}/{det.mode}",
                   (10, 25), 0.55)
        draw_label(vis, camera_status(cap), (10, 50), 0.45)
        draw_label(vis, "f/a fretboard  z/x zone  1-9 register  SPACE/u strum  n/p prog  "
                        "b bgsub  o mode  [ ] exp  - = gain  w full  d debug  q quit", (10, vis.shape[0] - 15), 0.45)
        show(win, vis)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if geo.handle_key(key, frame, win) or camera_key(cap, key) or window_key(win, key):
            continue
        if ord("1") <= key <= ord("9") and key - ord("1") < len(rec.cands):
            rec.start_register(rec.cands[key - ord("1")])
        elif key == ord("n"):
            rec.step(1)
        elif key == ord("p"):
            rec.step(-1)
        elif key in (ord(" "), ord("u")):
            d = "down" if key == ord(" ") else "up"
            last_ev = StrumEvent(time.perf_counter(), d, 0.0, 100, "key")
            synth.strum(rec.current, d, 100)
        elif key == ord("m"):
            synth.mute()
        elif key == ord("b"):
            use_bg = not use_bg
        elif key == ord("o"):
            bg.det.mode = det.cycle_mode()
            print("스트럼 모드:", det.mode)
        elif key == ord("d"):
            show_dbg = not show_dbg

    tracker.close()
    synth.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
