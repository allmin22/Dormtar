"""전체 통합: 지판/스트럼존 -> 왼손 코드 인식 -> 오른손 스트럼 -> 기타 소리.

실행:
    python main.py --prog "G Em C D"
    python main.py --prog "G Em C D" --mirror     # 셀카처럼 좌우반전해서 보고 싶을 때
    python main.py --src my_test.mp4              # 녹화 영상으로 테스트
    python main.py --chord-frame hand3d           # 지판 없이 손 모양만으로 코드 인식

코드 인식 기본은 board(지판 좌표, config.CHORD_FRAME). 지판은 처음 한 번 'f'로 찍으면 그 뒤 매 프레임
자동 추적(config.BOARD_TRACK="feature", board_tracker.py)하고, 다음 실행 때도 저장된 지판 사진으로 위치를 찾는다.

키:
    f / a : 지판 캘리브레이션 (4점 클릭 / Hough 자동)
    z / x : 스트럼존 (4점 클릭 / 지판에서 자동)
    t     : 지판 추적 feature(기본, 한 번 찍은 지판을 계속 따라감) / hough / off     h : Hough 디버그 창
    1~9   : 코드 모양 등록 (진행에 나온 순서, 현재 좌표계로 따로 저장)
    c     : 코드 인식 좌표계 전환 (hand3d = 손 3D 기준 / hand = 손 2D 기준 / board = 지판 기준)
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

import config
from chord_recognizer import ChordRecognizer, chord_features, draw_fingertips, load_templates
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
    ap.add_argument("--chord-frame", choices=["hand3d", "hand", "board"], default=None,
                    help="코드 인식 좌표계 (기본 config.CHORD_FRAME)")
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

    nut = a.nut_side or ("left" if a.mirror else "right")
    geo = GeometryState(nut)
    frame_mode = a.chord_frame or config.CHORD_FRAME
    if frame_mode == "board" and geo.fb is None:
        print("※ board 모드인데 지판 캘리브레이션이 없어 hand 모드로 시작합니다 ('f'/'a' 후 'c'로 전환)")
        frame_mode = "hand"
    rec = ChordRecognizer(prog, load_templates(calib, frame_mode), frame_mode)
    print(f"코드 인식 좌표계: {frame_mode}  ('c'로 전환)")
    missing = [c for c in rec.cands if c not in rec.templates]
    if geo.zone is None:
        print("※ 스트럼존이 없습니다: 'z'(스트럼존 4점) 또는 'f'(지판 4점 -> 스트럼존 자동)")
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
        hands = tracker.process(frame)
        geo.update_tracking(frame, hands)       # 손을 먼저 찾아서 지판 추적에서 손 영역을 뺀다
        fret_hand, strum_hand = split_hands(hands, geo.fb, geo.zone, nut)

        # ---------- 2) 왼손 코드 ----------
        feat = chord_features(fret_hand, geo.fb, rec.frame, nut)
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
                draw_fingertips(vis, fret_hand, geo.fb, rec.frame, nut)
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
        draw_label(vis, "f/a fretboard  z/x zone  1-9 register  c chord-frame  SPACE/u strum  n/p prog  "
                        "b bgsub  o mode  [ ] exp  - = gain  w full  d debug  q quit", (10, vis.shape[0] - 15), 0.45)
        show(win, vis)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if geo.handle_key(key, frame, win) or camera_key(cap, key) or window_key(win, key):
            continue
        if ord("1") <= key <= ord("9") and key - ord("1") < len(rec.cands):
            rec.start_register(rec.cands[key - ord("1")])
        elif key == ord("c"):
            rec.toggle_frame(allow_board=geo.fb is not None)
            missing = [c for c in rec.cands if c not in rec.templates]
            if missing:
                print(f"※ {rec.frame} 모드에 등록 안 된 코드 {missing}: 숫자키로 등록")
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
