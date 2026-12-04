"""4) 소리 단계: tinysoundfont + FluidR3_GM.sf2 어쿠스틱 기타.

단독 테스트:
    python sound.py --prog "G Em C D"          # 진행을 D D U U D U 패턴으로 자동 재생
    python sound.py --prog "G Em C D" --wav out.wav   # 스피커 없이 wav 파일로 렌더
"""
import argparse
import heapq
import threading
import time

import config
from chords import chord_notes, parse_progression


def strum_plan(chord, direction="down", velocity=100):
    """스트럼 한 번을 [(시작 오프셋 초, MIDI 노트, 세기), ...] 로 만든다.
    다운: 6번줄 -> 1번줄 전부, STRUM_NOTE_GAP_MS 간격, 저음이 살짝 더 세게
    업  : 1번줄부터 고음 STRUM_UP_STRINGS 줄만, 더 짧은 간격, STRUM_UP_VEL_SCALE 만큼 약하게
    (실제 기타의 업스트로크는 손이 고음줄만 스치고 지나가서 가볍고 밝게 들린다)"""
    notes = chord_notes(chord)
    if direction == "up":
        notes = notes[::-1][:config.STRUM_UP_STRINGS]
        gap = config.STRUM_UP_GAP_MS
        base = velocity * config.STRUM_UP_VEL_SCALE
        accents = [1.0] * len(notes)
    else:
        gap = config.STRUM_NOTE_GAP_MS
        base = velocity
        n = len(notes)
        accents = [1.0 - 0.15 * i / max(n - 1, 1) for i in range(n)]   # 저음줄 강세
    return [(i * gap / 1000.0, key, max(1, min(127, int(round(base * a)))))
            for i, (key, a) in enumerate(zip(notes, accents))]


class GuitarSynth:
    """스트럼 = 줄마다 noteon을 줄 간격만큼 예약 재생 (strum_plan). 업스트로크는 고음 몇 줄만 역순."""

    def __init__(self, sf2_path=config.SOUNDFONT_PATH, program=config.GM_PROGRAM,
                 buffer_size=config.AUDIO_BUFFER, realtime=True):
        import tinysoundfont
        self.synth = tinysoundfont.Synth(gain=config.SYNTH_GAIN_DB, samplerate=config.SAMPLE_RATE)
        sfid = self.synth.sfload(sf2_path)
        self.synth.program_select(0, sfid, 0, program)
        self.lock = threading.Lock()          # 오디오 콜백과 noteon이 동시에 합성기를 건드리지 않게
        self.events = []                      # (시각, seq, 함수, 인자)
        self.seq = 0
        self.cv = threading.Condition()
        self.sounding = set()
        self.running = True
        self.pa = self.stream = None
        if realtime:
            self._start_audio(buffer_size)
            threading.Thread(target=self._scheduler, daemon=True).start()

    # ---------- 오디오 출력 ----------
    def _start_audio(self, buffer_size):
        import pyaudio

        def callback(in_data, frame_count, time_info, status):
            with self.lock:
                buf = self.synth.generate(frame_count)
            return bytes(buf), pyaudio.paContinue

        self.pa = pyaudio.PyAudio()
        self.stream = self.pa.open(format=pyaudio.paFloat32, channels=2,
                                   rate=config.SAMPLE_RATE, output=True,
                                   frames_per_buffer=buffer_size,
                                   stream_callback=callback)

    def render(self, seconds):
        """실시간 출력 없이 일정 시간만큼 샘플 생성 (테스트/wav용). float32 stereo bytes."""
        with self.lock:
            return bytes(self.synth.generate(int(seconds * config.SAMPLE_RATE)))

    # ---------- 이벤트 스케줄러 ----------
    def _schedule(self, t, fn, *args):
        with self.cv:
            heapq.heappush(self.events, (t, self.seq, fn, args))
            self.seq += 1
            self.cv.notify()

    def _scheduler(self):
        while self.running:
            with self.cv:
                while self.running and not self.events:
                    self.cv.wait()
                if not self.running:
                    return
                t, _, fn, args = self.events[0]
                delay = t - time.perf_counter()
                if delay > 0:
                    self.cv.wait(timeout=delay)
                    continue
                heapq.heappop(self.events)
            fn(*args)

    def _noteon(self, key, vel):
        with self.lock:
            self.synth.noteon(0, key, vel)
            self.sounding.add(key)

    def _noteoff(self, key):
        with self.lock:
            self.synth.noteoff(0, key)
            self.sounding.discard(key)

    def _all_off(self):
        with self.lock:
            for k in list(self.sounding):
                self.synth.noteoff(0, k)
            self.sounding.clear()

    # ---------- 공개 API ----------
    def strum(self, chord, direction="down", velocity=100):
        """direction: 'down'(6->1번줄) / 'up'(1->6번줄, 고음 몇 줄만), velocity 1~127"""
        plan = strum_plan(chord, direction, velocity)
        now = time.perf_counter()
        if direction == "up" and config.STRUM_UP_KEEP_RINGING:
            with self.cv:
                self.events.clear()
            for _, key, _ in plan:            # 다시 치는 줄만 끊고 나머지 저음은 계속 울림
                self._noteoff(key)
        else:
            self.mute()                       # 새로 치면 이전 울림을 끊는다(실제 기타처럼)
        for off, key, vel in plan:
            self._schedule(now + off, self._noteon, key, vel)

    def mute(self):
        """손바닥으로 줄을 막는 동작 (뮤트)"""
        with self.cv:
            self.events.clear()
        self._all_off()

    def close(self):
        self.running = False
        with self.cv:
            self.cv.notify()
        if self.stream is not None:
            self.stream.stop_stream()
            self.stream.close()
            self.pa.terminate()


class DummySynth:
    """sf2/pyaudio가 없을 때 대신 쓰는 출력 (콘솔 로그만)."""

    def strum(self, chord, direction="down", velocity=100):
        plan = strum_plan(chord, direction, velocity)
        print(f"[sound] {chord:6s} {direction:4s} vel={velocity}  notes={[k for _, k, _ in plan]}")

    def mute(self):
        pass

    def close(self):
        pass


def make_synth():
    try:
        return GuitarSynth()
    except Exception as e:  # noqa: BLE001
        print(f"[sound] 실제 소리 출력 불가 ({e}). 콘솔 출력으로 대체합니다.")
        return DummySynth()


def _demo(prog, wav=None):
    pattern = ["down", "down", "up", "up", "down", "up"]
    beat = 0.3
    if wav:
        import wave
        import numpy as np
        s = GuitarSynth(realtime=False)
        chunks = []
        for chord in prog:
            for d in pattern:
                # 오프라인 렌더: 스케줄러 없이 줄 간격만큼 잘라서 생성
                plan = strum_plan(chord, d, 100)
                if not (d == "up" and config.STRUM_UP_KEEP_RINGING):
                    s._all_off()
                elapsed = 0.0
                for i, (off, key, vel) in enumerate(plan):
                    if d == "up" and config.STRUM_UP_KEEP_RINGING:
                        s._noteoff(key)
                    s._noteon(key, vel)
                    nxt = plan[i + 1][0] if i + 1 < len(plan) else off
                    if nxt > off:
                        chunks.append(s.render(nxt - off))
                        elapsed += nxt - off
                chunks.append(s.render(beat - elapsed))
        audio = np.frombuffer(b"".join(chunks), dtype=np.float32)
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        with wave.open(wav, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(config.SAMPLE_RATE)
            w.writeframes(pcm.tobytes())
        print(f"저장: {wav}  (최대 진폭 {np.abs(audio).max():.3f})")
        return
    s = make_synth()
    time.sleep(0.3)
    for chord in prog:
        print("코드:", chord)
        for d in pattern:
            s.strum(chord, d, 100)
            time.sleep(beat)
    time.sleep(1.5)
    s.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prog", default="G Em C D")
    ap.add_argument("--wav", default=None, help="스피커 대신 wav 파일로 저장")
    a = ap.parse_args()
    _demo(parse_progression(a.prog), a.wav)
