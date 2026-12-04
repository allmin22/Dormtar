"""코드 이름 -> 6현 MIDI 노트 테이블, 코드 진행 파싱."""

# 표준 튜닝 개방현 (6번줄 -> 1번줄): E2 A2 D3 G3 B3 E4
OPEN_STRINGS = [40, 45, 50, 55, 59, 64]

# 각 코드의 프렛 번호 (6번줄 -> 1번줄), None = 뮤트(안 침)
CHORD_FRETS = {
    "C":     [None, 3, 2, 0, 1, 0],
    "Cmaj7": [None, 3, 2, 0, 0, 0],
    "C7":    [None, 3, 2, 3, 1, 0],
    "D":     [None, None, 0, 2, 3, 2],
    "Dm":    [None, None, 0, 2, 3, 1],
    "D7":    [None, None, 0, 2, 1, 2],
    "Dsus4": [None, None, 0, 2, 3, 3],
    "E":     [0, 2, 2, 1, 0, 0],
    "Em":    [0, 2, 2, 0, 0, 0],
    "E7":    [0, 2, 0, 1, 0, 0],
    "Em7":   [0, 2, 2, 0, 3, 0],
    "F":     [1, 3, 3, 2, 1, 1],
    "Fmaj7": [None, None, 3, 2, 1, 0],
    "G":     [3, 2, 0, 0, 0, 3],
    "G7":    [3, 2, 0, 0, 0, 1],
    "A":     [None, 0, 2, 2, 2, 0],
    "Am":    [None, 0, 2, 2, 1, 0],
    "A7":    [None, 0, 2, 0, 2, 0],
    "Am7":   [None, 0, 2, 0, 1, 0],
    "Asus4": [None, 0, 2, 2, 3, 0],
    "B7":    [None, 2, 1, 2, 0, 2],
    "Bm":    [None, 2, 4, 4, 3, 2],
}


def chord_notes(name):
    """6번줄->1번줄 순서의 MIDI 노트 리스트 (뮤트 줄 제외)."""
    if name not in CHORD_FRETS:
        raise KeyError(f"모르는 코드: {name}  (chords.py CHORD_FRETS에 추가하세요)")
    return [OPEN_STRINGS[i] + f for i, f in enumerate(CHORD_FRETS[name]) if f is not None]


def parse_progression(text):
    """'G Em C D' 또는 'G-Em-C-D' / 'G,Em,C,D' -> ['G','Em','C','D']"""
    for sep in ",-|":
        text = text.replace(sep, " ")
    prog = [t.strip() for t in text.split() if t.strip()]
    bad = [c for c in prog if c not in CHORD_FRETS]
    if bad:
        raise ValueError(f"지원하지 않는 코드: {bad}. 사용 가능: {sorted(CHORD_FRETS)}")
    if not prog:
        raise ValueError("코드 진행이 비어 있습니다")
    return prog


def unique_in_order(prog):
    seen, out = set(), []
    for c in prog:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out
