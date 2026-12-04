# Dormtar – 뮤트된 통기타로 "마임" 연주하는 에어기타 (초안 프로토타입)

> **Dormtar** = dorm + guitar. 기숙사 방에서 소리 안 나게 뮤트한 기타로 연주한다는 뜻.

뮤트한 실제 통기타를 웹캠으로 찍어서
**왼손 코드 모양 → 어떤 코드인지**, **오른손 스트럼 → 언제/어느 방향/얼마나 세게** 를 인식하고
사운드폰트 기타 소리로 연주한다.

```
카메라 ─▶ 1) 지판/스트럼존 (Hough + 호모그래피)
        ─▶ MediaPipe Hands ─┬▶ 2) 왼손 코드 인식 (손끝 → 프렛/줄 좌표 → 등록 코드 중 최근접 + 진행 prior)
                            └▶ 3) 오른손 스트럼 (6번줄/1번줄 선 통과 + 속도 임계 + 디바운스)
                                   ─▶ 4) 소리 (tinysoundfont, GM 25 어쿠스틱 기타, 줄 간 15ms)
```

## 파일 구성 (단계별 1파일)

| 파일 | 단계 | 단독 실행 |
|---|---|---|
| `config.py` | 모든 튜닝 파라미터 | – |
| `chords.py` | 코드 → MIDI 노트표, 진행 파싱 | – |
| `fretboard.py` | 1) 지판 Hough 검출/4점 캘리브, 호모그래피, 스트럼존 | `python fretboard.py` |
| `hands.py` | MediaPipe Hands 래퍼, 왼손/오른손 위치 기반 구분 | `python hands.py` |
| `chord_recognizer.py` | 2) 왼손 코드 등록/인식 | `python chord_recognizer.py --prog "G Em C D"` |
| `strum.py` | 3) 오른손 스트럼 검출 (+배경차분 백업) | `python strum.py --sound` |
| `sound.py` | 4) 기타 소리 | `python sound.py --prog "G Em C D"` |
| `main.py` | 전체 통합 | `python main.py --prog "G Em C D"` |
| `test_offline.py` | 카메라 없이 합성 데이터로 자가 테스트 | `python test_offline.py` |

캘리브레이션 결과(지판 코너, 스트럼존, 코드 템플릿, 진행)는 `calib/calibration.json` 에 저장되고 다음 실행 때 자동으로 불러온다.

## 설치 (Windows)

```bat
cd %USERPROFILE%\Documents\computervision\dormtar
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

- **사운드폰트 직접 받기 (필수, 약 140MB)**: 아래 링크를 브라우저로 열어 받은 파일을 `assets/FluidR3_GM.sf2` 로 저장
  https://github.com/pianobooster/fluid-soundfont/releases/download/v3.1/FluidR3_GM.sf2
  없어도 실행은 되고, 소리 대신 콘솔에 `[sound] G down vel=..` 로그만 찍힌다.
- `models/hand_landmarker.task` (MediaPipe 손 모델): 같이 넣어두었음. 없으면 첫 실행 때 자동 다운로드.
- 화면 글자는 OpenCV가 한글을 못 써서 영어로 표시된다.

## 단계별 테스트 순서

### 0. 오프라인 자가 테스트 (카메라 X)
```bat
python test_offline.py
```
지판 호모그래피/프렛 공식, 합성 지판 영상 Hough 검출, 코드 분류, 스트럼 검출, 사운드폰트 렌더를 확인한다.

### 4. 소리부터 확인 (카메라 X)
```bat
python sound.py --prog "G Em C D"
python sound.py --prog "G Em C D" --wav demo.wav   :: 스피커 없이 파일로
```
D D U U D U 패턴으로 진행을 재생. 소리가 끊기면 `config.AUDIO_BUFFER` 를 512로.

### 손 추적 확인
```bat
python hands.py
```
FPS가 25 이상 나오는지 확인. 낮으면 `config.CAM_WIDTH/HEIGHT` 를 960x540 이나 640x480 으로.

### 1. 지판 / 스트럼존 캘리브레이션
```bat
python fretboard.py            :: 웹캠 그대로 (너트가 화면 오른쪽)
python fretboard.py --mirror   :: 좌우반전 (너트가 화면 왼쪽)
```
| 키 | 동작 |
|---|---|
| `f` | **수동 4점 클릭** (권장, 초안 기본): ① 너트×6번줄 ② 5프렛×6번줄 ③ 5프렛×1번줄 ④ 너트×1번줄 → ENTER |
| `a` | **Hough 자동**: 너트~5프렛을 대충 감싸는 박스 드래그 → ENTER → 결과 보고 ENTER(채택) |
| `z` | 스트럼존 수동 4점: 6번줄(넥쪽) → 6번줄(브릿지쪽) → 1번줄(브릿지쪽) → 1번줄(넥쪽) |
| `x` | 스트럼존을 지판에서 자동 생성 (지판 평면을 12-TET 공식으로 19~28 "가상 프렛" 구간까지 연장 = 사운드홀 근처) |
| `t` | 매 프레임 지판 주변 Hough 재검출로 추적 (기타가 조금 움직일 때) |
| `h` | Hough 디버그 창 (주황=줄 후보, 파랑=프렛 후보) |

- `5프렛` 은 `config.FAR_FRET` 으로 바꿀 수 있다 (코드가 3프렛 안쪽이면 5면 충분).
- "rectified fretboard" 창에서 줄/프렛 격자가 실제 줄/프렛과 맞으면 성공.
- 자동 스트럼존이 사운드홀에서 어긋나면 `config.STRUM_FRET_START/END` 를 조정하거나 `z` 로 직접 지정.

### 2. 왼손 코드 등록/인식
```bat
python chord_recognizer.py --prog "G Em C D"
```
- 왼손으로 코드 모양 잡고 숫자키 (`1`=G, `2`=Em, `3`=C, `4`=D …, 진행에 처음 나온 순서) → 20프레임 평균으로 등록.
- 손끝마다 `프렛번호/줄번호` 가 표시되니 실제 위치와 맞는지 확인.
- 오른쪽 막대 = 각 코드 확률. 진행상 현재/다음 코드에 prior가 붙고, 3프레임 연속 같아야 바뀐다.
- 튜닝: `CHORD_TEMPERATURE`, `PRIOR_CURRENT/NEXT`, `CHORD_STABLE_FRAMES`.

### 3. 오른손 스트럼
```bat
python strum.py                  :: 이벤트 로그만
python strum.py --sound --chord G
```
- **기본 판정 = 판정선 방식** (`STRUM_TRIGGER="line"`): 노란 점(엄지끝·검지끝 중간)이 빨간선(6번줄) 바깥의 굵은 **UP 선** 위로 넘어가면 업, 파란선(1번줄) 바깥의 굵은 **DOWN 선** 아래로 넘어가면 다운. 선까지 안 가고 돌아오면 소리 안 남. 같은 방향이 또 울리려면 노란 점이 중앙선을 다시 지나야 한다.
  - 판정선 간격 `STRUM_LINE_OFFSET` (기본 0.2 = 스트럼존 높이의 20%): 업이 너무 쉽게 나면 ↑, 잘 안 나면 ↓ (0이면 빨간/파란선 그대로).
  - `STRUM_LINE_MIN_VEL`: 아주 천천히 선을 넘는 건 무시.
  - 이전 방식(중앙선을 빠르게 넘으면 스트럼)은 `STRUM_TRIGGER="center"`.
- 오른쪽 위 그래프: 손의 v좌표 궤적. 다운=초록 테두리+아래 화살표, 업=보라 테두리+위 화살표. 무시된 후보는 회색 글씨로 이유 표시(`up ignored: slow 2.8<3.5` 등).
- 손 골격이 **주황색**이면 전체 화면에선 놓쳤고 스트럼존 확대 재탐색으로 찾은 것.

**다운/업 구분 규칙** (모드는 공통, 속도·이동거리는 center 방식)
| 항목 | 설정 | 설명 |
|---|---|---|
| 방향 모드 | `STRUM_MODE` / `o` 키 | `both`=다운+업, `down`=다운만 (손 되돌리는 동작은 무음) |
| 다운 속도 | `STRUM_VEL_THRESH` 2.0 | 약한 다운을 놓치면 ↓ |
| 업 속도 | `STRUM_UP_VEL_THRESH` 3.5 | 손 되돌릴 때 업이 울리면 ↑, 의도한 업이 안 나면 ↓ |
| 이동거리 | `STRUM_MIN_TRAVEL` 0.45 | 중앙선 근처 작은 까딱이 울리면 ↑ |
| 방향 반전 | `STRUM_INVERT` | 다운/업이 거꾸로 나오면 True (또는 `z`로 6번줄부터 다시 찍기) |

**소리 차이** (`sound.py strum_plan`): 다운 = 6→1번줄 전부, 15ms 간격, 저음 강세. 업 = 1번줄부터 고음 `STRUM_UP_STRINGS`(3)줄만, 9ms 간격, 세기 ×`STRUM_UP_VEL_SCALE`(0.7). `STRUM_UP_KEEP_RINGING=True` 면 업 때 저음이 계속 울려 실제 기타에 더 가깝다.

**오른손 추적 안정화**
- `STRUM_POINT` = `pick`(기본, 노란 점) / `fused`(피크점+검지뿌리+손바닥, 덜 흔들림) / `palm`. 가중치 `STRUM_FUSE_WEIGHTS`.
- 손을 `STRUM_LOST_HOLD_S`(0.15초) 이하로 놓치면 상태 유지 → 다시 잡혔을 때 반대편이면 그 사이 스트럼으로 처리 (빠른 스트럼 모션블러 대응).
- `HAND_ROI_RESCUE`: 오른손을 놓친 프레임에만 스트럼존 주변을 잘라 한 번 더 탐색.
- `HAND_DET_CONF / HAND_PRESENCE_CONF / HAND_TRACK_CONF`: 낮추면 덜 놓치지만 오검출 ↑.
- 카메라 (`camera.py`, 단독 실행 `python camera.py`):
  - **최고 FPS 자동 선택**: 처음 실행 때 `CAM_MODES` 조합(720p/540p/480p × 60/30fps, MJPG)의 실제 fps를 재서 가장 빠른 모드를 고르고 `calib/camera.json`에 저장. 다시 재려면 `--probe-cam`.
  - **노출**: 기본은 카메라 자동 노출. 블러가 심하면 실행 중 `[` 로 한 단계씩 짧게(`]` 길게, `0` 자동 복귀, `-`/`=` 게인). 마음에 드는 값을 찾으면 `CAM_EXPOSURE` 에 숫자로 적어두기 (예: -6). 어두워지면 조명을 밝게.
  - 예전처럼 1280x720 30fps 고정: `CAM_AUTO_MODE = False`.
  - 별도 스레드로 항상 최신 프레임 사용 (`CAM_THREADED`).
- `b` : 그래도 손이 안 잡힐 때 스트럼존 배경차분(MOG2) 백업 사용.

### 전체 실행
```bat
python main.py --prog "G Em C D"
```
처음이면 `f`(지판) → 숫자키로 코드 등록 → 연주. `SPACE`/`u` 는 키보드로 다운/업 스트럼(소리 테스트), `n/p` 진행 이동, `m` 뮤트, `o` 다운전용/다운+업 전환, `[ ]` 노출, `0` 자동 노출, `- =` 게인, `d` 디버그 오버레이, `w` 전체화면, `q` 종료.

화면 창은 카메라 영상 크기 그대로 열리고, 모서리를 끌어 원하는 만큼 키울 수 있다 (처리 해상도와 무관, 클릭 좌표는 자동 보정). 모든 창에서 `w` = 전체화면 전환.

## 녹화 영상으로 반복 테스트
모든 단계는 `--src 파일.mp4` 를 받는다. 폰/OBS로 연주 영상을 30fps로 찍어두면 같은 입력으로 파라미터를 바꿔가며 비교할 수 있다.

## 알려진 한계 (다음 단계 후보)
- Hough 자동 검출은 ROI 박스 양 끝의 프렛선을 너트/5프렛으로 가정한다. 조명/배경에 따라 실패하면 4점 클릭 사용.
- 지판 추적(`t`)은 단순 재검출 + EMA. 기타를 크게 움직이면 재캘리브레이션 필요.
- 왼손 특징은 손가락 끝 4개 좌표뿐 (엄지 제외). 비슷한 코드(C/Am 등)는 등록 시 손가락 위치를 정확히.
- 스트럼은 손 랜드마크 30fps 기반이라 이벤트 시점에 최대 ~33ms 지연이 생길 수 있다.
