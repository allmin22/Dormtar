"""공통 설정값. 실험하면서 여기 숫자만 바꿔가며 튜닝하면 된다."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
CALIB_PATH = os.path.join(ROOT, "calib", "calibration.json")
MODEL_PATH = os.path.join(ROOT, "models", "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
SOUNDFONT_PATH = os.path.join(ROOT, "assets", "FluidR3_GM.sf2")

# ---------------- 카메라 (camera.py) ----------------
CAM_INDEX = 0
# 최고 FPS 자동 선택: 처음 실행 때 CAM_MODES 를 하나씩 열어 실제 fps를 재고 가장 빠른 모드 사용
#   (동률이면 해상도 큰 쪽). 결과는 calib/camera.json 에 저장. 다시 재려면 --probe-cam 또는 CAM_REPROBE=True
#   예전처럼 1280x720 30fps 고정으로 쓰려면 CAM_AUTO_MODE = False
CAM_AUTO_MODE = True
CAM_REPROBE = False
CAM_MODES = [(1280, 720, 60), (960, 540, 60), (848, 480, 60), (640, 480, 60),
             (1280, 720, 30), (640, 480, 30)]
CAM_MIN_WIDTH = 640               # 이보다 작은 해상도는 손 추적이 나빠져서 후보에서 제외
# CAM_AUTO_MODE=False 일 때 쓰는 고정 값
CAM_WIDTH = 1280
CAM_HEIGHT = 720
CAM_FPS = 30
# 윈도우 웹캠은 기본(YUY2) 포맷이면 720p에서 10~15fps로 떨어지는 경우가 많다. MJPG로 요청하면 빠름.
#   이상하면 None 으로 (드라이버 기본값 사용)
CAM_FOURCC = "MJPG"
# 노출 (모션블러 = 노출 시간 동안 손이 움직인 거리. 짧을수록 선명하지만 어두워짐)
#   None (기본)  : 카메라 자동 노출. 블러가 심하면 실행 중 [ 를 눌러 한 단계씩 짧게 (0 = 자동 복귀)
#   숫자         : 고정 (DirectShow 단위 log2(초): -5 ≈ 1/32, -6 ≈ 1/64, -7 ≈ 1/128)
#                  화면 밝기를 보고 [ ] 로 찾은 값을 여기 적어두면 다음부터 그 값으로 시작
#   "auto_short" : fps에 맞춰 짧게 고정 + 게인 자동 보정 (조명이 아주 밝을 때만 추천)
CAM_EXPOSURE = None
CAM_TARGET_BRIGHTNESS = 90        # "auto_short" 밝기 목표 (0~255 평균 밝기)
CAM_SOFT_GAIN_MAX = 1.0           # 어두울 때 소프트웨어 밝기 보정 최대 배율 (1 = 끔, 켜면 1.5~2.0)
CAM_THREADED = True               # 별도 스레드로 항상 최신 프레임 사용 (처리 지연 ↓)

# ---------------- 화면 표시 ----------------
# 창은 카메라 영상 크기 그대로 열리고, 모서리를 끌어서 원하는 만큼 키울 수 있다
# (처리 해상도와 무관, 마우스 클릭 좌표는 자동으로 원본 프레임 기준). 실행 중 'w' = 전체화면 전환
DISPLAY_WIDTH = None              # 처음 창 가로 크기(px). None = 카메라 해상도 그대로
DISPLAY_FULLSCREEN = False        # True면 전체화면으로 시작

# ---------------- 1) 지판 / 스트럼존 ----------------
# 지판 캘리브레이션 시 "끝" 쪽 두 점을 찍는 프렛 번호 (너트=0 ~ FAR_FRET)
FAR_FRET = 5
# 지판 정류(rectify) 영상 크기 (디버그 표시용)
RECT_W, RECT_H = 600, 120
# 스트럼존: 지판 평면 좌표계에서 '가상 프렛 번호' 구간으로 정의 (사운드홀 근처)
#   통기타 사운드홀 중심은 대략 24프렛 위치(스케일의 3/4) 근처
STRUM_FRET_START = 19.0
STRUM_FRET_END = 28.0
# 스트럼존 줄 방향 여유 (v: 0=6번줄, 1=1번줄)
STRUM_V_MARGIN = 0.35

# Hough 파라미터
CANNY_LO, CANNY_HI = 50, 150
HOUGH_THRESH = 60
HOUGH_MIN_LEN = 40
HOUGH_MAX_GAP = 15

# ---------------- 2) 왼손 코드 인식 ----------------
FINGERTIPS = [8, 12, 16, 20]      # 검지~새끼 끝 (엄지 4는 넥 뒤라 제외)
REGISTER_FRAMES = 20              # 코드 등록 시 평균낼 프레임 수
CHORD_TEMPERATURE = 0.6           # softmax 온도 (작을수록 거리 차이에 민감)
PRIOR_CURRENT = 0.40              # 진행 사전확률: 현재 코드
PRIOR_NEXT = 0.40                 #                다음 코드
CHORD_STABLE_FRAMES = 3           # 이 프레임 수만큼 연속으로 같아야 코드 변경

# ---------------- 손 추적 (MediaPipe) ----------------
HAND_DET_CONF = 0.5               # 새로 손을 찾을 때 신뢰도
HAND_PRESENCE_CONF = 0.4          # 추적 중인 손이 "아직 있다"고 볼 신뢰도 (낮을수록 덜 놓침)
HAND_TRACK_CONF = 0.3             # 이 값보다 낮으면 추적 포기 후 재검출 (낮을수록 끊김 ↓, 오검출 ↑)
HAND_PROC_WIDTH = 960             # MediaPipe에 넣기 전 이 폭으로 축소 (None=원본). 속도 ↑, 정확도 영향 거의 없음
# 오른손을 놓쳤을 때 스트럼존 주변만 잘라서(확대 효과) 한 번 더 찾기. 손 없는 프레임에서만 돌아서 평소 FPS 영향 없음
HAND_ROI_RESCUE = True
HAND_ROI_PAD = 0.6                # 스트럼존 박스를 가로세로 몇 배 여유 두고 자를지

# ---------------- 3) 오른손 스트럼 ----------------
# 판정 방식:
#   "line"   = (기본) 노란점이 빨간선(6번줄)보다 STRUM_LINE_OFFSET 만큼 위로 넘어가면 업,
#              파란선(1번줄)보다 STRUM_LINE_OFFSET 만큼 아래로 넘어가면 다운.
#              선까지 안 가고 돌아오면 소리 안 남. 한 번 울린 뒤에는 노란점이 중앙선을 다시 지나야 같은 방향이 또 울림.
#   "center" = 이전 방식: 중앙선(v=0.5)을 빠르게 넘으면 스트럼 (속도/이동거리 조건)
STRUM_TRIGGER = "line"
STRUM_LINE_OFFSET = 0.2           # 판정선을 줄 선 바깥으로 얼마나 띄울지 (스트럼존 높이 비율, 0.2 ≈ 높이의 20%)
                                  # 업이 너무 안 나면 ↓ (0 = 빨간/파란선 그대로, 음수 = 선 안쪽), 너무 쉽게 나면 ↑
STRUM_LINE_MIN_VEL = 1.0          # line 방식 최소 속도 (손을 아주 천천히 밀어서 선을 넘는 건 무시). 0이면 속도 무시

# 스트럼 기준점: "pick" = 엄지끝·검지끝 중간 (기본, 노란점)
#               "fused" = 피크점 + 검지 뿌리관절(5) + 손바닥 중심 가중평균 (덜 흔들림)
#               "palm"  = 손바닥 중심만
STRUM_POINT = "pick"
STRUM_FUSE_WEIGHTS = (0.5, 0.3, 0.2)   # fused 가중치: (피크점, 검지 MCP, 손바닥 중심)

# 방향 모드: "both" = 다운/업 둘 다,  "down" = 다운만 (손 되돌리는 동작은 무음)
#   실행 중 'o' 키로 전환
STRUM_MODE = "both"
# ---- 아래 4개는 "center" 방식에서만 사용 ----
STRUM_VEL_THRESH = 2.0            # 다운 스트럼 |dv/dt| 임계값 (스트럼존 높이/초)
STRUM_UP_VEL_THRESH = 3.5         # 업 스트럼 임계값. 다운보다 높게 = 천천히 손 되돌리는 건 무시, 의도적으로 빠르게 올려야 업
STRUM_MIN_TRAVEL = 0.45           # 한 번의 스트로크로 최소 이만큼(스트럼존 높이 비율) 움직여야 인정
STRUM_VEL_MAX = 12.0              # 이 속도 이상이면 최대 세기
STRUM_DEBOUNCE_S = 0.09           # 80~100ms
STRUM_DEADBAND = 0.12             # 중앙선 주변 히스테리시스 폭
VEL_EMA = 0.5                     # 속도 지수평활 계수
STRUM_LOST_HOLD_S = 0.15          # 손을 이 시간 이하로 놓치면(빠른 스트럼 중 모션블러) 상태를 유지하고
                                  # 다시 잡혔을 때 반대편에 있으면 그 사이 지나간 스트럼으로 처리
STRUM_INVERT = False              # 다운/업이 거꾸로 나오면 True (스트럼존을 1번줄부터 찍은 경우 등)
BGSUB_MIN_AREA = 0.02             # 배경차분 전경 최소 면적 비율

# ---------------- 4) 소리 ----------------
GM_PROGRAM = 25                   # 0-based 25 = Acoustic Guitar (steel)
SAMPLE_RATE = 44100
SYNTH_GAIN_DB = -8.0               # 여러 줄 동시 울림 시 클리핑 방지
AUDIO_BUFFER = 256                # 작을수록 지연 ↓ (끊기면 512로)
STRUM_NOTE_GAP_MS = 15.0          # 다운 스트럼 줄 사이 간격 (6번줄 -> 1번줄)
# 업 스트럼은 실제 기타처럼: 고음 몇 줄만, 1번줄부터 역순, 더 짧은 간격, 더 약하게
STRUM_UP_STRINGS = 3              # 업 스트럼에서 울릴 고음 줄 수 (3~4)
STRUM_UP_GAP_MS = 9.0
STRUM_UP_VEL_SCALE = 0.7          # 업 스트럼 세기 배율
STRUM_UP_KEEP_RINGING = False     # True: 업 스트럼 때 안 친 저음줄은 계속 울림(실제 기타에 가까움)
                                  # False: 이전 소리를 끊음(다운/업 차이가 더 확실히 들림)
