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
# 스트럼존을 지판에 붙여서 지판 추적과 같이 움직이기 (z로 찍은 스트럼존도). False = 찍은 화면 위치에 고정
#   지판 추적(BOARD_TRACK="feature")이 스트럼존 주변(사운드홀/바디) 특징점도 같이 써서 멀리 있는 스트럼존도 맞춘다
STRUM_ZONE_FOLLOW = True
# 따라갈 때 찍은 스트럼존의 크기(위아래 간격, 판정선 간격)를 그대로 유지하고 위치·기울기만 따라감.
#   False = 기타 원근/거리에 맞춰 스트럼존 모양도 같이 변함 (간격이 흔들릴 수 있음)
STRUM_ZONE_KEEP_SIZE = True
# 스트럼존 줄 방향 여유 (v: 0=6번줄, 1=1번줄)
STRUM_V_MARGIN = 0.35

# 지판 추적 (board_tracker.py). 실행 중 't' 키로 feature -> hough -> off 전환
#   "feature" = (기본) 한 번 찍은 지판을 광류 + 기준 이미지 ORB 매칭으로 매 프레임 따라감. 손 영역은 제외
#   "hough"   = 예전 방식 (지판 주변 Hough 재검출 + EMA, 조금 움직일 때만)
#   "off"     = 추적 안 함 (찍은 위치 고정)
BOARD_TRACK = "feature"
BOARD_REF_PATH = os.path.join(ROOT, "calib", "fretboard_ref.png")   # 캘리브할 때 지판 사진 (다음 실행 때 자동으로 위치 찾기)
TRACK_REGION = (-0.3, 2.5, -0.15, 1.15)  # 특징점 뽑을 영역, 지판 평면 좌표 (x0, x1, y0, y1). 줄 방향(y)은 지판 폭만큼만:
                                        #   더 넓히면 뒤 배경(가만히 있음)이 섞여 기타가 움직여도 덜 따라감
                                        #   x: 너트=0, FAR_FRET=1 (2.5 ≈ 15프렛), y: 6번줄=0, 1번줄=1
TRACK_ORB_SEARCH = (-1.5, 3.5, -2.5, 3.5)  # ORB 재정렬 때 찾을 범위 (더 넓게)
TRACK_HAND_GROW = 1.3             # 손 마스크를 랜드마크 껍질보다 몇 배 크게 (손가락 그림자/블러 포함)
TRACK_HAND_PAD_PX = 15            # + 고정 여유(px). 지판이 손을 따라 움직이면 ↑
TRACK_PROC_WIDTH = 960            # 이 폭으로 줄여서 추적 (속도). None = 원본. 너무 줄이면 프렛/줄이 뭉개져 정확도 ↓
TRACK_MAX_POINTS = 300            # 광류로 따라갈 특징점 최대 개수
TRACK_MIN_POINTS = 12             # 이보다 적으면 광류 실패로 보고 ORB로
TRACK_RESEED_BELOW = 80           # 살아남은 점이 이보다 적으면 새로 뽑기
TRACK_MAX_JUMP = 0.15             # 한 프레임에 지판 길이(너트~FAR_FRET)의 이 비율 넘게 움직이면 광류 대신 ORB로 확인
TRACK_LK_MODEL = "affine"         # 프레임 간 움직임 모델: "affine" (기본, 멀리 있는 스트럼존까지 안정) / "homography"
TRACK_MIN_SPREAD = 0.35           # 살아남은 점이 지판 길이의 이 비율보다 좁게 몰려 있으면 원근 대신 이동/회전/크기만 추정
TRACK_FB_ERR = 1.5                # 앞뒤 광류 불일치 허용(px)
TRACK_RANSAC_PX = 3.0             # 호모그래피 RANSAC 허용 오차(px)
TRACK_ORB_FEATURES = 2000
TRACK_ORB_RATIO = 0.75            # ORB 매칭 비율 테스트 (작을수록 엄격)
TRACK_MIN_MATCHES = 15            # ORB 재정렬 최소 매칭 수
TRACK_REANCHOR_EVERY = 5          # 몇 프레임마다 기준 이미지로 drift 보정
TRACK_REANCHOR_BLEND = 0.3        # 보정 때 ORB 결과를 섞는 비율 (클수록 빨리 붙지만 떨림 ↑)
TRACK_REANCHOR_MAX_DIFF = 0.15    # 보정 때 ORB 결과가 광류 결과와 (지판 길이 x 이 비율 + 10px) 넘게 다르면 이번 보정은 건너뜀
TRACK_LOST_RELOCATE = 5           # 이만큼 연속으로 놓치면 화면 전체에서 기준 지판 찾기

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

# 코드 인식 좌표계 (실행 중 'c' 키로 전환, 템플릿은 모드별로 따로 저장)
#   "hand"  = (기본) 지판 캘리브레이션 없이 왼손 자체를 기준으로 한 좌표계.
#             손가락 뿌리관절(5,9,13,17) 중심을 원점, 새끼->검지 뿌리 방향을 x축, 손목->손가락 방향을 y축으로 놓고
#             손 크기로 나눈 좌표에서 손가락 모양을 비교한다. 기타/카메라가 움직여도, 손이 화면 어디에 있어도 같은 값.
#             단점: 같은 모양을 다른 프렛에서 잡는 코드(바레 F vs G 등)는 구분 못 함 -> 그럴 땐 "board"
#   "board" = 지판 호모그래피로 (프렛 번호, 줄 번호) 좌표 (기존 방식, f/a 캘리브레이션 필요)
#   "hand3d" = (기본) hand 와 같은 생각을 MediaPipe 3D 월드 좌표로: 손바닥 법선까지 3축 손 좌표계라
#             카메라가 손을 비스듬히 봐도 모양이 안 찌그러지고, 손가락이 얼마나 굽었는지(깊이)도 반영
#   ※ 실제 웹캠 테스트에서는 board + 지판 추적(BOARD_TRACK="feature")이 가장 잘 돼서 기본값을 board 로
CHORD_FRAME = "board"
HAND_FEAT_POINTS = [8, 12, 16, 20, 6, 10, 14, 18]   # hand 모드 특징점: 손끝 4개 + 둘째마디(PIP) 4개
HAND3D_FEAT_SCALE = 6.0           # hand3d 모드 배율
HAND_FEAT_SCALE = 6.0             # 손 크기 정규화 좌표에 곱하는 배율 (CHORD_TEMPERATURE 를 board 모드와 같이 쓰려고)
HAND_MIN_SIZE_PX = 25             # 손이 이보다 작게(뿌리관절 폭, px) 보이거나 옆으로 누우면 특징 계산 안 함 (코드 유지)
# board 모드: 손끝이 지판 밖(이 범위 밖)으로 나가면 엉뚱한 코드로 바뀌지 않게 인식을 멈추고 현재 코드 유지
BOARD_FRET_RANGE = (-1.0, FAR_FRET + 2.0)
BOARD_STRING_RANGE = (-0.5, 7.5)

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
