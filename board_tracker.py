"""지판 추적: 처음에 한 번 찍은(f/a) 지판을 매 프레임 따라간다.

방법 (config.BOARD_TRACK = "feature")
  1) 광류(Lucas-Kanade): 지판 주변(넥 + 헤드 쪽 + 바디 쪽)의 특징점을 이전 프레임 -> 현재 프레임으로 따라가서
     RANSAC 호모그래피 = 이번 프레임 동안 지판이 움직인 양. 지판 코너 4점에 적용.
     * 양손 영역(MediaPipe 랜드마크 볼록껍질 + 여유)은 특징점에서 뺀다
       -> 코드 바꾸느라 움직이는 왼손을 지판으로 착각해 따라가지 않음
     * 앞/뒤 방향 광류가 서로 안 맞는 점(가려짐, 모션블러)은 버림
  2) 기준 이미지 재정렬(ORB): 캘리브레이션할 때의 지판 사진(calib/fretboard_ref.png)과
     현재 프레임의 ORB 특징을 매칭해서 지판 위치를 직접 다시 구함
     * 몇 프레임마다 한 번 -> 광류가 조금씩 밀리는(drift) 것을 보정
     * 광류를 놓쳤을 때 / 프로그램 시작할 때 -> 기타가 다른 곳에 있어도 다시 찾음 (재캘리브 불필요)
  3) 둘 다 실패하면 마지막 위치 유지 (화면에 "LOST" 표시)
"""
import os

import cv2
import numpy as np

import config
from utils import warp_points

LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def _gray(frame):
    """광류용 흑백. (CLAHE 같은 지역 대비 보정은 물체가 움직이면 밝기가 바뀌어서 광류가 밀림 -> 안 씀)"""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


class _Pts:
    """손 랜드마크만 담은 가벼운 객체 (축소 좌표용)"""
    def __init__(self, pts):
        self.pts = pts


def _scale_of(frame):
    w = config.TRACK_PROC_WIDTH
    return min(1.0, w / frame.shape[1]) if w else 1.0


def _resize(frame, k):
    if k >= 1.0:
        return frame
    return cv2.resize(frame, (int(round(frame.shape[1] * k)), int(round(frame.shape[0] * k))),
                      interpolation=cv2.INTER_AREA)


def _scale_hands(hands, k):
    return [_Pts(np.asarray(h.pts) * k) for h in hands] if hands else hands


def region_polygon(fb, pad=None):
    """지판 평면에서 추적에 쓸 영역 (너트 너머 헤드 쪽 ~ 바디 쪽, 줄 바깥 여유) -> 이미지 다각형"""
    x0, x1, y0, y1 = pad or config.TRACK_REGION
    return fb.to_image([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def hand_mask(shape, hands, grow=None, k=1.0):
    """양손을 덮는 마스크 (255 = 손). 랜드마크 볼록껍질을 중심 기준으로 grow 배 키움"""
    m = np.zeros(shape[:2], np.uint8)
    grow = grow or config.TRACK_HAND_GROW
    for h in hands or []:
        pts = np.asarray(h.pts, dtype=np.float64)
        c = pts.mean(axis=0)
        hull = cv2.convexHull(((pts - c) * grow + c).astype(np.int32))
        cv2.fillConvexPoly(m, hull, 255)
    # 광류 창(21px)이 손 가장자리에 걸쳐도 손을 따라가므로 고정 여유를 더 줌
    pad = int(round(config.TRACK_HAND_PAD_PX * k))
    if hands and pad > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)))
    return m


def region_mask(shape, fb, hands=None, pad=None, k=1.0, extra=None):
    """추적 영역 마스크. extra: 지판 평면 좌표 다각형 목록 (예: 스트럼존 주변 = 사운드홀/바디)"""
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, region_polygon(fb, pad).astype(np.int32), 255)
    for poly in extra or []:
        img_poly = fb.to_image(poly)
        if np.all(np.isfinite(img_poly)):
            cv2.fillConvexPoly(m, img_poly.astype(np.int32), 255)
    if hands:
        m[hand_mask(shape, hands, k=k) > 0] = 0
    return m


def _quad_ok(corners, ref_corners, frame_shape):
    """추적 결과가 말이 되는지: 볼록 사각형, 크기 변화 0.5~2배, 화면 근처"""
    c = np.asarray(corners, dtype=np.float32)
    if not np.all(np.isfinite(c)) or not cv2.isContourConvex(c.reshape(-1, 1, 2)):
        return False
    a, a0 = cv2.contourArea(c), cv2.contourArea(np.asarray(ref_corners, np.float32))
    if a0 <= 1 or not (0.5 < a / a0 < 2.0):
        return False
    H, W = frame_shape[:2]
    cx, cy = c.mean(axis=0)
    return -0.25 * W < cx < 1.25 * W and -0.25 * H < cy < 1.25 * H


class BoardTracker:
    def __init__(self):
        self.orb = cv2.ORB_create(nfeatures=config.TRACK_ORB_FEATURES, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.ref = None            # (kp 좌표 (N,2), descriptors, 기준 코너)  ※ 모두 축소 좌표
        self.k = 1.0               # 원본 -> 추적용 축소 배율
        self.prev_gray = None
        self.pts = None            # 광류로 따라가는 점 (N,1,2) float32
        self.frame_i = 0
        self.lost = 0              # 연속 실패 프레임 수
        self.status = "no ref"
        self.n_inliers = 0
        self.extra = []            # 추가 추적 영역 (지판 평면 좌표 다각형): 스트럼존 주변
        self._ref_src = None       # 기준 ORB 다시 계산용 (축소 흑백, 축소 코너, 축소 손)
        self._force_reseed = False
        # 지판 코너와 같이 옮길 점들 (스트럼존 코너). 코너에서 계산하면 멀리 있는 스트럼존은 오차가 몇 배로 커지므로
        # 같은 프레임 간 호모그래피 / 같은 ORB 호모그래피를 직접 적용한다. (축소 좌표)
        self.carry = None
        self.ref_carry = None

    # ---------------- 기준 이미지 ----------------
    def set_reference(self, frame, corners, hands=None, save_path=None):
        """캘리브레이션 직후 호출: 현재 프레임의 지판 주변을 기준으로 저장"""
        from fretboard import Fretboard
        k = self.k = _scale_of(frame)          # 속도를 위해 축소한 영상에서 추적 (코너는 원본 좌표로 주고받음)
        corners = np.asarray(corners, np.float64) * k
        hands = _scale_hands(hands, k)
        fb = Fretboard(corners)
        gray = _gray(_resize(frame, k))
        self._ref_src = (gray, corners, hands)
        self._compute_ref()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            cv2.imwrite(save_path, frame)
        self.reset(gray, fb, hands)

    def _compute_ref(self):
        from fretboard import Fretboard
        gray, corners, hands = self._ref_src
        fb = Fretboard(corners)
        mask = region_mask(gray.shape, fb, hands, k=self.k, extra=self.extra)
        kp, des = self.orb.detectAndCompute(gray, mask)
        if des is None or len(kp) < config.TRACK_MIN_MATCHES:
            print(f"[track] 기준 지판 특징점이 부족합니다 ({0 if des is None else len(kp)}개). "
                  "광류 추적만 사용 (조명을 밝게 하거나 지판이 크게 보이게)")
            self.ref = None
        else:
            self.ref = (np.float32([kpt.pt for kpt in kp]), des, np.asarray(corners, np.float64))
            print(f"[track] 기준 지판 저장: ORB 특징점 {len(kp)}개")

    def set_extra(self, plane_polys, carry_plane=None, cur_corners=None):
        """추가 추적 영역 설정 (스트럼존 주변). 지판에서 멀리 떨어진 곳도 정확히 따라가도록
        그 근처 특징점도 같이 쓴다. 기준 ORB 도 다시 계산.
        carry_plane: 지판과 같이 옮길 점들의 지판 평면 좌표 (스트럼존 코너), cur_corners: 지금 지판 코너(원본 좌표)"""
        from fretboard import Fretboard
        self.extra = [np.asarray(p, np.float64) for p in (plane_polys or [])]
        if self._ref_src is not None:
            self._compute_ref()
        self._force_reseed = True
        self.carry = self.ref_carry = None
        if carry_plane is not None:
            if self._ref_src is not None:
                self.ref_carry = Fretboard(self._ref_src[1]).to_image(carry_plane)
            if cur_corners is not None:
                self.carry = Fretboard(np.asarray(cur_corners, np.float64) * self.k).to_image(carry_plane)
            else:
                self.carry = None if self.ref_carry is None else self.ref_carry.copy()

    @property
    def carry_out(self):
        """옮겨진 점들 (원본 좌표) 또는 None"""
        return None if self.carry is None else self.carry / self.k

    def load_reference(self, path, corners):
        if not path or not os.path.exists(path):
            return False
        img = cv2.imread(path)
        if img is None:
            return False
        self.set_reference(img, corners)
        self.prev_gray, self.pts = None, None      # 저장된 사진은 지금 프레임이 아니므로 광류 시작점으로 안 씀
        self.lost = config.TRACK_LOST_RELOCATE      # 시작하자마자 ORB로 현재 위치 찾기
        self.status = "relocating"
        return True

    def reset(self, gray, fb, hands=None):
        self.prev_gray = gray
        self.pts = self._seed(gray, fb, hands)
        self.lost = 0
        self.status = "ok"

    def _seed(self, gray, fb, hands):
        m = region_mask(gray.shape, fb, hands, k=self.k, extra=self.extra)
        p = cv2.goodFeaturesToTrack(gray, config.TRACK_MAX_POINTS, 0.01, 7, mask=m, blockSize=7)
        return p if p is not None else np.zeros((0, 1, 2), np.float32)

    # ---------------- 매 프레임 ----------------
    def _lk(self, gray, hands, fb=None):
        """광류 -> 프레임 간 호모그래피 (또는 None)"""
        if self.prev_gray is None or self.pts is None or len(self.pts) < config.TRACK_MIN_POINTS:
            return None, None
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.pts, None, **LK_PARAMS)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **LK_PARAMS)
        fb_err = np.linalg.norm((self.pts - p0r).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb_err < config.TRACK_FB_ERR)
        if hands:       # 지금 손에 덮였거나 덮이려는 점은 버림 (손 움직임을 따라가지 않게)
            hm = hand_mask(gray.shape, hands, k=self.k)
            for q in (p1, self.pts):
                good &= ~self._on_mask(hm, q)
        a, b = self.pts[good].reshape(-1, 2), p1[good].reshape(-1, 2)
        if len(a) < config.TRACK_MIN_POINTS:
            return None, None
        # 점이 지판 한쪽(예: 손 안 가린 헤드 쪽)에만 몰려 있으면 원근(호모그래피)은 반대쪽 끝에서 크게 틀어짐
        # -> 그럴 땐 이동+회전+크기만(부분 아핀) 추정
        spread = 1.0
        if fb is not None:
            px = fb.to_plane(a)[:, 0]
            x0, x1 = config.TRACK_REGION[:2]
            spread = (np.percentile(px, 95) - np.percentile(px, 5)) / (x1 - x0)
        if spread >= config.TRACK_MIN_SPREAD and config.TRACK_LK_MODEL == "homography":
            H, inl = cv2.findHomography(a, b, cv2.RANSAC, config.TRACK_RANSAC_PX)
        elif spread >= config.TRACK_MIN_SPREAD:
            # 프레임 사이 원근 변화는 아주 작으므로 아핀(6자유도)으로: 점이 한쪽(넥)에 몰려도
            # 멀리 있는 스트럼존으로 외삽할 때 덜 튐. 원근은 ORB 재정렬(호모그래피)이 맞춰 줌
            A, inl = cv2.estimateAffine2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=config.TRACK_RANSAC_PX)
            H = None if A is None else np.vstack([A, [0, 0, 1]])
        else:
            A, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                                 ransacReprojThreshold=config.TRACK_RANSAC_PX)
            H = None if A is None else np.vstack([A, [0, 0, 1]])
        if H is None or inl.sum() < config.TRACK_MIN_POINTS or inl.mean() < 0.5:
            return None, None
        self.n_inliers = int(inl.sum())
        return H, b[inl.ravel() == 1].reshape(-1, 1, 2).astype(np.float32)

    @staticmethod
    def _on_mask(m, pts):
        xy = np.round(pts.reshape(-1, 2)).astype(int)
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < m.shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < m.shape[0])
        out = np.zeros(len(xy), bool)
        out[inside] = m[xy[inside, 1], xy[inside, 0]] > 0
        return out

    def _orb(self, gray, fb=None, hands=None):
        """기준 이미지와 ORB 매칭 -> 기준 사진 -> 현재 프레임 호모그래피 (또는 None)"""
        if self.ref is None:
            return None
        if fb is not None:       # 현재 위치 근처만 (넓게)
            mask = region_mask(gray.shape, fb, hands, config.TRACK_ORB_SEARCH, self.k, self.extra)
        else:                    # 놓쳤으면 화면 전체
            mask = np.full(gray.shape, 255, np.uint8)
            if hands:
                mask[hand_mask(gray.shape, hands, k=self.k) > 0] = 0
        kp, des = self.orb.detectAndCompute(gray, mask)
        if des is None or len(kp) < config.TRACK_MIN_MATCHES:
            return None
        ref_xy, ref_des, ref_corners = self.ref
        pairs = self.matcher.knnMatch(ref_des, des, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < config.TRACK_ORB_RATIO * p[1].distance]
        if len(good) < config.TRACK_MIN_MATCHES:
            return None
        src = ref_xy[[m.queryIdx for m in good]]
        dst = np.float32([kp[m.trainIdx].pt for m in good])
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, config.TRACK_RANSAC_PX * 1.5)
        if H is None or inl.sum() < config.TRACK_MIN_MATCHES:
            return None
        corners = warp_points(H, ref_corners)
        return H if _quad_ok(corners, ref_corners, gray.shape) else None

    def update(self, frame, fb, hands=None):
        """fb.corners 를 현재 프레임 위치로 옮긴 새 코너 반환 (못 따라가면 None = 마지막 위치 유지)"""
        from fretboard import Fretboard
        k = _scale_of(frame)
        if self.ref is not None and abs(k - self.k) > 1e-6:
            self.ref = None                     # 기준 사진과 해상도 비율이 다르면 재정렬 불가 (다시 'f')
        self.k = k
        fb = Fretboard(fb.corners * k, fb.far_fret)
        hands = _scale_hands(hands, k)
        gray = _gray(_resize(frame, k))
        self.frame_i += 1
        ref_corners = self.ref[2] if self.ref is not None else fb.corners
        corners = None
        n4 = 4
        P = fb.corners if self.carry is None else np.vstack([fb.corners, self.carry])
        P_new = None

        H, kept = self._lk(gray, hands, fb)
        if H is not None:
            P_lk = warp_points(H, P)
            c = P_lk[:n4]
            # 넥은 줄/나뭇결이 길이 방향으로 나 있고 프렛은 반복 무늬라, 광류가 넥 방향으로 한 칸 미끄러질 수 있음
            # -> 한 프레임에 너무 많이 움직이면 광류를 믿지 않고 기준 사진(ORB)으로 확인
            length = np.linalg.norm(fb.corners[1] - fb.corners[0])
            jump = np.linalg.norm(c - fb.corners, axis=1).max()
            if _quad_ok(c, ref_corners, gray.shape) and jump < config.TRACK_MAX_JUMP * length:
                corners, P_new = c, P_lk
            else:
                H = None
        # ORB 재정렬: 주기적으로(drift 보정) 또는 광류 실패 시
        need_orb = corners is None or self.frame_i % config.TRACK_REANCHOR_EVERY == 0
        if need_orb and self.ref is not None:
            wide = self.lost >= config.TRACK_LOST_RELOCATE
            H_orb = self._orb(gray, None if wide else fb, hands)
            if H_orb is not None:
                P_orb = warp_points(H_orb, ref_corners)
                if self.carry is not None:          # 기준 스트럼존 위치를 모르면 지금 값 유지
                    extra_orb = (warp_points(H_orb, self.ref_carry) if self.ref_carry is not None
                                 else P[n4:])
                    P_orb = np.vstack([P_orb, extra_orb])
                c_orb = P_orb[:n4]
                if corners is None:
                    corners, P_new = c_orb, P_orb
                elif (np.linalg.norm(P_orb - P_new, axis=1).max()
                      < config.TRACK_REANCHOR_MAX_DIFF * np.linalg.norm(corners[1] - corners[0]) + 10):
                    # 광류 결과와 크게 다르면 (오른손이 바디를 가려 ORB가 넥 매칭만으로 스트럼존을 외삽한 경우 등) 무시
                    a = config.TRACK_REANCHOR_BLEND
                    P_new = (1 - a) * P_new + a * P_orb
                    corners = P_new[:n4]

        if corners is None:
            self.lost += 1
            self.status = "LOST" if self.ref is not None or self.lost > 2 else "lk lost"
            self.prev_gray = gray
            # 놓친 상태에서도 다음 프레임 광류를 위해 마지막 위치 기준으로 점을 다시 뿌림
            self.pts = self._seed(gray, fb, hands)
            return None

        self.lost = 0
        if self.carry is not None:
            self.carry = P_new[n4:]
        self.status = f"ok {self.n_inliers}pt" if H is not None else "ok (orb)"
        new_fb = Fretboard(corners, fb.far_fret)
        # 점이 줄면 다시 뿌림, 아니면 살아남은 점을 계속 사용
        if (kept is None or len(kept) < config.TRACK_RESEED_BELOW or self.frame_i % 30 == 0
                or self._force_reseed):
            self._force_reseed = False
            self.pts = self._seed(gray, new_fb, hands)
        else:
            self.pts = kept
        self.prev_gray = gray
        return corners / k
