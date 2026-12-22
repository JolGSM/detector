"""프레임 -> FrameObservation. 얼굴(MediaPipe) + 눈/입 분류 + 핸드폰(YOLO)을 CPU에서 돌린다.

모델은 모든 세션이 공유하고, 고개 기준 자세와 핸드폰 확인 시각은 세션마다 따로 둔다.
"""

import os
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks.python import BaseOptions, vision

from app.temporal import FrameObservation

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

# --- 눈/입 분류 (MobileNetV3-Small) ---
STATE_INPUT_SIZE = 96
CROP_SCALE = 1.6                # 눈/입 가로 길이 대비 크롭 한 변
EYE_THRESHOLD = 0.535           # 검증 데이터에서 F1이 최대인 값
MOUTH_THRESHOLD = 0.72
# MediaPipe Face Mesh의 양 끝점과 위/아래 점: 눈 2개, 입
EYE_POINTS = [(33, 133, 159, 145), (263, 362, 386, 374)]
MOUTH_POINTS = (61, 291, 0, 17)

# --- 핸드폰 (직접 학습한 YOLO26n) ---
PHONE_INPUT_SIZE = 416
PHONE_CLASS = 0                 # 1 마우스, 2 리모컨은 핸드폰과 구별하려고 함께 학습했다
PHONE_CONFIDENCE = 0.5
BACKGROUND_CONFIDENCE = 0.2     # 시작 직후 이 이상으로 잡힌 것은 모니터 모서리 같은 배경으로 본다
BACKGROUND_IOU = 0.5            # 배경과 이만큼 겹치면 핸드폰으로 세지 않는다
PHONE_INTERVAL_SECONDS = 0.5    # 가장 무거운 모델이라 매 프레임 돌리지 않는다
PHONE_GAP_SECONDS = 1.0         # 이 시간 안의 검출 끊김은 계속 들고 있는 것으로 본다

# --- 시작 자세 ---
BASELINE_SECONDS = 3.0          # 시작 후 이 시간의 고개 각도와 배경을 기준으로 삼는다
LOOKING_AWAY_DEGREES = 15.0     # 평소 자세에서 이만큼 옆으로 돌리면 딴 곳을 보는 것으로 본다


@dataclass
class SessionContext:
    """세션별로 이어지는 값."""
    started: datetime | None = None
    background: list[list[float]] = field(default_factory=list)  # 핸드폰처럼 보이는 배경 물체
    baseline: float | None = None
    baseline_start: datetime | None = None
    baseline_yaws: list[float] = field(default_factory=list)
    phones: list[list[float]] = field(default_factory=list)     # [[x1, y1, x2, y2, 확률]]
    phone_checked: datetime | None = None
    phone_seen: datetime | None = None


@dataclass
class FrameResult:
    observation: FrameObservation
    eye_closed: float = 0.0
    mouth_open: float = 0.0
    turn: float | None = None       # 평소 자세 대비 고개 각도. 기준을 잡는 중이거나 얼굴이 없으면 None
    parts: list[tuple[float, float, float]] = field(default_factory=list)   # 눈, 눈, 입 (cx, cy, 한 변)


def square_crop(image: np.ndarray, cx: float, cy: float, side: float, size: int) -> np.ndarray:
    """(cx, cy) 중심 정사각형을 size x size로 자른다. 화면 밖은 가장자리 픽셀로 채운다."""
    half = side / 2
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    x1, y1 = max(int(round(cx + half)), x0 + 1), max(int(round(cy + half)), y0 + 1)
    h, w = image.shape[:2]
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    crop = image[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
    return cv2.resize(crop, (size, size),
                      interpolation=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)


def _load_session(name: str, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    # 추론이 없을 때 스레드가 CPU를 붙잡고 기다리지 않게 한다 (다른 모델과 코어를 다투는 원인)
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    # 한글 경로에서도 열리도록 바이트로 읽는다
    return ort.InferenceSession((MODELS_DIR / name).read_bytes(), options,
                                providers=["CPUExecutionProvider"])


class FrameAnalyzer:
    def __init__(self) -> None:
        self._landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_buffer=(MODELS_DIR / "face_landmarker.task").read_bytes()),
            num_faces=1, output_facial_transformation_matrixes=True))
        self._state = _load_session("eye_mouth.onnx", threads=1)
        self._phone = _load_session("phone_yolo26n_416.onnx", threads=min(4, os.cpu_count() or 1))
        self._lock = threading.Lock()

    def analyze(self, image: np.ndarray, context: SessionContext, now: datetime) -> FrameResult:
        """BGR 프레임 1장을 판정한다. 여러 스레드에서 불러도 추론은 한 번에 하나씩 한다."""
        with self._lock:
            face = self._find_face(image)
            eye, mouth = self._classify(image, face[0]) if face else (0.0, 0.0)
            if (context.phone_checked is None
                    or (now - context.phone_checked).total_seconds() >= PHONE_INTERVAL_SECONDS):
                context.phones = _drop_background(self._find_phones(image), context, now)
                context.phone_checked = now
        if context.phones:
            context.phone_seen = context.phone_checked
        phone_held = (context.phone_seen is not None
                      and (now - context.phone_seen).total_seconds() <= PHONE_GAP_SECONDS)
        turn = _head_turn(face[1], context, now) if face else None
        observation = FrameObservation(
            timestamp=now,
            face_visible=face is not None,
            eyes_closed=eye >= EYE_THRESHOLD,
            mouth_open=mouth >= MOUTH_THRESHOLD,
            phone_visible=phone_held,
            looking_away=turn is not None and abs(turn) >= LOOKING_AWAY_DEGREES,
        )
        return FrameResult(observation, eye, mouth, turn, face[0] if face else [])

    def _find_face(self, image: np.ndarray):
        """-> ([눈, 눈, 입 크롭 (cx, cy, 한 변)], 고개 좌우 각도). 얼굴이 없으면 None."""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        detected = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not detected.face_landmarks:
            return None
        h, w = image.shape[:2]
        points = np.array([(p.x * w, p.y * h) for p in detected.face_landmarks[0]])
        parts = []
        for indices in [*EYE_POINTS, MOUTH_POINTS]:
            lo, hi = points[list(indices)].min(0), points[list(indices)].max(0)
            cx, cy = (lo + hi) / 2
            parts.append((float(cx), float(cy), float(hi[0] - lo[0]) * CROP_SCALE))
        pose = detected.facial_transformation_matrixes[0]
        return parts, float(np.degrees(np.arctan2(pose[0, 2], pose[2, 2])))

    def _classify(self, image: np.ndarray, parts: list) -> tuple[float, float]:
        """-> (눈 감김 확률: 두 눈 평균, 입 벌림 확률)"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)      # 학습 데이터(적외선)와 같은 흑백
        crops = [square_crop(gray, *part, STATE_INPUT_SIZE) for part in parts]
        x = np.repeat(np.stack(crops)[:, None], 3, axis=1).astype(np.float32)
        probs = 1 / (1 + np.exp(-self._state.run(None, {"x": x})[0]))
        return float(probs[:2, 0].mean()), float(probs[2, 1])

    def _find_phones(self, image: np.ndarray) -> list[list[float]]:
        """-> [[x1, y1, x2, y2, 확률]]"""
        h, w = image.shape[:2]
        size = PHONE_INPUT_SIZE
        ratio = size / max(h, w)
        nh, nw = round(h * ratio), round(w * ratio)
        top, left = (size - nh) // 2, (size - nw) // 2
        canvas = np.full((size, size, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = cv2.resize(image, (nw, nh))
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        rows = self._phone.run(None, {"images": x})[0][0]   # [x1, y1, x2, y2, 확률, 클래스]
        rows = rows[(rows[:, 5] == PHONE_CLASS) & (rows[:, 4] >= BACKGROUND_CONFIDENCE)]
        return [[float((x1 - left) / ratio), float((y1 - top) / ratio),
                 float((x2 - left) / ratio), float((y2 - top) / ratio), float(conf)]
                for x1, y1, x2, y2, conf, _ in rows]


def _iou(a: list[float], b: list[float]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _drop_background(candidates: list[list[float]], context: SessionContext, now: datetime) -> list[list[float]]:
    """시작 직후 보인 것은 배경으로 기억하고, 이후에는 그 자리의 검출을 뺀다."""
    context.started = context.started or now
    if (now - context.started).total_seconds() < BASELINE_SECONDS:
        context.background += [c for c in candidates
                               if all(_iou(c, b) < BACKGROUND_IOU for b in context.background)]
        return []
    return [c for c in candidates if c[4] >= PHONE_CONFIDENCE
            and all(_iou(c, b) < BACKGROUND_IOU for b in context.background)]


def _head_turn(yaw: float, context: SessionContext, now: datetime) -> float | None:
    if context.baseline is None:
        context.baseline_start = context.baseline_start or now
        context.baseline_yaws.append(yaw)
        if (now - context.baseline_start).total_seconds() < BASELINE_SECONDS:
            return None
        context.baseline = float(np.median(context.baseline_yaws))
    return yaw - context.baseline
