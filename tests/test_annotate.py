import numpy as np

from app.analyzer import EYE_THRESHOLD, MOUTH_THRESHOLD, FrameResult
from app.annotate import GREEN, RED, annotate
from app.temporal import FrameObservation

PARTS = [(40.0, 40.0, 20.0), (100.0, 40.0, 20.0), (70.0, 90.0, 30.0)]


def colors(image):
    """그려진 픽셀의 색 집합 (검은 배경 제외)."""
    return {tuple(int(v) for v in px) for px in image.reshape(-1, 3) if px.any()}


def test_normal_frame_is_green_only():
    image = np.zeros((120, 140, 3), np.uint8)
    out = annotate(image, FrameResult(FrameObservation(timestamp=None), parts=PARTS), [])
    assert GREEN in colors(out) and RED not in colors(out)
    assert not image.any()  # 원본은 건드리지 않는다


def test_closed_eyes_and_yawn_turn_red():
    image = np.zeros((120, 140, 3), np.uint8)
    result = FrameResult(FrameObservation(timestamp=None), eye_closed=EYE_THRESHOLD, mouth_open=MOUTH_THRESHOLD,
                         parts=PARTS)
    assert RED in colors(annotate(image, result, []))
    assert GREEN not in colors(annotate(image, result, []))


def test_phone_is_drawn_red_and_no_face_is_ok():
    image = np.zeros((120, 140, 3), np.uint8)
    out = annotate(image, FrameResult(FrameObservation(timestamp=None)), [[10, 10, 50, 60, 0.8]])
    assert RED in colors(out)
