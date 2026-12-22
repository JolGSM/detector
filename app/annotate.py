"""판정에 쓴 눈·입·핸드폰 위치를 프레임 위에 얇은 박스로 그린다 (세션 화면의 "AI 분석 화면"용).

기본은 초록색, 눈 감김·하품·핸드폰처럼 문제로 판정한 부분은 빨간색이다.
"""

import cv2
import numpy as np

from app.analyzer import EYE_THRESHOLD, MOUTH_THRESHOLD, FrameResult

GREEN = (0, 200, 0)     # BGR
RED = (0, 0, 255)
LINE = 1                # 가장 얇은 선
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.3        # 작은 글씨
TEXT_LINE = 1


def _box(image: np.ndarray, x1: float, y1: float, x2: float, y2: float, color: tuple, label: str) -> None:
    p1, p2 = (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))
    cv2.rectangle(image, p1, p2, color, LINE, cv2.LINE_AA)
    cv2.putText(image, label, (p1[0], max(p1[1] - 3, 8)), FONT, FONT_SCALE, color, TEXT_LINE, cv2.LINE_AA)


def annotate(image: np.ndarray, result: FrameResult, phones: list[list[float]]) -> np.ndarray:
    """image(BGR)를 복사해 박스를 그려 돌려준다."""
    out = image.copy()
    if len(result.parts) == 3:
        eye_color = RED if result.eye_closed >= EYE_THRESHOLD else GREEN
        mouth_color = RED if result.mouth_open >= MOUTH_THRESHOLD else GREEN
        for i, (cx, cy, side) in enumerate(result.parts):
            half = side / 2
            if i < 2:
                label = f"eye {result.eye_closed:.2f}" if i == 0 else ""
                color = eye_color
            else:
                label, color = f"mouth {result.mouth_open:.2f}", mouth_color
            _box(out, cx - half, cy - half, cx + half, cy + half, color, label)
    for x1, y1, x2, y2, conf in phones:
        _box(out, x1, y1, x2, y2, RED, f"phone {conf:.2f}")
    return out
