"""웹캠이나 영상으로 감지 결과를 눈으로 확인한다. 백엔드 전송은 하지 않는다. q 키로 종료.

    python demo.py                                  # 웹캠
    python demo.py --source a.mp4 --save out.mp4    # 창 없이 영상으로 저장
"""

import argparse
from datetime import datetime, timedelta, timezone

import cv2

from app.analyzer import EYE_THRESHOLD, MOUTH_THRESHOLD, FrameAnalyzer, SessionContext
from app.temporal import EventDetector

GREEN, RED = (0, 200, 0), (0, 0, 255)
BOX_THICKNESS = 1       # 바운딩 박스 선 두께(픽셀). 1이 가장 얇다


def draw(frame, result, phones, detector) -> None:
    rows = [("EYE CLOSED", result.eye_closed, EYE_THRESHOLD),
            ("MOUTH OPEN", result.mouth_open, MOUTH_THRESHOLD)]
    for i, (cx, cy, side) in enumerate(result.parts):
        _, prob, threshold = rows[i // 2]
        cv2.rectangle(frame, (int(cx - side / 2), int(cy - side / 2)),
                      (int(cx + side / 2), int(cy + side / 2)), RED if prob >= threshold else GREEN, BOX_THICKNESS)
    for x1, y1, x2, y2, conf in phones:
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), RED, BOX_THICKNESS)
        cv2.putText(frame, f"PHONE {conf:.2f}", (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, RED, 1, cv2.LINE_AA)
    for i, (name, prob, threshold) in enumerate(rows):
        cv2.putText(frame, f"{name} {prob:.2f}", (10, 25 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    RED if prob >= threshold else GREEN, 2)
    face = result.observation.face_visible
    status = ",".join(detector.active_event_types).upper() or ("NORMAL" if face else "NO FACE")
    pose = f"TURN {result.turn:+.0f}" if result.turn is not None else ("LOOK FORWARD" if face else "")
    cv2.putText(frame, f"{status}  {pose}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                GREEN if status == "NORMAL" else RED, 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="카메라 번호 또는 영상 경로")
    parser.add_argument("--save", help="지정하면 창 대신 영상 파일로 저장")
    args = parser.parse_args()

    is_camera = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_camera else args.source)
    if not cap.isOpened():
        raise SystemExit(f"열 수 없습니다: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    start, index, writer = datetime.now(timezone.utc), 0, None
    analyzer, context, detector = FrameAnalyzer(), SessionContext(), EventDetector()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # 영상 파일은 처리 속도와 무관하게 영상 시각으로 지속 시간을 잰다
        now = datetime.now(timezone.utc) if is_camera else start + timedelta(seconds=index / fps)
        index += 1
        result = analyzer.analyze(frame, context, now)
        detector.update(result.observation)
        draw(frame, result, context.phones, detector)
        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
            writer.write(frame)
        else:
            cv2.imshow("detector", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
