"""JolGSM 졸음·딴짓 감지 서버.

브라우저(학습 세션 화면)가 웹캠 프레임(JPEG)을 POST /frame 으로 보내면 판정하고,
이벤트가 확정되면 백엔드 POST /ai/cv/sessions/{session_id}/events 로 사용자 토큰을 붙여 전송한다.
API는 front_end/detector-helper/server.py 와 같다 (프론트 lib/api/detector.ts 를 그대로 쓴다).

환경변수:
- BACKEND_URL        백엔드 gateway 주소 (기본: http://localhost:8000)
- DETECTOR_PORT      python -m app.main 으로 실행할 때의 포트 (기본: 8765)
"""

from __future__ import annotations

import base64
import json
import logging
import os
import queue
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import cv2
import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from app.analyzer import FrameAnalyzer, SessionContext
from app.annotate import annotate
from app.temporal import DetectionEvent, EventDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [detector] %(message)s")
log = logging.getLogger("detector")

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000").rstrip("/")
SEND_TIMEOUT_SECONDS = 10.0
MIN_EVENT_LENGTH = timedelta(seconds=1)
# 박스를 그린 프레임을 ai-service 로 보내 세션 화면("AI 분석 화면")에 띄운다. 비워 두면 끈다.
STREAM_WS_BASE = os.environ.get("STREAM_WS_BASE", "wss://jolgsm.https.gsmsv.site").rstrip("/")
STREAM_JPEG_QUALITY = 60
# 시작할 때 토큰의 사용자가 그 학습 세션의 주인인지 백엔드로 확인한다 (로컬 단독 실행에서는 끌 수 있다)
VERIFY_SESSION_OWNER = os.environ.get("VERIFY_SESSION_OWNER", "1") != "0"

analyzer = FrameAnalyzer()
analyzer.analyze(np.zeros((480, 640, 3), dtype=np.uint8), SessionContext(), datetime.now(timezone.utc))
log.info("모델 준비 완료, 백엔드: %s", BACKEND_URL)


SESSION_HEADER = "X-Detector-Session"
KEY_HEADER = "X-Detector-Key"  # /start 때 발급, 이후 요청마다 보내야 한다 (세션 ID만 알아서는 조작 불가)
IDLE_SESSION_SECONDS = 30 * 60  # 오래 쓰이지 않은 세션 상태는 정리한다


@dataclass
class SessionState:
    session_id: str
    access_token: str
    key: str = field(default_factory=lambda: secrets.token_urlsafe(24))
    events: EventDetector = field(default_factory=EventDetector)
    context: SessionContext = field(default_factory=SessionContext)  # 재개해도 기준 자세를 유지한다
    drowsy_count: int = 0
    distraction_count: int = 0
    sent_count: int = 0
    failed_count: int = 0
    last_error: str | None = None
    running: bool = True
    pending: int = 0  # 아직 백엔드로 전송 중인 이벤트 수 (이 세션 것만 기다리려고)
    last_seen: float = field(default_factory=time.monotonic)
    frame_q: "queue.Queue[dict]" = field(default_factory=lambda: queue.Queue(maxsize=1))  # 최신 1장만
    stream_thread: threading.Thread | None = None


state_lock = threading.Lock()
# 세션 ID → 상태. 여러 사용자가 동시에 써도 서로의 프레임·토큰·카운터가 섞이지 않는다.
states: dict[str, SessionState] = {}
pending_done = threading.Condition(state_lock)


def _prune_locked() -> None:
    now = time.monotonic()
    for sid in [k for k, v in states.items() if not v.running and v.pending == 0 and now - v.last_seen > IDLE_SESSION_SECONDS]:
        del states[sid]


def _get_session(request: Request) -> SessionState:
    """요청이 가리키는 세션을 찾는다. 헤더가 없으면 세션이 하나뿐일 때만 그 세션(로컬 단독 실행 호환)."""
    sid = request.headers.get(SESSION_HEADER)
    with state_lock:
        if sid:
            session = states.get(sid)
        elif len(states) == 1:
            session = next(iter(states.values()))
        else:
            session = None
        if session is None:
            raise HTTPException(status_code=409, detail="감지가 시작되지 않았습니다")
        if not secrets.compare_digest(request.headers.get(KEY_HEADER, ""), session.key):
            raise HTTPException(status_code=403, detail="이 감지 세션에 대한 권한이 없습니다")
        session.last_seen = time.monotonic()
        return session


# 프레임 처리 응답이 백엔드 전송 때문에 늦어지지 않도록 전송은 별도 스레드에서 처리
send_queue: "queue.Queue[tuple[SessionState, DetectionEvent]]" = queue.Queue()


def _sender_loop() -> None:
    while True:
        session, event = send_queue.get()
        try:
            res = httpx.post(
                f"{BACKEND_URL}/ai/cv/sessions/{session.session_id}/events",
                json={
                    "event_type": event.event_type,
                    "start_time": event.start_time.isoformat(),
                    # 백엔드는 end_time > start_time 이어야 받는다 (한 프레임만 걸린 이벤트는 둘이 같다)
                    "end_time": max(event.end_time, event.start_time + MIN_EVENT_LENGTH).isoformat(),
                },
                headers={"Authorization": f"Bearer {session.access_token}"},
                timeout=SEND_TIMEOUT_SECONDS,
            )
            res.raise_for_status()
            session.sent_count += 1
            session.last_error = None  # 이후 전송이 성공하면 지난 오류 표시는 지운다
            log.info("이벤트 전송: session=%s %s", session.session_id, event.event_type)
        except httpx.HTTPError as e:
            session.failed_count += 1
            detail = getattr(getattr(e, "response", None), "text", "") or str(e)
            session.last_error = f"이벤트 전송 실패: {detail[:200]}"
            log.warning("%s", session.last_error)
        finally:
            with pending_done:
                session.pending -= 1
                pending_done.notify_all()
            send_queue.task_done()


threading.Thread(target=_sender_loop, daemon=True).start()


def _stream_loop(session: SessionState) -> None:
    """이 세션의 박스 프레임을 ai-service ingest WebSocket 으로 보낸다. 끊기면 다시 연결한다."""
    try:
        import websocket  # websocket-client
    except ImportError:
        log.warning("websocket-client 가 없어 박스 프레임 전송을 끕니다")
        return
    url = f"{STREAM_WS_BASE}/ws/cv/sessions/{session.session_id}/stream/ingest"
    ws = None
    while session.running:
        try:
            payload = session.frame_q.get(timeout=1.0)
        except queue.Empty:
            continue
        try:
            if ws is None:
                ws = websocket.create_connection(
                    url, header=[f"Authorization: Bearer {session.access_token}"], timeout=5)
                log.info("박스 프레임 스트림 연결: session=%s", session.session_id)
            ws.send(json.dumps(payload))
        except Exception as e:  # noqa: BLE001 — 스트림 실패가 감지에 영향을 주면 안 된다
            log.warning("박스 프레임 전송 실패(재연결 예정): %s", e)
            try:
                if ws is not None:
                    ws.close()
            except Exception:  # noqa: BLE001
                pass
            ws = None
            time.sleep(2)
    try:
        if ws is not None:
            ws.close()
    except Exception:  # noqa: BLE001
        pass


def _ensure_stream(session: SessionState) -> None:
    # state_lock 을 잡은 채로 부른다
    if STREAM_WS_BASE and (session.stream_thread is None or not session.stream_thread.is_alive()):
        session.stream_thread = threading.Thread(target=_stream_loop, args=(session,), daemon=True)
        session.stream_thread.start()


def _queue_annotated(session: SessionState, image: np.ndarray, result, status: dict) -> None:
    if not STREAM_WS_BASE:
        return
    try:
        ok, buf = cv2.imencode(".jpg", annotate(image, result, list(session.context.phones)),
                               [cv2.IMWRITE_JPEG_QUALITY, STREAM_JPEG_QUALITY])
        if not ok:
            return
        active = status.get("active") or []
        state = "drowsy" if "drowsy" in active else "distraction" if "distraction" in active else "normal"
        payload = {"session_id": session.session_id, "frame": base64.b64encode(buf).decode(),
                   "status": state, "perclos": status.get("perclos", 0)}
        if session.frame_q.full():
            try:
                session.frame_q.get_nowait()
            except queue.Empty:
                pass
        session.frame_q.put_nowait(payload)
    except Exception as e:  # noqa: BLE001
        log.warning("박스 프레임 생성 실패: %s", e)


def _count_started(session: SessionState, before: set[str]) -> None:
    """이번 프레임에서 새로 시작된 이벤트를 바로 센다 (끝나길 기다리면 핸드폰을 든 동안 +1이 안 보인다)."""
    # state_lock 을 잡은 채로 부른다
    for kind in set(session.events.active_event_types) - before:
        if kind == "drowsy":
            session.drowsy_count += 1
        else:
            session.distraction_count += 1


def _record(session: SessionState, events: list[DetectionEvent]) -> None:
    # state_lock 을 잡은 채로 부른다
    for event in events:
        # 카운터는 이벤트가 시작될 때 이미 올렸다 (_count_started). 여기서는 백엔드 전송만 한다
        session.pending += 1
        send_queue.put((session, event))


def _verify_owner(session_id: str, access_token: str) -> None:
    """이 토큰의 사용자가 해당 학습 세션의 주인인지 백엔드에 확인한다 (남의 세션으로 감지를 시작하지 못하게)."""
    if not VERIFY_SESSION_OWNER:
        return
    try:
        res = httpx.get(f"{BACKEND_URL}/sessions/{session_id}",
                        headers={"Authorization": f"Bearer {access_token}"}, timeout=SEND_TIMEOUT_SECONDS)
    except httpx.HTTPError:
        raise HTTPException(status_code=503, detail="백엔드에 연결할 수 없어 세션을 확인하지 못했습니다")
    if res.status_code in (401, 403, 404):
        raise HTTPException(status_code=403, detail="내 학습 세션이 아니거나 로그인이 만료되었습니다")
    if res.status_code >= 400:
        raise HTTPException(status_code=503, detail="세션을 확인하지 못했습니다")


def _status(session: SessionState | None) -> dict:
    if session is None:
        return {"running": False}
    return {
        "running": session.running,
        "session_id": session.session_id,
        "active": session.events.active_event_types,
        "perclos": round(session.events.perclos, 3),
        "drowsy_count": session.drowsy_count,
        "distraction_count": session.distraction_count,
        "sent_count": session.sent_count,
        "failed_count": session.failed_count,
        "last_error": session.last_error,
    }


app = FastAPI(title="JolGSM Detector")


class StartRequest(BaseModel):
    session_id: str
    access_token: str


class TokenRequest(BaseModel):
    access_token: str


@app.get("/health")
def health() -> dict:
    return {"ok": True, "backend_url": BACKEND_URL}


@app.post("/start")
def start(req: StartRequest) -> dict:
    """감지 시작. 같은 세션으로 다시 부르면(일시정지 후 재개) 누적 횟수를 유지한다."""
    _verify_owner(req.session_id, req.access_token)
    with state_lock:
        _prune_locked()
        session = states.get(req.session_id)
        if session is not None:
            session.access_token = req.access_token
            session.events = EventDetector()
            session.running = True
            session.last_seen = time.monotonic()
        else:
            session = states[req.session_id] = SessionState(session_id=req.session_id, access_token=req.access_token)
        _ensure_stream(session)
        return {**_status(session), "key": session.key}


@app.post("/token")
def update_token(req: TokenRequest, request: Request) -> dict:
    """세션이 길어져 액세스 토큰이 재발급되면 프론트가 새 토큰을 넘겨준다."""
    session = _get_session(request)
    with state_lock:
        session.access_token = req.access_token
        return _status(session)


@app.post("/frame")
async def frame(request: Request) -> dict:
    """JPEG 프레임 1장을 판정한다. 본문은 image/jpeg 바이트."""
    body = await request.body()
    image = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="JPEG 이미지를 해석할 수 없습니다")
    session = _get_session(request)
    with state_lock:
        if not session.running:
            raise HTTPException(status_code=409, detail="감지가 시작되지 않았습니다")
    result = await run_in_threadpool(analyzer.analyze, image, session.context, datetime.now(timezone.utc))
    with state_lock:
        if session.running:
            before = set(session.events.active_event_types)
            finished = session.events.update(result.observation)
            _count_started(session, before)
            _record(session, finished)
        status = _status(session)
    _queue_annotated(session, image, result, status)
    return status


@app.post("/stop")
def stop(request: Request) -> dict:
    """감지 종료(일시정지 포함). 진행 중이던 이벤트를 확정하고 이 세션의 전송이 끝날 때까지 기다린다."""
    try:
        session = _get_session(request)
    except HTTPException:
        return {"running": False}
    with state_lock:
        if session.running:
            _record(session, session.events.flush())
            session.running = False
        deadline = time.monotonic() + SEND_TIMEOUT_SECONDS * 2
        while session.pending > 0 and time.monotonic() < deadline:
            pending_done.wait(timeout=1.0)
        return _status(session)


@app.get("/status")
def status(request: Request) -> dict:
    try:
        session = _get_session(request)
    except HTTPException:
        return {"running": False}
    with state_lock:
        return _status(session)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("DETECTOR_PORT", "8765")))
