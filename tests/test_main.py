from datetime import datetime, timedelta, timezone

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from app.analyzer import FrameResult
from app.temporal import FrameObservation

JPEG = cv2.imencode(".jpg", np.zeros((360, 640, 3), np.uint8))[1].tobytes()


@pytest.fixture
def client(monkeypatch):
    main.states.clear()
    sent = []

    def fake_post(url, json, headers, timeout):
        sent.append((url, json, headers["Authorization"]))
        return httpx.Response(201, request=httpx.Request("POST", url))

    monkeypatch.setattr(main.httpx, "post", fake_post)
    test_client = TestClient(main.app)
    test_client.sent = sent
    return test_client


def start(client, session_id="s1", token="t1"):
    return client.post("/start", json={"session_id": session_id, "access_token": token})


def send_frame(client, session_id="s1"):
    return client.post("/frame", content=JPEG, headers={main.SESSION_HEADER: session_id})


def test_real_models_run_on_a_frame(client):
    start(client)
    response = send_frame(client)
    assert response.status_code == 200
    assert response.json()["active"] == []


def test_frame_without_start_is_rejected(client):
    assert send_frame(client).status_code == 409


def test_invalid_image_is_rejected(client):
    start(client)
    assert client.post("/frame", content=b"x").status_code == 400


def test_phone_event_is_sent_to_backend_with_user_token(client, monkeypatch):
    t0, frames = datetime.now(timezone.utc), iter(range(100))

    def phone_in_hand(image, context, now):
        return FrameResult(FrameObservation(t0 + timedelta(seconds=next(frames)), face_visible=True,
                                            phone_visible=True))

    monkeypatch.setattr(main.analyzer, "analyze", phone_in_hand)
    start(client)
    for _ in range(4):
        status = send_frame(client).json()
    assert status["active"] == ["distraction"]
    assert status["distraction_count"] == 1  # 끝나기 전, 시작되는 순간 이미 센다
    client.post("/token", json={"access_token": "t2"})
    stopped = client.post("/stop").json()
    assert (stopped["distraction_count"], stopped["sent_count"], stopped["running"]) == (1, 1, False)
    url, body, authorization = client.sent[0]
    assert url.endswith("/ai/cv/sessions/s1/events")
    assert body["event_type"] == "distraction"
    assert authorization == "Bearer t2"


def test_sessions_are_separate_and_resume_keeps_baseline(client):
    start(client, "a")
    start(client, "b")
    main.states["a"].context.baseline = 5.0
    client.post("/stop", headers={main.SESSION_HEADER: "a"})
    start(client, "a")
    assert main.states["a"].context.baseline == 5.0
    assert main.states["b"].context.baseline is None


def test_zero_length_event_is_sent_with_end_after_start(client, monkeypatch):
    """한 프레임만 걸린 이벤트(start == end)도 백엔드 검증(end > start)을 통과하도록 보낸다."""
    from app.temporal import DetectionEvent
    start(client)
    now = datetime.now(timezone.utc)
    with main.state_lock:
        session = main.states["s1"]
        main._record(session, [DetectionEvent("drowsy", now, now)])
    client.post("/stop", headers={main.SESSION_HEADER: "s1"})
    _, body, _ = client.sent[0]
    assert datetime.fromisoformat(body["end_time"]) > datetime.fromisoformat(body["start_time"])
