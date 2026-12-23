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
    monkeypatch.setattr(main, "VERIFY_SESSION_OWNER", False)  # 소유 확인은 아래 별도 테스트에서 다룬다
    test_client = TestClient(main.app)
    test_client.sent = sent
    test_client.keys = {}
    return test_client


def start(client, session_id="s1", token="t1"):
    res = client.post("/start", json={"session_id": session_id, "access_token": token})
    if res.status_code == 200:
        client.keys[session_id] = res.json()["key"]
    return res


def auth(client, session_id="s1"):
    return {main.SESSION_HEADER: session_id, main.KEY_HEADER: client.keys.get(session_id, "")}


def send_frame(client, session_id="s1"):
    return client.post("/frame", content=JPEG, headers=auth(client, session_id))


def test_real_models_run_on_a_frame(client):
    start(client)
    response = send_frame(client)
    assert response.status_code == 200
    assert response.json()["active"] == []


def test_frame_without_start_is_rejected(client):
    assert send_frame(client).status_code == 409


def test_invalid_image_is_rejected(client):
    start(client)
    assert client.post("/frame", content=b"x", headers=auth(client)).status_code == 400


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
    client.post("/token", json={"access_token": "t2"}, headers=auth(client))
    stopped = client.post("/stop", headers=auth(client)).json()
    assert (stopped["distraction_count"], stopped["sent_count"], stopped["running"]) == (1, 1, False)
    url, body, authorization = client.sent[0]
    assert url.endswith("/ai/cv/sessions/s1/events")
    assert body["event_type"] == "distraction"
    assert authorization == "Bearer t2"


def test_sessions_are_separate_and_resume_keeps_baseline(client):
    start(client, "a")
    start(client, "b")
    main.states["a"].context.baseline = 5.0
    client.post("/stop", headers=auth(client, "a"))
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
    client.post("/stop", headers=auth(client))
    _, body, _ = client.sent[0]
    assert datetime.fromisoformat(body["end_time"]) > datetime.fromisoformat(body["start_time"])


def test_other_user_cannot_use_a_session_without_its_key(client):
    start(client)
    no_key = {main.SESSION_HEADER: "s1"}
    wrong = {main.SESSION_HEADER: "s1", main.KEY_HEADER: "nope"}
    for headers in (no_key, wrong):
        assert client.post("/frame", content=JPEG, headers=headers).status_code == 403
        assert client.get("/status", headers=headers).json() == {"running": False}
        assert client.post("/token", json={"access_token": "x"}, headers=headers).status_code == 403
    client.post("/stop", headers=wrong)  # 남이 멈출 수 없다
    assert main.states["s1"].running is True


def test_start_requires_owner_of_the_study_session(client, monkeypatch):
    monkeypatch.setattr(main, "VERIFY_SESSION_OWNER", True)
    calls = []

    def fake_get(url, headers, timeout):
        calls.append((url, headers["Authorization"]))
        code = 200 if headers["Authorization"] == "Bearer owner" else 404
        return httpx.Response(code, request=httpx.Request("GET", url))

    monkeypatch.setattr(main.httpx, "get", fake_get)
    assert start(client, "s9", "stranger").status_code == 403
    assert "s9" not in main.states
    assert start(client, "s9", "owner").status_code == 200
    assert calls[-1][0].endswith("/sessions/s9")


def test_start_fails_closed_when_backend_unreachable(client, monkeypatch):
    monkeypatch.setattr(main, "VERIFY_SESSION_OWNER", True)

    def boom(url, headers, timeout):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(main.httpx, "get", boom)
    assert start(client).status_code == 503
