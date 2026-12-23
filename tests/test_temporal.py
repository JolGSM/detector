from datetime import datetime, timedelta, timezone

from app.temporal import (
    DISTRACTION,
    DROWSY,
    EVENT_COOLDOWN_SECONDS,
    FACE_LOST_SECONDS,
    MICROSLEEP_SECONDS,
    OBJECT_HELD_SECONDS,
    PERCLOS_MIN_SECONDS,
    EventDetector,
    FrameObservation,
)

T0 = datetime(2026, 7, 9, 12, 0, 0, tzinfo=timezone.utc)
FPS = 10


def run_frames(detector: EventDetector, specs: list[tuple[float, dict]]):
    """(지속 초, 관측 필드) 목록을 FPS 간격 프레임으로 흘려보내고 이벤트를 모은다."""
    events = []
    t = T0
    for duration, fields in specs:
        for _ in range(int(duration * FPS)):
            obs = FrameObservation(timestamp=t, **fields)
            events.extend(detector.update(obs))
            t += timedelta(seconds=1 / FPS)
    return events


NORMAL = {"face_visible": True, "eyes_closed": False}
EYES_CLOSED = {"face_visible": True, "eyes_closed": True}
NO_FACE = {"face_visible": False}
PHONE = {"face_visible": True, "phone_visible": True}
LOOKING_AWAY = {"face_visible": True, "looking_away": True}


def test_microsleep_generates_drowsy_event():
    detector = EventDetector()
    events = run_frames(detector, [
        (2.0, NORMAL),
        (MICROSLEEP_SECONDS + 1.0, EYES_CLOSED),   # 마이크로슬립 발생
        # 눈을 뜬 뒤에도 PERCLOS가 임계값 아래로 내려갈 때까지는 졸음 상태가 유지되므로
        # 정상 구간을 충분히 길게 줘야 쿨다운까지 경과해 이벤트가 종료 확정된다.
        (12.0, NORMAL),
    ])
    assert len(events) == 1
    event = events[0]
    assert event.event_type == DROWSY
    # start_time은 임계값 경과 시점이 아니라 눈 감김이 시작된 시점으로 backdate된다
    eyes_closed_start = T0 + timedelta(seconds=2.0)
    assert abs((event.start_time - eyes_closed_start).total_seconds()) < 0.2
    assert event.end_time > event.start_time


def test_brief_blink_does_not_generate_event():
    """짧은 깜빡임(0.3초)으로는 이벤트가 생기지 않는다."""
    detector = EventDetector()
    events = run_frames(detector, [
        (2.0, NORMAL),
        (0.3, EYES_CLOSED),
        (EVENT_COOLDOWN_SECONDS + 2.0, NORMAL),
    ])
    assert events == []


def test_face_lost_generates_distraction_event():
    detector = EventDetector()
    events = run_frames(detector, [
        (2.0, NORMAL),
        (FACE_LOST_SECONDS + 1.0, NO_FACE),
        (EVENT_COOLDOWN_SECONDS + 1.0, NORMAL),
    ])
    assert len(events) == 1
    assert events[0].event_type == DISTRACTION


def test_looking_away_then_face_lost_counts_as_one_distraction():
    """고개를 돌리다 얼굴 검출이 끊겨도 지속 시간이 이어진다."""
    detector = EventDetector()
    events = run_frames(detector, [
        (2.0, NORMAL),
        (FACE_LOST_SECONDS * 0.6, LOOKING_AWAY),
        (FACE_LOST_SECONDS * 0.6, NO_FACE),
        (EVENT_COOLDOWN_SECONDS + 1.0, NORMAL),
    ])
    assert len(events) == 1
    assert events[0].event_type == DISTRACTION


def test_brief_glance_does_not_generate_event():
    detector = EventDetector()
    events = run_frames(detector, [
        (2.0, NORMAL),
        (FACE_LOST_SECONDS * 0.5, LOOKING_AWAY),
        (EVENT_COOLDOWN_SECONDS + 1.0, NORMAL),
    ])
    assert events == []


def test_phone_held_generates_distraction_event():
    detector = EventDetector()
    events = run_frames(detector, [
        (2.0, NORMAL),
        (OBJECT_HELD_SECONDS + 1.0, PHONE),
        (EVENT_COOLDOWN_SECONDS + 1.0, NORMAL),
    ])
    assert len(events) == 1
    assert events[0].event_type == DISTRACTION


def test_flush_closes_active_event():
    """세션 종료(flush) 시 진행 중이던 이벤트가 확정되어 반환된다."""
    detector = EventDetector()
    events = run_frames(detector, [
        (2.0, NORMAL),
        (MICROSLEEP_SECONDS + 1.0, EYES_CLOSED),   # 이벤트 활성 상태로 종료
    ])
    assert events == []
    flushed = detector.flush()
    assert len(flushed) == 1
    assert flushed[0].event_type == DROWSY
    assert detector.active_event_types == []


def test_event_not_ended_before_cooldown():
    """조건 해제 직후(쿨다운 전)에는 이벤트가 아직 종료되지 않는다."""
    detector = EventDetector()
    events = run_frames(detector, [
        (2.0, NORMAL),
        (MICROSLEEP_SECONDS + 1.0, EYES_CLOSED),
        (EVENT_COOLDOWN_SECONDS * 0.5, NORMAL),    # 쿨다운 미경과
    ])
    assert events == []
    assert DROWSY in detector.active_event_types


def test_first_frames_eyes_closed_do_not_trigger_perclos():
    """관측이 거의 없을 때 눈 감김 한두 프레임이 PERCLOS 100%로 계산되어 바로 졸음이 되면 안 된다."""
    detector = EventDetector()
    detector.update(FrameObservation(timestamp=T0, face_visible=True, eyes_closed=True))
    detector.update(FrameObservation(timestamp=T0 + timedelta(seconds=0.5), face_visible=True, eyes_closed=True))
    assert detector.perclos == 0.0
    assert detector.active_event_types == []


def test_perclos_applies_after_enough_observation():
    detector = EventDetector()
    run_frames(detector, [(PERCLOS_MIN_SECONDS + 2.0, EYES_CLOSED)])
    assert detector.perclos == 1.0
