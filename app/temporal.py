"""시간 규칙 기반 졸음/딴짓 이벤트 판정.

프레임별 감지 결과(FrameObservation)를 받아 슬라이딩 윈도우로 상태를 분석하고,
이벤트 상태머신으로 start_time/end_time이 확정된 DetectionEvent를 만든다.

시각은 모두 UTC aware datetime으로 다룬다 (전송 시 ISO 8601 직렬화).
"""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta

# --- 판정 임계값 (실측 후 조정) ---
PERCLOS_WINDOW_SECONDS = 60.0     # PERCLOS 계산 윈도우
PERCLOS_MIN_SECONDS = 10.0        # 얼굴이 보인 관측이 이만큼 쌓이기 전에는 PERCLOS로 판정하지 않음
PERCLOS_THRESHOLD = 0.4           # 윈도우 내 눈 감김 비율 임계값
MICROSLEEP_SECONDS = 1.5          # 연속 눈 감김 지속 시 졸음 (마이크로슬립)
YAWN_SECONDS = 2.5                # 입 열림 지속 시 하품(졸음 신호)
FACE_LOST_SECONDS = 3.0           # 얼굴 미검출 또는 고개 돌림 지속 시 딴짓
OBJECT_HELD_SECONDS = 2.0         # phone/cigar 검출 지속 시 딴짓
EVENT_COOLDOWN_SECONDS = 3.0      # 조건 해제 후 이 시간 동안 재발 없으면 이벤트 종료

DROWSY = "drowsy"
DISTRACTION = "distraction"


@dataclass
class FrameObservation:
    """한 프레임의 감지 결과 요약."""
    timestamp: datetime
    face_visible: bool = False
    eyes_closed: bool = False       # 검출된 눈이 모두 감김
    mouth_open: bool = False
    phone_visible: bool = False
    cigar_visible: bool = False
    looking_away: bool = False      # 고개를 옆으로 돌림


@dataclass
class DetectionEvent:
    """확정된 이벤트. 백엔드 전송 형식과 일치."""
    event_type: str                 # drowsy | distraction
    start_time: datetime
    end_time: datetime


@dataclass
class _ConditionTracker:
    """단일 조건(예: 눈 감김)의 연속 지속 시간을 추적한다."""
    threshold_seconds: float
    started_at: datetime | None = None

    def update(self, active: bool, now: datetime) -> bool:
        """조건이 threshold 이상 지속 중이면 True."""
        if not active:
            self.started_at = None
            return False
        if self.started_at is None:
            self.started_at = now
        return (now - self.started_at).total_seconds() >= self.threshold_seconds


@dataclass
class _EventState:
    """이벤트 유형별 상태머신: 비활성 -> 활성(start 확정) -> 쿨다운 경과 시 종료(end 확정)."""
    event_type: str
    active_since: datetime | None = None
    last_triggered: datetime | None = None

    def update(self, triggered: bool, now: datetime, since: datetime | None = None) -> DetectionEvent | None:
        """조건 판정 결과를 반영하고, 이벤트가 종료되면 DetectionEvent를 반환한다.

        since: 조건이 실제로 시작된 시각. 임계값 경과 후에 triggered가 되므로
        이 값으로 start_time을 backdate해야 지속시간이 정확하다.
        """
        if triggered:
            if self.active_since is None:
                self.active_since = since or now
            self.last_triggered = now
            return None
        if self.active_since is None:
            return None
        if (now - self.last_triggered).total_seconds() >= EVENT_COOLDOWN_SECONDS:
            event = DetectionEvent(self.event_type, self.active_since, self.last_triggered)
            self.active_since = None
            self.last_triggered = None
            return event
        return None

    @property
    def is_active(self) -> bool:
        return self.active_since is not None


class EventDetector:
    """프레임 관측을 누적해 졸음/딴짓 이벤트를 판정한다."""

    def __init__(self) -> None:
        self._window: deque[FrameObservation] = deque()
        self._microsleep = _ConditionTracker(MICROSLEEP_SECONDS)
        self._yawn = _ConditionTracker(YAWN_SECONDS)
        self._face_lost = _ConditionTracker(FACE_LOST_SECONDS)
        self._object_held = _ConditionTracker(OBJECT_HELD_SECONDS)
        self._drowsy_state = _EventState(DROWSY)
        self._distraction_state = _EventState(DISTRACTION)
        self.perclos = 0.0

    def update(self, obs: FrameObservation) -> list[DetectionEvent]:
        """프레임 관측 1건을 반영하고, 이번에 종료 확정된 이벤트 목록을 반환한다."""
        now = obs.timestamp
        self._window.append(obs)
        cutoff = now - timedelta(seconds=PERCLOS_WINDOW_SECONDS)
        while self._window and self._window[0].timestamp < cutoff:
            self._window.popleft()

        # PERCLOS: 얼굴이 보인 프레임 중 눈 감김 프레임 비율
        face_frames = [o for o in self._window if o.face_visible]
        closed_frames = [o for o in face_frames if o.eyes_closed]
        # 관측이 몇 프레임뿐일 때 눈 한 번 감은 것이 100%로 계산되어 바로 졸음이 되는 것을 막는다
        observed = (face_frames[-1].timestamp - face_frames[0].timestamp).total_seconds() if face_frames else 0.0
        enough = observed >= PERCLOS_MIN_SECONDS
        self.perclos = len(closed_frames) / len(face_frames) if enough else 0.0

        microsleep = self._microsleep.update(obs.face_visible and obs.eyes_closed, now)
        yawn = self._yawn.update(obs.face_visible and obs.mouth_open, now)
        # 고개를 많이 돌리면 얼굴 검출 자체가 끊기므로 둘을 하나의 지속 시간으로 잰다
        face_lost = self._face_lost.update(not obs.face_visible or obs.looking_away, now)
        object_held = self._object_held.update(obs.phone_visible or obs.cigar_visible, now)

        drowsy = microsleep or yawn or (self.perclos >= PERCLOS_THRESHOLD)
        distraction = face_lost or object_held

        # 조건이 실제 시작된 시각으로 start_time을 backdate한다.
        # 임계값 충족 여부(on)가 아니라 '진행 중(started_at 존재)' 기준을 쓰는 이유:
        # PERCLOS가 마이크로슬립보다 먼저 발동해도 현재 눈 감김이 시작된 시점이 자연스러운 시작점이다.
        drowsy_since = min(
            (t.started_at for t in (self._microsleep, self._yawn) if t.started_at is not None),
            default=now,
        )
        distraction_since = min(
            (t.started_at for t in (self._face_lost, self._object_held) if t.started_at is not None),
            default=now,
        )

        events: list[DetectionEvent] = []
        for state, triggered, since in (
            (self._drowsy_state, drowsy, drowsy_since),
            (self._distraction_state, distraction, distraction_since),
        ):
            event = state.update(triggered, now, since)
            if event:
                events.append(event)
        return events

    def flush(self) -> list[DetectionEvent]:
        """세션 종료 시 진행 중인 이벤트를 마지막 발동 시각 기준으로 종료 확정한다."""
        events: list[DetectionEvent] = []
        for state in (self._drowsy_state, self._distraction_state):
            if state.is_active:
                events.append(DetectionEvent(state.event_type, state.active_since, state.last_triggered))
                state.active_since = None
                state.last_triggered = None
        return events

    @property
    def active_event_types(self) -> list[str]:
        """현재 진행 중인 이벤트 유형 (화면 표시용)."""
        return [s.event_type for s in (self._drowsy_state, self._distraction_state) if s.is_active]
