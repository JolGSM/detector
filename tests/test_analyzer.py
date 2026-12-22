from datetime import datetime, timedelta, timezone

import numpy as np

from app.analyzer import BASELINE_SECONDS, FrameAnalyzer, SessionContext, _head_turn

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_head_turn_is_measured_from_the_starting_posture():
    context = SessionContext()
    assert _head_turn(10.0, context, T0) is None
    assert _head_turn(10.0, context, T0 + timedelta(seconds=BASELINE_SECONDS)) == 0.0
    assert _head_turn(30.0, context, T0 + timedelta(seconds=BASELINE_SECONDS + 1)) == 20.0


def test_phone_stays_held_through_a_short_detection_gap(monkeypatch):
    analyzer, context = FrameAnalyzer(), SessionContext()
    found = {0.0: [[0, 0, 1, 1, 0.9]]}
    held = {}
    for t in (0.0, 0.5, 1.0, 1.5):
        monkeypatch.setattr(analyzer, "_find_phones", lambda image, t=t: found.get(t, []))
        now = T0 + timedelta(seconds=t)
        held[t] = analyzer.analyze(np.zeros((90, 160, 3), np.uint8), context, now).observation.phone_visible
    assert held == {0.0: True, 0.5: True, 1.0: True, 1.5: False}
