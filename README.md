# JolGSM Detector

공부 세션 중 웹캠 프레임으로 졸음과 딴짓을 감지하는 서버. GPU와 PyTorch 없이 CPU에서 돈다.

```
브라우저(세션 화면) ──JPEG 프레임──▶ /detector/* (Next 프록시) ──▶ 이 서버 :8765
                                                                  │ 판정
                                                                  ▼
                                             백엔드 /ai/cv/sessions/{id}/events
```

API는 `front_end/detector-helper/server.py`와 같아서 프론트엔드를 고치지 않고 교체할 수 있다.

## 배포

서버에서 저장소를 받아 빌드한다. 업데이트할 때는 `git pull` 후 마지막 줄만 다시 실행한다.

```bash
git clone https://github.com/JolGSM/detector.git
cd detector
docker compose up -d --build
```

8765 포트를 쓰는 기존 감지 서버(`back_end/deploy/detector.compose.yml`)는 먼저 내려야 한다.
프론트엔드는 빌드할 때 `DETECTOR_URL`을 이 서버 주소로 지정한다.

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `BACKEND_URL` | `http://localhost:8000` (compose는 운영 주소) | 백엔드 gateway |
| `DETECTOR_PORT` | `8765` | `python -m app.main`으로 실행할 때의 포트 |

## 로컬 실행

Python 3.12 기준.

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
.venv\Scripts\python demo.py          # 웹캠 화면으로 확인 (q 종료)
.venv\Scripts\python -m app.main      # 서버
.venv\Scripts\python -m pytest
```

## 판정 규칙

| 결과 | 조건 |
|---|---|
| 졸음 `drowsy` | 눈 감김 1.5초, 입 벌림 2.5초, 최근 60초 중 눈 감김 40% 이상 |
| 딴짓 `distraction` | 핸드폰 2초, 얼굴이 안 보이거나 고개를 15도 이상 돌린 상태 3초 |

세션 시작 후 3초 동안의 고개 각도를 평소 자세로 삼으므로 그동안 화면을 봐야 한다.
그동안 핸드폰처럼 보인 것은 배경(모니터 모서리 등)으로 기억해 무시하므로 핸드폰은 내려놓고 시작한다.
값은 `app/temporal.py`와 `app/analyzer.py` 맨 위에 있다.

## 모델

| 파일 | 역할 | 출처 |
|---|---|---|
| `eye_mouth.onnx` | 눈 감김, 입 벌림 | 직접 학습한 MobileNetV3-Small (`ai_dp/detection-ai`, 처음 보는 59명 평균 F1 0.901) |
| `phone_yolo26n_416.onnx` | 핸드폰 | FPI-Det(MIT), COCO, Open Images로 추가 학습한 YOLO26n. 핸드폰·마우스·리모컨을 구별하며 핸드폰만 쓴다 (`ai_dp/detection-ai/scripts/prepare_phone.py`) |
| `face_landmarker.task` | 얼굴 위치, 고개 각도 | Google MediaPipe |

## 알려진 한계

- 손에 든 핸드폰 사진의 약 67%를 잡는다(사진 단위). 화면 밖의 핸드폰은 잡을 수 없다.
- 손에 든 리모컨, 카메라, 컵 등을 핸드폰으로 볼 수 있다. 마우스는 드물다(시험 사진의 0~2.5%).
- 어두운 모니터 모서리를 핸드폰으로 보는 경향이 있다. 시작할 때부터 보이면 무시되지만 도중에 나타나면 오탐이 된다.
- 세션 중에 카메라를 움직이면 기억한 배경 위치가 맞지 않는다.
- 말하느라 입을 계속 벌리면 졸음으로 잘못 판정할 수 있다.
- 옆에 둔 책이나 보조 모니터를 오래 보면 딴짓으로 판정한다.

## 라이선스 주의

Ultralytics YOLO26은 AGPL-3.0 또는 상용 라이선스로 배포된다. 이 저장소를 공개하거나 서비스로 운영하기 전에
AGPL-3.0의 소스 공개 의무를 확인해야 한다.
