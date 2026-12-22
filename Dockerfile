FROM python:3.12-slim
# mediapipe와 OpenCV가 쓰는 시스템 라이브러리. 학교 VM은 80 포트가 막혀 있어 https로 받는다
RUN sed -i 's|http://|https://|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libegl1 libgles2 libportaudio2 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY models models
COPY app app
RUN useradd --create-home detector
USER detector
EXPOSE 8765
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8765"]
