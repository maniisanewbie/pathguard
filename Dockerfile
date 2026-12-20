FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 ffmpeg ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install -r requirements.txt && pip install gdown

COPY . .

# 35 MB YOLOX-S detector, from OpenCV Zoo.
RUN python scripts/fetch_model.py

# The published clip is 676 MB; keep the three minutes the demo uses so the
# image stays small and a cold start stays short. Same frames, same crop.
RUN python scripts/fetch_footage.py \
 && ffmpeg -loglevel error -ss 240 -t 180 -i data/bellevue_noon.mp4 -c copy -movflags +faststart data/demo.mp4 \
 && mv data/demo.mp4 data/bellevue_noon.mp4

EXPOSE 8090

CMD ["python", "-m", "pathguard", "run", "--config", "configs/semi_rural_junction.json", "--host", "0.0.0.0", "--port", "8090", "--start", "60"]
