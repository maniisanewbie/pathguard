FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# onnxruntime needs libgomp; OpenCV comes from the wheel and decodes the clip.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install -r requirements.txt

# The demo clip and the detector model are in the repository, so the image
# builds with no download step and no network at run time.
COPY . .

# Fail the build, not the demo, if a config cannot be trusted.
RUN python -m pathguard check --config configs/semi_rural_junction.json

EXPOSE 8090

CMD ["python", "-m", "pathguard", "run", "--config", "configs/semi_rural_junction.json", "--host", "0.0.0.0", "--port", "8090"]
