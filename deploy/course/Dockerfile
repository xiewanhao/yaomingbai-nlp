FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/reader
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir '.[web]'
COPY web ./web
COPY scripts/serve_reader.py ./scripts/serve_reader.py
COPY models ./models
RUN useradd --create-home --uid 1000 reader && install -d -o reader -g reader /var/lib/reader
USER reader
ENV PYTHONUTF8=1 YAOMINGBAI_OCR_DEVICE=cpu HF_HUB_OFFLINE=1
CMD ["python","scripts/serve_reader.py","--course-domain","yaomingbai.help","--host","0.0.0.0","--port","7860","--photo-version","17","--archive-db","/var/lib/reader/archive.sqlite3"]
