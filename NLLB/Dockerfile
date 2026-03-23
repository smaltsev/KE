FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip antiword && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt && \
    pip3 install faiss-gpu

COPY config.yaml .
COPY prepare_dict.py prepare_docs.py build_faiss_index.py app.py ./

# These should be mounted or copied at build time:
# COPY nllb_ct2/ ./nllb_ct2/
# COPY dict.json docs.txt index.faiss ./
# COPY selected/ ./selected/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s \
    CMD python3 -c "import httpx; httpx.get('http://localhost:8000/health').raise_for_status()"

CMD ["python3", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
