FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN pip install --no-cache-dir "mcp>=2.0,<3.0" "pydantic>=2.0"

RUN useradd --create-home --shell /usr/sbin/nologin sandboxuser
USER sandboxuser
WORKDIR /workspace

CMD ["python", "-c", "print('mintool-sandbox ready')"]
