FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp

RUN pip install --no-cache-dir "mcp>=2.0,<3.0" "pydantic>=2.0" "jsonschema>=4.0"

RUN mkdir -p /workspace \
    && chmod 0755 /workspace \
    && useradd --create-home --shell /usr/sbin/nologin sandboxuser

WORKDIR /workspace
USER sandboxuser

CMD ["python", "-c", "print('mintool-sandbox ready')"]
