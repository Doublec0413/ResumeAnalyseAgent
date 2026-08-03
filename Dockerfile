FROM python:3.12.8-slim
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN pip install --no-cache-dir uv==0.5.21 && uv sync --frozen --no-dev
COPY . .
RUN useradd --create-home app && mkdir -p /app/data && chown -R app:app /app
USER app
ENV PATH=/app/.venv/bin:$PATH PYTHONPATH=/app/src PYTHONUNBUFFERED=1
