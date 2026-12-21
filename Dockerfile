# Runs the app in a container and uses the Ollama that runs on the host machine.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN uv sync --frozen --no-dev
COPY . .
ENV OLLAMA_HOST_URL=http://host.docker.internal:11434
EXPOSE 8599
CMD ["uv", "run", "--no-dev", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8599", "--server.headless=true"]
