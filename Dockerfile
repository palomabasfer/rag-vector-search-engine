FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir -e ".[neural,app]"
# Data and embeddings are not baked in: mount them, or run `make data embed` first.
VOLUME ["/app/data", "/app/results"]
EXPOSE 8000
CMD ["python", "-m", "rag_vector_engine.app", "--host", "0.0.0.0"]
