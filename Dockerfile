FROM python:3.13-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md LICENSE ./
COPY src ./src
# tls-client ships its library for every OS in one wheel; drop the unusable ones.
RUN uv sync --locked --no-dev --no-editable \
    && find .venv -name '*.dll' -delete -o -name '*.dylib' -delete

FROM python:3.13-slim-bookworm
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER 65532:65532
EXPOSE 3000
CMD ["makelaar-mcp", "--transport=streamable-http", "--host=0.0.0.0", "--port=3000"]
