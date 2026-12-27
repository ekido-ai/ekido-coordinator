FROM python:3.12-slim-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates
RUN git clone --depth 1 --branch v0.4.7 https://github.com/ekido-ai/ekido-core.git /core \
    && test "$(git -C /core rev-parse HEAD)" = 61c7b84c39fe00fc3a18a851e3e87b830cf2b31c
COPY image-constraints.txt .
RUN python -m venv /venv \
    && /venv/bin/pip install --no-cache-dir --no-compile -c image-constraints.txt \
        /core/packages/ekido_core \
        fastapi uvicorn websockets sqlalchemy alembic psycopg psycopg-binary pydantic-settings boto3 web3 \
    && /venv/bin/pip check

FROM python:3.12-slim-bookworm
ENV PATH=/venv/bin:$PATH HOME=/data PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /opt/ekido/app
COPY --from=build /venv /venv
USER 10001:10001
COPY alembic ./alembic
COPY ekido_coordinator ./ekido_coordinator
COPY sepolia_coordinator.py .
ENV DATABASE_URL=sqlite:////data/jobs.db ARTIFACT_DIR=/data/artifacts \
    ESCROW_ARTIFACT=/contracts/GPUChainEscrow.json ANCHOR_ARTIFACT=/contracts/ProofAnchor.json \
    COORDINATOR_HOST=0.0.0.0
EXPOSE 8003
CMD ["python", "sepolia_coordinator.py"]
