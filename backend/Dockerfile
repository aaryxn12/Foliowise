# FolioWise API image: FastAPI served by uvicorn.
#
# Runs the same way on your Mac and on AWS Lambda. On Lambda, the Lambda Web
# Adapter (copied in below) turns each Lambda invocation into a normal HTTP
# request to uvicorn, and supports response streaming, which the SSE chat needs.
#
# Build and run locally (from backend/):
#   docker build -t foliowise-api .
#   docker run --rm -p 8000:8000 --env-file .env foliowise-api
# then open http://127.0.0.1:8000/docs

FROM public.ecr.aws/docker/library/python:3.13-slim

# Lambda Web Adapter: an extension Lambda starts next to our app. Ignored when the
# container runs anywhere else, so the same image works locally.
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    AWS_LWA_INVOKE_MODE=response_stream \
    AWS_LWA_READINESS_CHECK_PATH=/api/health

WORKDIR /app

# Dependencies first: this layer is rebuilt only when requirements.txt changes,
# not on every code edit.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then only what the server needs at runtime (no tests, evals, scripts or raw data).
COPY planner/ planner/
COPY agent/ agent/
COPY api/ api/
COPY data/fund_metrics.csv data/fund_metrics.csv

# Don't run as root: if the app were ever compromised, it can't change the image.
# COPY keeps each file's permissions from your Mac, and a file readable only by its
# owner would be unreadable to appuser (and to Lambda, which also runs as a
# non-root user), so make everything readable, and folders enterable, by all.
RUN chmod -R a+rX /app && useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
