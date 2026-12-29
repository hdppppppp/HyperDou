FROM node:22-bookworm-slim AS node
FROM hyperdou-cpu:latest
USER root
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY baseline/backend/dist/game /opt/baseline
COPY cloud-eval /opt/evaluation
RUN node --version
USER 10001:10001
ENV PYTHONPATH=/opt/hyperdou
ENTRYPOINT ["python", "/opt/evaluation/matches.py"]
