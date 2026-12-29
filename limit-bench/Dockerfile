FROM hyperdou-cpu:latest
COPY limit-bench /opt/limit-bench
ENV PYTHONPATH=/opt/limit-bench:/opt/hyperdou
WORKDIR /opt/limit-bench
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
