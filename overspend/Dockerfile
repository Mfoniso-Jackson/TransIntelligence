FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY overspend overspend
COPY results results
RUN useradd -u 1000 app && mkdir /data && chown app /data
USER app
ENV DATABASE=/data/overspend.sqlite PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn overspend.web:app --host 0.0.0.0 --port $PORT"]
