# NIFTY-50 Investment Intelligence (Streamlit).  The datasets are NOT baked in (licence / size):
#   docker build -t nifty-platform .
#   docker run -p 8501:8501 -v /path/to/data:/app/data nifty-platform
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD curl -fs http://localhost:8501/_stcore/health || exit 1
CMD ["streamlit", "run", "nifty_platform.py", "--server.port=8501", "--server.address=0.0.0.0"]
