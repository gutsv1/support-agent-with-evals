FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Fetch the embedding model now, so the first start is quick.
RUN python -c "from support_agent.retrieval import Retriever; Retriever()"
ENV HOST=0.0.0.0
CMD ["python", "-m", "support_agent.server"]
