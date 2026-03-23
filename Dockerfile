FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV NVIDIA_API_KEY=""
ENV GRADIO_SERVER_NAME=0.0.0.0

EXPOSE 7864 7865 7866 7867 8000

CMD ["python", "app.py"]
