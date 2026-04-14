FROM python:3.13-slim-bookworm

ARG PYPI_USERNAME
ARG PYPI_PASSWORD
ENV PYPI_USERNAME=${PYPI_USERNAME}
ENV PYPI_PASSWORD=${PYPI_PASSWORD}

WORKDIR /

COPY *.txt .
COPY *.py .
RUN apt-get update && apt-get install -y build-essential
RUN pip install --upgrade pip
RUN pip install --no-cache-dir --extra-index-url "https://${PYPI_USERNAME}:${PYPI_PASSWORD}@pypi.skiinserver.com/simple" -r requirements.txt

ENTRYPOINT ["python", "ecs_main.py"]
