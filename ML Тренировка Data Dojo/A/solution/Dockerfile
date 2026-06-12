# Для локального теста можно заменить на pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
FROM cr.yandex/crp2q2b12lka2f8enigt/pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime

RUN apt-get update && apt-get install -y build-essential

RUN pip3 install --no-cache-dir \
    "accelerate" \
    "transformers==5.5.0" \
    "nltk"

WORKDIR /workspace
COPY . .

ENTRYPOINT ["python3", "solution.py"]
