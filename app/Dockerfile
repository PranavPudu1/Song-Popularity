# Public build of the Song Popularity Predictor.
# The analysis artifacts and the built interface are copied in as they are, so the
# public app shows exactly the numbers produced on the laptop.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    PORT=7860

# Hugging Face Spaces runs containers as user 1000.
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
ENV PATH="/home/user/.local/bin:${PATH}"

COPY --chown=user requirements.txt .
RUN pip install --user -r requirements.txt

COPY --chown=user songpop ./songpop
COPY --chown=user artifacts ./artifacts
COPY --chown=user data ./data
COPY --chown=user web/dist ./web/dist
COPY --chown=user run.py .

EXPOSE 7860
# The port comes from $PORT: 7860 by default (Hugging Face), or whatever the host sets (Railway).
CMD ["python", "run.py", "--host", "0.0.0.0", "--no-browser"]
