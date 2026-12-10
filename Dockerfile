# Guess the Elo app: Streamlit + the served models + Stockfish 19, CPU only.
# The deployed app runs on Streamlit Community Cloud from requirements.txt; this image is the
# same app for any Docker host:
#   docker build -t guess-the-elo .
#   docker run -p 7860:7860 -e MODELS_REPO=<user>/<models repo> guess-the-elo
FROM python:3.13-slim

# libgomp1: OpenMP runtime needed by LightGBM.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Official Stockfish 19 build, the same version used to compute the training inputs
# (same URL and SHA-256 as config.STOCKFISH_URL / STOCKFISH_SHA256).
ARG STOCKFISH_URL=https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz
ARG STOCKFISH_SHA256=9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f
RUN curl -fsSL -o /tmp/stockfish.tar.gz "$STOCKFISH_URL" \
    && echo "$STOCKFISH_SHA256  /tmp/stockfish.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/stockfish.tar.gz -C /opt stockfish/stockfish-linux-x86-64-universal stockfish/Copying.txt \
    && chmod +x /opt/stockfish/stockfish-linux-x86-64-universal \
    && rm /tmp/stockfish.tar.gz
ENV STOCKFISH_PATH=/opt/stockfish/stockfish-linux-x86-64-universal

# Run as an unprivileged user.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/home/user/app \
    PYTHONUNBUFFERED=1
RUN mkdir -p $HOME/app/models $HOME/app/data
WORKDIR $HOME/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user .streamlit .streamlit
COPY --chown=user src src
COPY --chown=user app app

EXPOSE 7860
# Download the served models (MODELS_REPO) before the first visitor, then start the app.
CMD ["sh", "-c", "python -m src.models.storage --download && exec streamlit run app/streamlit_app.py --server.port 7860 --server.address 0.0.0.0 --server.headless true"]
