# AuroraStay RAG Q&A

GitHub Codespaces deployment package for the AuroraStay low-code project.

## Repository structure

- `backend/`: Flask API, RAG utility functions, Dockerfile, requirements, and serialized FAISS index.
- `frontend/`: Streamlit UI, Dockerfile, and requirements.
- `.env.example`: variable names only. Never commit real secrets.

## Required Codespaces secrets

Create these repository Codespaces secrets before starting the Codespace:

- `OPENAI_API_KEY`
- `OPENAI_API_BASE`

## Build images

From the repository root:

```bash
cd backend
docker build -t aurora-backend .
cd ../frontend
docker build -t aurora-frontend .
cd ..
```

## Run backend

```bash
docker run --name backend --network host \
  -e OPENAI_API_KEY="$OPENAI_API_KEY" \
  -e OPENAI_API_BASE="$OPENAI_API_BASE" \
  aurora-backend
```

Wait for Gunicorn to listen on port `7860` and for model loading to finish. In the Codespaces **Ports** tab, set port `7860` to **Public**. Opening its forwarded URL should show:

`Welcome to the Aurora Stay RAG API!`

## Run frontend

Open a second terminal:

```bash
docker run --name frontend --network host aurora-frontend
```

Set port `8501` to **Public** and open its forwarded URL.

## Required inference evidence

Select **Answer + Relevant Chunks**, ask:

`Is breakfast free at the Miami Brickell property?`

Capture screenshots showing:

1. Both public Ports rows and forwarded URLs.
2. Backend welcome response.
3. Streamlit question and generated answer.
4. The answer stating breakfast is not automatically free and is listed at `$24 per person`.
5. At least one expanded relevant chunk with its source metadata/chunk ID.

