# Resume Matching Backend (FastAPI + FAISS)

Production-ready backend that embeds candidate resume JSON with Hugging Face Inference API, queries a FAISS index, applies skill/location boosts and explainability, and returns top matches. Ready for Render deployment and Google Cloud Run.

## Features
- FastAPI app with `/match`, `/health`, `/admin/rebuild-index`
- Uses `sentence-transformers/all-MiniLM-L6-v2` via HF Inference API
- FAISS `IndexFlatIP` over L2-normalized vectors (cosine similarity)
- Skill fuzzy matching and location boosts
- In-memory LRU cache for repeated normalized queries

## Requirements
See `requirements.txt`. Install with:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Environment
Create `.env` and set:

- `HF_API_KEY`: Hugging Face API key (do not commit)
- `ADMIN_SECRET`: Secret for admin endpoint
- `PORT`: host port
- `ALLOWED_ORIGINS`: comma-separated list for CORS (use specific origins in prod)
- `INDEX_PATH`, `EMBEDDINGS_PATH`, `ID_MAP_PATH`, `META_PATH`: file paths
- Optional GCS: `GCS_BUCKET`, `GCS_PREFIX` for Cloud Run to pull artifacts

## Run locally
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
```

## Endpoints
- `GET /health` → `{ "status": "ok" }`
- `POST /match`
- `POST /admin/rebuild-index` (header `X-ADMIN-SECRET: <ADMIN_SECRET>`)

## Building the index
On startup, the app loads `id_mapping.json` and `id_to_meta.json`. If `internships.index` exists at `INDEX_PATH`, it is loaded. Otherwise, embeddings are loaded from `embeddings.npy`, L2-normalized, added to `IndexFlatIP`, and saved to `INDEX_PATH`.

## Deploy to Google Cloud Run
1. Build and push container to Artifact Registry:
```bash
PROJECT_ID=$(gcloud config get-value project)
REGION=us-central1
REPO=resume-matcher
IMAGE=backend

gcloud artifacts repositories create $REPO --repository-format=docker --location=$REGION --description="Resume matcher repo" 2>/dev/null || true

gcloud auth configure-docker $REGION-docker.pkg.dev

docker build -t $REGION-docker.pkg.dev/$PROJECT_ID/$REPO/$IMAGE:latest .

docker push $REGION-docker.pkg.dev/$PROJECT_ID/$REPO/$IMAGE:latest
```
2. (Optional) Upload data files to GCS and configure env:
```bash
BUCKET=resume-matcher-artifacts

gsutil mb -l $REGION gs://$BUCKET 2>/dev/null || true

gsutil cp embeddings.npy gs://$BUCKET/embeddings.npy
gsutil cp id_mapping.json gs://$BUCKET/id_mapping.json
gsutil cp id_to_meta.json gs://$BUCKET/id_to_meta.json
# If you already have internships.index:
# gsutil cp internships.index gs://$BUCKET/internships.index
```
3. Deploy to Cloud Run:
```bash
gcloud run deploy resume-matcher \
  --image=$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/$IMAGE:latest \
  --region=$REGION \
  --platform=managed \
  --allow-unauthenticated \
  --set-env-vars=ALLOWED_ORIGINS=https://your-app.web.app \
  --set-env-vars=INDEX_PATH=/workspace/internships.index,EMBEDDINGS_PATH=/workspace/embeddings.npy,ID_MAP_PATH=/workspace/id_mapping.json,META_PATH=/workspace/id_to_meta.json \
  --set-env-vars=GCS_BUCKET=$BUCKET,GCS_PREFIX="" \
  --set-env-vars=HF_API_KEY=YOUR_HF_KEY,ADMIN_SECRET=YOUR_ADMIN_SECRET \
  --cpu=1 --memory=1Gi --port=8080
```
Notes:
- Cloud Run sets `$PORT` automatically (8080). Our Dockerfile exposes 8000, but uvicorn binds to `$PORT` provided by Cloud Run.
- If you don’t use GCS, you can bake files into the image or mount a Filestore. With GCS enabled, the app will attempt to `gsutil cp` artifacts on startup when missing.

4. Test
```bash
SERVICE_URL=$(gcloud run services describe resume-matcher --region $REGION --format='value(status.url)')

curl -s $SERVICE_URL/health

curl -s -X POST $SERVICE_URL/match \
  -H 'Content-Type: application/json' \
  -d '{"skills":["python","sql"],"education":"b.tech","location":"bengaluru"}'
```

## Render Deployment
- Start command:
  ```bash
  uvicorn main:app --host 0.0.0.0 --port $PORT --workers 1
  ```
- Health check path: `/health`
- Configure env vars as listed above

## Tests
```bash
pytest -q
```

The `/match`