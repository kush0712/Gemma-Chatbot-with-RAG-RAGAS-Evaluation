# 🚀 Deploying BarPal.ai on Render (100% FREE Tier)

BarPal.ai is designed as a monolithic FastAPI application that serves the vanilla JS frontend statically. This makes it incredibly straightforward to deploy as a single **Web Service** on Render.

By offloading document embeddings to the cloud using the **NVIDIA Inference API (`nvidia/nv-embedqa-e5-v5`)**, we have completely removed heavy local dependencies like PyTorch and `sentence-transformers`. 

This drops the application's RAM usage **from 800MB to under 80MB**, making it **100% compatible with Render's Free Plan** (512MB RAM) without any risk of Out-of-Memory crashes!

---

## ⚠️ Crucial Architectural Considerations

Keep this Render Free Tier constraint in mind:

*   **Ephemeral Disk**: Render's Free tier does not support persistent disks. Any document uploaded and indexed into ChromaDB will be wiped out whenever the service restarts, sleeps (after 15 minutes of inactivity), or you deploy a new commit. For a free demo or prototype, this is completely fine: you can upload and test your documents seamlessly in real-time, and they will persist as long as the container is active!

---

## 🛠️ Deployment Methods

Choose **Option A** for the fastest, automated setup using the pre-configured `render.yaml` file, or **Option B** for manual setup via the Render Dashboard UI.

### Option A: Blueprints (Recommended)
This uses the standard `render.yaml` blueprint included in the root folder to automate the creation of the web service and environment variables.

1. Push your code to your private/public GitHub repository.
2. Go to the [Render Dashboard](https://dashboard.render.com).
3. Click **New +** -> **Blueprint**.
4. Connect your GitHub repository.
5. Render will automatically parse `render.yaml` and prompt you for the `NVIDIA_API_KEY` variable.
6. Click **Approve** to deploy on the **Free Plan**.

---

### Option B: Manual Setup via Render Dashboard
If you want to configure everything manually:

#### 1. Create a Web Service
- Go to [Render Dashboard](https://dashboard.render.com).
- Click **New +** -> **Web Service**.
- Connect your GitHub repository.

#### 2. Configure Service Settings
- **Name**: `barpal-ai`
- **Region**: Choose the closest location to your users.
- **Plan**: `Free`
- **Runtime**: `Python`
- **Root Directory**: Leave empty (very important: this ensures Render keeps the frontend sibling directory in the deployment container).
- **Build Command**: `pip install -r backend/requirements.txt`
- **Start Command**: `cd backend && python -m uvicorn main:app --host 0.0.0.0 --port $PORT`

#### 3. Set Environment Variables
Navigate to the **Environment** tab of your service and add:
- `NVIDIA_API_KEY`: `nvapi-...` (Your key from build.nvidia.com)
- `PINECONE_API_KEY`: `pcapi-...` (Your key from app.pinecone.io)
- `PINECONE_INDEX`: `legal-docs` (lowercase, hyphens allowed)
- `PYTHON_VERSION`: `3.10.12` (or matching environment version)

---

## 📡 Verification after Deploying

Once the build is complete and the service is live:
1. Open your Render deployment URL (e.g. `https://barpal-ai.onrender.com`).
2. Verify the frontend loads instantly.
3. Check the service health by opening `https://barpal-ai.onrender.com/health` in your browser (should return `{"status":"ok"}`).
4. Upload an NDA or Contract in the sidebar to verify parsing (`pdfplumber` / `python-docx`), cloud embedding extraction (`nvidia/nv-embedqa-e5-v5`), and vector upsert into **Pinecone** execute successfully.
5. Poll `https://barpal-ai.onrender.com/documents` to confirm the document and its chunk count appear in Pinecone after ingestion.
