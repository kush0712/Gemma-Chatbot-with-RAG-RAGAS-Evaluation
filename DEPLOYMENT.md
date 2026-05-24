# 🚀 Deploying BarPal.ai on Render

BarPal.ai is designed as a monolithic FastAPI application that serves the vanilla JS frontend statically. This makes it incredibly straightforward to deploy as a single **Web Service** on Render.

Follow the step-by-step instructions below to deploy your private Legal RAG system.

---

## ⚠️ Crucial Architectural Considerations

Before proceeding, keep these two critical Render constraints in mind:

1. **Memory (RAM) Usage**:
   - The system utilizes `sentence-transformers` (`all-MiniLM-L6-v2`) locally to compute embeddings. PyTorch and embedding logic can easily consume **600MB - 800MB of RAM** on startup.
   - **Render Free Tier (512MB RAM)**: Might trigger **Out of Memory (OOM)** crashes during cold starts when downloading/loading the PyTorch model.
   - **Recommendation**: Deploy on Render's **Starter Plan** (at least 1GB RAM) to ensure fast and reliable operation.

2. **Persistent Storage (ChromaDB)**:
   - Render's standard web service instances use **ephemeral disks**. Any document uploaded and indexed into the local `chroma_db` will be wiped out whenever the service sleeps, restarts, or deploys a new commit.
   - **Recommendation**: Attach a **Persistent Disk** (1GB size is plenty) and mount it to your Chroma database directory.

---

## 🛠️ Deployment Methods

Choose **Option A** for the fastest, automated setup using the pre-configured `render.yaml` file, or **Option B** for manual setup via the Render Dashboard UI.

### Option A: Blueprints (Recommended)
This uses the standard `render.yaml` blueprint included in the root folder to automate the creation of the web service, environment variables, and persistent disk.

1. Push your code to your private/public GitHub repository.
2. Go to the [Render Dashboard](https://dashboard.render.com).
3. Click **New +** -> **Blueprint**.
4. Connect your GitHub repository.
5. Render will automatically parse `render.yaml` and prompt you for the `NVIDIA_API_KEY` variable.
6. Click **Approve** to deploy.

---

### Option B: Manual Setup via Render Dashboard
If you want to configure everything manually or use Render's Free tier (which does not support persistent disks), follow these steps:

#### 1. Create a Web Service
- Go to [Render Dashboard](https://dashboard.render.com).
- Click **New +** -> **Web Service**.
- Connect your GitHub repository.

#### 2. Configure Service Settings
- **Name**: `barpal-ai`
- **Region**: Choose the closest location to your users.
- **Runtime**: `Python`
- **Root Directory**: `backend` (very important: this ensures Render resolves files inside the `backend/` folder).
- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`

#### 3. Set Environment Variables
Navigate to the **Environment** tab of your service and add:
- `NVIDIA_API_KEY`: `nvapi-...` (Your key from build.nvidia.com)
- `CHROMA_DB_PATH`: `/data/chroma_db` (Required to redirect ChromaDB storage to our persistent mount)
- `PYTHON_VERSION`: `3.10.12` (or matching environment version)

#### 4. Configure Persistent Disk (Required for retaining index)
*Note: This feature is only available on paid instances.*
- Go to the **Disks** tab in the sidebar of your Web Service.
- Click **Add Disk**.
- **Name**: `chroma-storage`
- **Mount Path**: `/data`
- **Size**: `1 GiB`
- Click **Save**.

---

## 📡 Verification after Deploying

Once the build is complete and the service is live:
1. Open your Render deployment URL (e.g. `https://barpal-ai.onrender.com`).
2. Verify the frontend loads instantly.
3. Check the service health by opening `https://barpal-ai.onrender.com/health` in your browser (should return `{"status":"ok"}`).
4. Upload an NDA or Contract in the sidebar to verify parsing (`pdfplumber` / `python-docx`), embeddings extraction (`sentence-transformers`), and vector DB insertion (`ChromaDB`) execute successfully.
