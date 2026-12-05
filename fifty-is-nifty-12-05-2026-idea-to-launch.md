# Session 01 — From Idea to Launch: Your First App on Google Cloud

> Based on the Google codelab *"From Idea to Launch: Your First Application on Google Cloud in 2025"*, updated for current product names (Gemini Enterprise Agent Platform, Agent Studio, Antigravity CLI).

---

## Session goals

By the end of this session, every participant will have:

1. **A working Google Cloud project** with billing linked, a budget alert set, and the required APIs enabled.
2. **Applied least-privilege IAM** by granting a read-only role to a person and a scoped role to a service account.
3. **Generated an app with AI** in Agent Studio (formerly Vertex AI Studio).
4. **Deployed it to the internet from the console** as a Cloud Run service (`fact-app-manual`).
5. **Rebuilt and redeployed it from the terminal** using Cloud Shell, Antigravity CLI (`agy`) and `gcloud` (`fact-app-cli`).
6. **Cleaned up** so nothing keeps costing money.

Two public URLs at the end are the proof that the session worked: one for each deployment path.

---

## Name changes since the original codelab

| Original codelab | Current name |
|---|---|
| Vertex AI | Gemini Enterprise Agent Platform ("Agent Platform") |
| Vertex AI Studio | Agent Studio |
| Vertex AI API | Agent Platform API (service ID is still `aiplatform.googleapis.com`) |
| Gemini CLI (`gemini`) | Antigravity CLI (`agy`) |
| `gemini --yolo` | `agy --dangerously-skip-permissions` |

Old bookmarks and service IDs still work; only the names in the console changed.

---

## Prerequisites

- A personal Google account (Gmail). Corporate accounts may be blocked by their organization's policies.
- A Google Cloud trial or the workshop credit provided by the instructor.
- A Chrome browser. Nothing needs to be installed locally: everything runs in the browser and in Cloud Shell.

---

## Key concepts (5-minute primer)

| Concept | What it means here |
|---|---|
| **Resource hierarchy** | Organization → Folders → **Projects** → Resources. A project is the unit that holds resources, permissions and costs. |
| **Billing account** | Pays for a project. The trial billing account does **not** charge you automatically when credits run out. |
| **Budget alert** | Sends e-mails at spending thresholds. It **does not** stop services. |
| **IAM** | *Who* (principal: user or service account) can do *what* (role) on *which* resource. |
| **Service account** | An identity for software, not for people. Apps use it to call other Google Cloud APIs. |
| **Cloud Run** | Serverless containers. You give it code or an image, it gives you an HTTPS URL, and it scales to zero when nobody is using it. |
| **Google AI Studio vs. Agent Studio** | AI Studio is a free playground tied to an API key. Agent Studio lives *inside* your Cloud project, so it uses that project's IAM and billing. |

---

## Part 1 — Set up the foundation

**Goal:** a project that can be billed, is protected by a budget alert, and has the APIs we need.

### 1.1 Create the project

1. Open the [Google Cloud console](https://console.cloud.google.com).
2. Click the project picker at the top, then **New Project**.
3. Name it `idea-to-launch-<yourname>`, set **Location** to **No organization**, and click **Create**.
4. Make sure the new project is selected in the project picker.

### 1.2 Link billing

1. Go to **Billing** → **Linked account** → **Link a billing account**.
2. Choose **Google Cloud Platform Trial Billing Account** (or the workshop billing account) → **Set account**.
   - If it doesn't appear, wait one minute and reload the page.

### 1.3 Create a budget alert

1. **Billing** → **Budgets & alerts** → **+ Create budget**.
2. Fill in:
   - **Name:** `Workshop-Alert`
   - **Scope:** keep the defaults → **Next**
   - **Amount type:** Specified amount → `10` → **Next**
   - **Thresholds:** keep 50%, 90%, 100%. Leave *Email alerts to billing admins and users* checked.
3. Click **Finish**.

### 1.4 Open Cloud Shell and enable the APIs

1. Click **Activate Cloud Shell** (the `>_` icon, top right). Click **Authorize** if prompted.
2. Run:

```bash
export PROJECT_ID="<your-project-id>"
gcloud config set project "$PROJECT_ID"

gcloud services enable \
  compute.googleapis.com \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  aiplatform.googleapis.com
```

> Use the project **ID**, not the display name. Find it in the project picker.

✅ **Checkpoint:** `gcloud services list --enabled | grep -E "run|aiplatform|cloudbuild"` shows all three.

---

## Part 2 — Secure the project with IAM

**Goal:** understand who can do what, and grant only the access each identity needs.

### 2.1 Inspect current access

1. Open **IAM & Admin** → **IAM**.
2. Confirm that your account has **Owner**.
3. Tick **Include Google-provided role grants** and find the Cloud Build service account. Note its **Cloud Build Service Agent** role: this is how Google's build system acts inside your project.

### 2.2 Grant read-only access to a person

1. Click **+ Grant access**.
2. **New principals:** the Gmail address of a classmate, or a second account of your own.
3. **Role:** `Cloud Run Viewer` → **Save**.

That person can now see services and logs but cannot deploy, change or delete anything.

### 2.3 Create a service account for the app

In Cloud Shell:

```bash
gcloud iam service-accounts create fact-app-sa \
  --display-name="Fact app runtime identity"

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:fact-app-sa@${PROJECT_ID}.iam.gserviceaccount.com" \
  --role="roles/aiplatform.user"
```

`roles/aiplatform.user` (shown in the console as the Agent Platform / Vertex AI **User** role) lets the app call Gemini models, and nothing else.

✅ **Checkpoint:** the IAM page lists `fact-app-sa` with the AI Platform user role, and your classmate with **Cloud Run Viewer**.

---

## Part 3 — Generate the app with Agent Studio

**Goal:** go from an idea to working code with a single prompt.

1. Open **Agent Platform** → **Studio** ([direct link](https://console.cloud.google.com/agent-platform/studio/)).
2. Paste this prompt:

```text
Create a simple "Fun Facts" web app for Google Cloud Run functions.
Requirements:
- Python, using the functions_framework library.
- Entry point function named hello_http.
- Every page load shows one random fact from a hard-coded list of 10 facts.
- Serve a separate index.html file and a separate style.css file.
- Give me main.py, index.html and style.css as three separate code blocks.
```

3. **Keep this tab open.** You'll copy the three code blocks in Part 4.

---

## Part 4 — Deploy from the console with Cloud Run

**Goal:** a public URL serving the AI-generated code, with no Docker knowledge required.

1. Open **Cloud Run** → **Write a function**.
2. Configure:

| Setting | Value |
|---|---|
| Service name | `fact-app-manual` |
| Region | `us-central1` |
| Runtime | Latest Python (3.13 or newer) |
| Authentication | **Allow public access** |
| Everything else | Default |

3. Click **Create**. The inline editor opens.
4. Replace the files:
   - `main.py` → the Python code from Agent Studio.
   - `requirements.txt` → a single line: `functions-framework`
   - Add `index.html` and `style.css` with the generated content (click **+** to create each file).
5. Make sure **Function entry point** is `hello_http`.
6. Click **Save and deploy**. Wait 1–3 minutes.

✅ **Checkpoint:** opening the service URL shows a random fact; reloading shows a different one.

---

## Part 5 — The developer workflow: Cloud Shell + Antigravity CLI

**Goal:** rebuild the same idea with an AI agent in the terminal, then deploy it with one `gcloud` command.

### 5.1 Prepare the workspace

```bash
agy --version   # Antigravity CLI is preinstalled in Cloud Shell
```

If the command isn't found, install it:

```bash
curl -fsSL https://antigravity.google/cli/install.sh | bash
source ~/.bashrc
```

Create a workspace and an environment file so `agy` authenticates with your project's credentials (no API key needed):

```bash
mkdir -p ~/fact-app && cd ~/fact-app

cat > .env <<EOF
AGY_ADC_AUTH=true
CLOUDSDK_CORE_PROJECT=${PROJECT_ID}
GOOGLE_CLOUD_QUOTA_PROJECT=${PROJECT_ID}
EOF

set -a && source .env && set +a
```

> For the best terminal rendering, click **Open Editor** in Cloud Shell and use the editor's built-in terminal.

### 5.2 Start the agent

```bash
agy --dangerously-skip-permissions
```

On first run: pick a color theme, click **Next** on the Gemini CLI migration screen, accept the terms, and **trust** the `~/fact-app` folder. Use `/model` to see or change the model.

> ⚠️ `--dangerously-skip-permissions` lets the agent run commands and edit files without asking. Use it only in a disposable environment like this one. Without the flag, `agy` asks before every action.

### 5.3 Generate the app

Paste into `agy`:

```text
Create a Flask "Fun Facts" web app in the current folder:
- app.py serving a page with one random fact from a list of 10.
- A "New fact" button that fetches another fact without reloading the page (JSON endpoint + fetch).
- templates/index.html and static/style.css.
- requirements.txt with flask and gunicorn.
- The app must listen on the port in the PORT environment variable, default 8080.
Then install the dependencies and start the app on port 8080.
```

Preview it: in Cloud Shell, click **Web preview** → **Preview on port 8080**.

> If the server keeps the agent busy, press `Esc` to stop it. You can skip the preview and continue.

### 5.4 Iterate with the agent

Send a follow-up prompt to make a visible change, for example:

```text
Add three small inline SVG illustrations that fit the theme, and show a different one each time the "New fact" button is clicked. Do not start the server.
```

### 5.5 Containerize

```text
Create a production Dockerfile for Cloud Run: python:3.12-slim base, install requirements.txt,
run with gunicorn binding to 0.0.0.0:$PORT. Also add a .dockerignore. Do not build or run it.
```

Leave the agent with `/quit` (or `Ctrl+C` twice).

### 5.6 Deploy from the CLI

```bash
cd ~/fact-app
gcloud run deploy fact-app-cli \
  --source . \
  --region us-central1 \
  --service-account "fact-app-sa@${PROJECT_ID}.iam.gserviceaccount.com" \
  --allow-unauthenticated
```

Answer `Y` if asked to create an Artifact Registry repository. `--source .` sends the folder to Cloud Build, which builds the image from your Dockerfile, stores it and deploys it.

✅ **Checkpoint:** the command prints a `Service URL`. Open it, and the button shows new facts and illustrations.

### 5.7 Compare

Open **Cloud Run** in the console and compare `fact-app-manual` and `fact-app-cli`: revisions, logs, the container image and the service account each one runs as.

---

## Clean up

To stop all charges, delete the project:

```bash
gcloud projects delete "$PROJECT_ID"
```

Alternatively, delete only the services:

```bash
gcloud run services delete fact-app-manual --region us-central1
gcloud run services delete fact-app-cli --region us-central1
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Trial billing account not listed | Wait 1 minute and reload. Make sure you accepted the credit / Terms of Service. |
| `PERMISSION_DENIED` / API not enabled | Re-run the `gcloud services enable` command in 1.4, using the correct project ID. |
| Granting access to an address fails | It must be a real Google account. Use a classmate's Gmail. |
| `agy` asks for a browser sign-in | `.env` wasn't loaded in this shell. Run `set -a && source .env && set +a` again. |
| Web preview hangs | Press `Esc` in `agy` and continue. The deployment in 5.6 doesn't depend on the preview. |
| Deployed page returns 500 | Check **Cloud Run** → service → **Logs**. The usual causes are a wrong entry point (`hello_http`) or a missing dependency in `requirements.txt`. |

---

## Recap

| What we did | What it taught us |
|---|---|
| Project + billing + budget | Every cloud resource lives in a project that you pay for and protect. |
| IAM for a person and a service account | Least privilege: give only the role each identity needs. |
| Agent Studio | Use AI inside your project to go from idea to code. |
| Cloud Run (console) | The fastest path to a public URL. |
| Cloud Shell + `agy` + `gcloud run deploy` | The repeatable developer workflow that we will use in the next sessions. |
