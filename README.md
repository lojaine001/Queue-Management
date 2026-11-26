# IQMS: Intelligent Queue Management System

Counts customers at the store entrance and in the checkout lanes from two cameras, measures
waiting and service times, forecasts arrivals and waiting times, and shows everything on a
dashboard, a web/phone app and push alerts.

| Component | Folder | Runs as |
|---|---|---|
| Checkout pipeline (head detection + tracking per lane) | `Head-Detector/` | `main.py` |
| Entrance pipeline (person counting, age/gender) | `Queue-Management-System-v2-main/Queue-Management-System-v2-main/` | `queue_management_v2.py` |
| API (port 8000), operator dashboard (port 8501), push alerts, forecast | same folder | `api.py` (entry point; the API is the `iqms_api/` package, layout in `iqms_api/main.py`), `dashboard.py`, `push_alert_checker.py`, `ensemble_predict.py` |
| Forecast scheduler (every 3 min) and shared forecasting code | `run_scheduler.py`, `prediction/` | run with the entrance app's venv |
| Web / phone app (port 3001, public through ngrok) | `IQMS-Web/` | React, built with Vite, served by Caddy |
| Simulator (development only) | `simulator/`, `run_simulator.py` | own venv |
| Evaluation tools | `eval/` | see `eval/README.md` |

More documentation: `docs/` (developer guide, user guide, design reviews).

This README covers the current Windows machine (Python venvs, `start_all.ps1`). The new
production machine runs everything with Docker under WSL (with an NVIDIA GPU or on CPU):
see `deploy/docker/README.md` and `docker-compose.yml`.

## 1. Install on a new machine

### Software to install first
| Software | Version used in production | Notes |
|---|---|---|
| Windows 11 | | Intel Core Ultra with NPU for the cameras (see "No NPU" below) |
| Python | **3.10** (3.10.6), 64-bit | python.org installer. Pinned packages need 3.10. |
| PostgreSQL | 17 | with the **TimescaleDB** extension |
| Node.js + npm | 26.x | for the web app |
| ngrok | 3.x | only for public access to the web app |
| Caddy | 2.11.7 | web server for the built web app; `install.ps1` downloads it into `tools\bin\` |
| Git | any | |
| Intel NPU driver | latest | only on machines with an NPU |

### Steps
```powershell
git clone <repository url> Queue-Management
cd Queue-Management

# first run: creates the venvs, installs packages, the web app and Caddy, and creates .env
# with a random IQMS_API_KEY (see "Security")
.\tools\install.ps1

# edit .env: at least DB_PASSWORD (the PostgreSQL password); see .env.example for every setting
notepad .env

# copy the two detector models into place (see "Models" below), then the second run:
# creates the database, checks the models, registers the daily check
.\tools\install.ps1 -RegisterTasks
```
`install.ps1` can be run again at any time; it skips what is already done and ends with a list
of anything left to do. `-DryRun` shows the steps without doing them. `-Exact` installs the
complete production package sets (`requirements.lock.txt`) instead of only what the code imports.

### Cameras
Each pipeline reads its camera from its `config.yml`: `camID`, `ip_address`, `username`,
`password`, plus the lane polygons (ROIs). `Head-Detector/config.yml` is the checkout camera,
`Queue-Management-System-v2-main/Queue-Management-System-v2-main/config.yml` the entrance camera.
Runtime options (tracker, OpenVINO device, logging) are in each folder's `config2.yml`.

### Models
Not in git. `tools/models.json` lists them:

| Model | Used by | Where it goes |
|---|---|---|
| `yolov9_s_discrete_headpose_nonms_1x3x480x640.onnx` | checkout pipeline | `Head-Detector/models/` |
| `yolov9t.onnx` | entrance pipeline | `Queue-Management-System-v2-main/Queue-Management-System-v2-main/models/` |
| `retinaface_mnet_v2.onnx`, `age_gender.onnx` | entrance faces | downloaded automatically on first start (uniface releases on GitHub) |

Copy the two detector models from an existing installation into those folders before starting.
Optional: if they are kept in a Hugging Face model repo, `install.ps1 -ModelsRepo <account>/<repo>`
downloads missing ones (set `HF_TOKEN` for a private repo; SHA256 values in `tools/models.json`
are checked when filled in).

### Database
`install.ps1` creates the database named in `.env` (`DB_NAME`, default `iqms`) and creates its
tables with the migrations in `db/` (`alembic upgrade head`); the apps do not create tables.
An existing database from before `db/` is marked once instead: see `db/README.md`.

### No NPU
Set `openvino_device: CPU` and `openvino_precision: FP32` in both `config2.yml` files.

### ngrok
```powershell
ngrok config add-authtoken <token>
$env:NGROK_DOMAIN = "<your reserved domain>.ngrok-free.dev"   # or set it as a user environment variable
```
Without ngrok, start with `-NoTunnel`.

## 2. Run

| Command | What it does |
|---|---|
| `.\start_all.ps1` | checks that `.env` has `IQMS_API_KEY` and Caddy is installed (if not, it stops before touching anything), stops anything left over, then starts API, scheduler, push alerts, dashboard, web app (build + Caddy), ngrok and both cameras, and prints a status overview |
| `.\start_all.ps1 -NoViewImg` | same, cameras without preview windows (output to `logs\`) |
| `.\start_all.ps1 -SkipCameras` / `-NoTunnel` | without the cameras / without ngrok |
| `.\stop_all.ps1` | stops everything |
| `.\status_all.ps1` | status overview |
| `.\run_cameras.ps1` / `.\stop_cameras.ps1` | restart or stop only the two cameras |
| `.\tools\regression_test.ps1` | checks scripts, tests, build and the running services (`-StaticOnly` skips the live part) |

The `.bat` files do the same for double-clicking.

| Address | |
|---|---|
| http://localhost:3001 | web / phone app (Caddy: reachable only from this machine and through ngrok) |
| http://localhost:8501 | operator dashboard |
| http://localhost:8000/health | API process up, including `db_pool`: connections in use out of the maximum |
| http://localhost:8000/health/ready | 200 when the database answers and is at the migration version in `db/`; 503 with the reason |
| http://localhost:8000/health/workers | 200 when every background part is producing; 503 naming the late one (below) |
| http://localhost:8000/v1/dashboard/live | API v1: everything the Live screen shows in one answer read at one moment (lanes, queue, forecast waits with their alert level, current alert, cameras' freshness). Public address: `/api/v1/dashboard/live`. The unversioned endpoints keep working unchanged |

`/health/workers` reads each part's last sign of life: both cameras' snapshots (every 10 s; `ok`
under 60 s), the scheduler's heartbeat file (under 120 s, not stopped), the newest forecast
publication (under 3 runs, at least 10 min) and the push checker's heartbeat file (under 120 s).
Each part is `ok`, `stale` (late) or `missing` (never seen in the last day). The camera ids are
`CHECKOUT_CAM_ID` and `CAM_ID` in `.env` and must be the ids the cameras write. The limits can be
changed in `.env` (`HEALTH_CAMERA_MAX_AGE_SEC`, `HEALTH_SCHEDULER_MAX_AGE_SEC`,
`HEALTH_PUSH_MAX_AGE_SEC`, `HEALTH_FORECAST_MAX_AGE_SEC`). These answers show statuses and times
only, never error messages, since they are public through the web link like every GET.

## 3. Security

**What is public.** The ngrok URL forwards to Caddy on port 3001: the built web app, and `/api/*`
forwarded to the API on port 8000. Every read-only (GET) endpoint can be reached by anyone with the
URL, including the camera snapshots (`/snapshot/checkout`, `/snapshot/entrance`) and the data export
(`/export`).

**What needs the key.** The endpoints that change data need the header `X-API-Key: <IQMS_API_KEY>`.
Without it the API answers 401 and logs the attempt (`logs\api_err.log`).

| Endpoint | Called by | How the key is sent |
|---|---|---|
| `POST /push-subscribe`, `POST /push-unsubscribe` | web app (alert subscriptions) | Caddy adds it (`IQMS-Web/Caddyfile`); it is never in the browser |
| `POST /set-lanes`, `POST /alert-response` | IQMSManager staff app, scripts | the caller must send it |

Because Caddy adds the key to the two push calls, anyone with the URL can still subscribe to or
unsubscribe from alerts through the web app; that is the feature. `/set-lanes` and
`/alert-response` are refused without the key, and so is every POST sent straight to port 8000.

**Setting secrets.** Secrets go in the one `.env` at the project root, which is not in git
(template: `.env.example`). Never put a second `.env` in a subfolder: programs started there would
read it instead and ignore the root one. `start_all.ps1` refuses to start if it finds one, and
`.\tools\merge_env.ps1` merges it into the root file (report first; `-Apply` to merge).
- `IQMS_API_KEY`: required, the API refuses to start without it. `install.ps1` adds a random one.
  To make a new one: `python -c "import secrets; print(secrets.token_urlsafe(32))"`, put it in
  `.env`, then run `.\start_all.ps1` (the API and Caddy read it when they start).
- `DB_PASSWORD`: required. No program has a built-in password any more: the API, dashboard,
  push alerts and both cameras stop at startup with "DB_PASSWORD is not set" if it is missing,
  and `start_all.ps1` checks it before stopping anything.
- `VAPID_PRIVATE_KEY_PATH`.
- The camera logins are in each `config.yml` (the code has no fallback password). The checkout
  picture in the web app comes from the checkout detector's stream, so it needs no camera
  settings of its own (`CHECKOUT_CAM_HOST`/`USER`/`PASSWORD` are no longer used).

**CORS.** Browsers only let other websites call the API if they are listed in
`CORS_ALLOWED_ORIGINS` in `.env` (comma-separated, e.g. `https://example.com`). It is empty by
default, which is all the system needs: the web app is served from the same address as `/api`,
and native apps (IQMSManager) and scripts are not affected by CORS. `*` is refused at startup.

Never put the key in the web app's code or in git.

**Configuration changes are recorded.** Every change to the open lanes (`/set-lanes` or the
dashboard's lane selector) and to a forecast setting (dashboard) is stored in the table
`config_changes`: when, the old and new value, and who as far as the system can tell. There
are no user accounts, so "who" is the source (API or dashboard) plus the caller's address
and app (API) or the browser's address and Windows user (dashboard). Behind Caddy and ngrok
the API may only see a local address; the app name is then the better clue. The dashboard
shows the last 50 changes ("Configuration change history"); there is deliberately no public
endpoint for it, since it contains addresses.

**Never expose:**
- the Vite dev server (`npm run dev`): development only, listens on `localhost`, never tunnel it;
- port 8000 (API), 8501 (dashboard: it can change forecast settings and has no login) and 5432
  (PostgreSQL; `pg_hba.conf` only accepts logins from this machine). Only Caddy on 3001 goes
  through ngrok;
- `.env`, the VAPID private key file and the camera passwords.

## 4. Logs and disk space

- `Head-Detector/LOGs/`, `.../Queue-Management-System-v2-main/LOGs/`: camera app logs, rotated at
  50 MB with 3 old copies (`LOG_MAX_MB`, `LOG_BACKUP_COUNT` in `.env`).
- `logs/`: output of the services started by `start_all.ps1`; the previous run is kept as `*.prev.log`.
- `.runtime/`: scheduler state and the last forecast run logs.
- `Head-Detector/ov_cache/`: OpenVINO compile cache, rebuilt automatically if deleted.

## 5. Tests

```powershell
.\tools\regression_test.ps1 -StaticOnly
```
or only the unit tests, with the entrance app's venv:
```powershell
$py = ".\Queue-Management-System-v2-main\Queue-Management-System-v2-main\venv\Scripts\python.exe"
& $py -m unittest discover -s prediction -t . -p "test_*.py"
& $py -m unittest discover -s tests -t . -p "test_*.py"
```
`tests/test_integration_ensemble.py` needs a database with forecast data. `tests/test_api_auth.py`
checks the API key without a database or a real key.
