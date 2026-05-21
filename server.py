"""
AR Face Recognition Server — Mohsin's Component
FastAPI + WebSocket + InsightFace + Qdrant

PDF Spec (Section 4):
  - Receive camera frames from Quest 3S via WebSocket
  - Detect + crop face from received frame
  - Generate InsightFace buffalo_l embedding
  - Query Qdrant DB (top-3, return highest if score >= 0.6)
  - If match found: call Fraz's crawl module with LinkedIn URL
  - If no match: return matched: false immediately
  - Return structured JSON to Quest with request_id echoed back
  - Handle multiple simultaneous requests (async + Redis-ready)

Contract A (Quest → Server):  { request_id, timestamp, image, bbox }
Contract B (Server → Quest):  { request_id, matched, confidence, name,
                                  university, degree, linkedin_url, github_url,
                                  skills, summary }
"""

import os
import asyncio
import base64
import json
import logging
import time
import uuid
from io import BytesIO
from datetime import datetime

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from embedder import FaceEmbedder
from database import VectorDB
from crawl_client import enrich
from server_config import settings

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("server")

from fastapi.responses import HTMLResponse

# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="VR Face Recognition Server",
    description="Mohsin's backend — face matching pipeline for Meta Quest 3S AR overlay.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_class=HTMLResponse, tags=["GUI"])
def index():
    """Beautiful dashboard and webcam demo for the Hugging Face Space."""
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>VR Face Server | Dashboard</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap" rel="stylesheet">
        <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
        <style>
            :root {
                --bg: #0f172a;
                --card: #1e293b;
                --accent: #38bdf8;
                --text: #f1f5f9;
                --success: #22c55e;
            }
            body { 
                font-family: 'Outfit', sans-serif; 
                background: var(--bg); 
                color: var(--text); 
                margin: 0; 
                display: flex; 
                flex-direction: column; 
                align-items: center; 
                min-height: 100vh;
                overflow-x: hidden;
            }
            .header {
                text-align: center;
                padding: 30px 20px;
                background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
                width: 100%;
                border-bottom: 1px solid #334155;
            }
            h1 { margin: 0; font-weight: 600; color: var(--accent); letter-spacing: -1px; }
            .status-bar {
                display: flex;
                gap: 15px;
                margin-top: 15px;
                justify-content: center;
                flex-wrap: wrap;
            }
            .status-item {
                background: rgba(56, 189, 248, 0.1);
                padding: 6px 14px;
                border-radius: 20px;
                font-size: 0.8rem;
                border: 1px solid rgba(56, 189, 248, 0.2);
            }
            .container {
                max-width: 1100px;
                width: 90%;
                margin: 30px 0;
                display: grid;
                grid-template-columns: 1fr 1.2fr;
                gap: 25px;
            }
            @media (max-width: 900px) { .container { grid-template-columns: 1fr; } }
            .card {
                background: var(--card);
                border-radius: 24px;
                padding: 25px;
                border: 1px solid #334155;
                box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.4);
                display: flex;
                flex-direction: column;
            }
            h2 { margin-top: 0; font-size: 1.1rem; color: var(--accent); opacity: 0.8; text-transform: uppercase; letter-spacing: 1px; }
            
            .btn {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                padding: 12px 20px;
                background: var(--accent);
                color: #0f172a;
                text-decoration: none;
                border-radius: 14px;
                font-weight: 600;
                cursor: pointer;
                border: none;
                transition: all 0.2s;
                font-family: inherit;
            }
            .btn:hover { transform: translateY(-2px); opacity: 0.9; box-shadow: 0 5px 15px rgba(56, 189, 248, 0.3); }
            .btn:active { transform: translateY(0); }
            .btn-alt { background: #334155; color: white; margin-top: 10px; }
            
            #camera-box {
                position: relative;
                width: 100%;
                aspect-ratio: 4/3;
                background: #000;
                border-radius: 18px;
                overflow: hidden;
                border: 2px solid #334155;
            }
            #video { width: 100%; height: 100%; object-fit: cover; }
            
            /* Shutter Button Styles */
            .shutter-control {
                display: flex;
                justify-content: center;
                margin-top: 20px;
                gap: 20px;
                align-items: center;
            }
            .shutter-btn {
                width: 70px;
                height: 70px;
                border-radius: 50%;
                background: white;
                border: 5px solid rgba(255,255,255,0.3);
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                transition: all 0.2s;
                padding: 0;
            }
            .shutter-btn:hover { transform: scale(1.05); border-color: var(--accent); }
            .shutter-btn:active { transform: scale(0.9); background: var(--accent); }
            .shutter-btn-inner {
                width: 50px;
                height: 50px;
                border-radius: 50%;
                border: 2px solid #0f172a;
            }
            
            #flash {
                position: absolute;
                top: 0; left: 0; right: 0; bottom: 0;
                background: white;
                opacity: 0;
                pointer-events: none;
                z-index: 10;
            }
            .flash-anim { animation: flashEffect 0.4s ease-out; }
            @keyframes flashEffect {
                0% { opacity: 0.8; }
                100% { opacity: 0; }
            }

            .result-panel {
                margin-top: 25px; padding: 25px; background: rgba(11, 15, 26, 0.6);
                border-radius: 24px; border: 1px solid var(--border); display: none;
            }
            .result-panel.active { display: block; animation: slideUp 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275); }
            @keyframes slideUp { from { opacity: 0; transform: translateY(30px); } to { opacity: 1; transform: translateY(0); } }
            
            .name-tag { font-size: 1.8rem; font-weight: 600; color: var(--text); margin-bottom: 2px; }
            .headline-tag { font-size: 1rem; color: var(--accent); font-weight: 400; margin-bottom: 8px; opacity: 0.9; }
            .uni-tag { font-size: 0.9rem; opacity: 0.6; margin-bottom: 15px; display: flex; align-items: center; gap: 8px; }
            .summary-tag { font-size: 0.95rem; line-height: 1.6; color: #cbd5e1; margin-top: 15px; border-top: 1px solid var(--border); padding-top: 15px; }
            
            .skills-container { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 15px; }
            .skill-badge {
                background: rgba(56, 189, 248, 0.1); color: var(--accent);
                padding: 4px 12px; border-radius: 8px; font-size: 0.75rem;
                border: 1px solid rgba(56, 189, 248, 0.2); font-weight: 600;
            }

            .social-links { display: flex; gap: 15px; margin-top: 20px; }
            .social-btn {
                width: 40px; height: 40px; border-radius: 10px; background: #2d334a;
                color: white; display: flex; align-items: center; justify-content: center;
                text-decoration: none; transition: all 0.2s; font-size: 1.2rem;
            }
            .social-btn:hover { background: var(--accent); color: #0b0f1a; transform: translateY(-3px); }

            .loader {
                width: 24px; height: 24px; border: 3px solid rgba(255,255,255,0.2);
                border-top-color: var(--accent); border-radius: 50%; animation: spin 1s linear infinite; display: none;
            }
            @keyframes spin { to { transform: rotate(360deg); } }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>VR Face Recognition Server</h1>
            <div class="status-bar">
                <div class="status-item"><i class="fas fa-circle" style="color: var(--success); font-size: 0.6rem; margin-right: 5px;"></i> System Online</div>
                <div class="status-item"><i class="fas fa-cloud" style="margin-right: 5px;"></i> Qdrant Cloud Connected</div>
                <div class="status-item"><i class="fas fa-users" style="margin-right: 5px;"></i> 27 Students Sync'd</div>
            </div>
        </div>

        <div class="container">
            <div class="card">
                <h2>Control Center</h2>
                <p style="opacity: 0.7; font-size: 0.9rem; line-height: 1.6;">Testing hub for the Meta Quest 3S backend. Detect faces and enrich profiles from LinkedIn in real-time.</p>
                
                <div style="margin-top: auto;">
                    <a href="/people" target="_blank" class="btn btn-alt" style="width: 100%;"><i class="fas fa-database" style="margin-right: 10px;"></i> View Database</a>
                    <a href="/docs" target="_blank" class="btn btn-alt" style="width: 100%;"><i class="fas fa-code" style="margin-right: 10px;"></i> API Documentation</a>
                </div>
            </div>

            <div class="card">
                <h2>Webcam Shutter Demo</h2>
                <div id="camera-box">
                    <video id="video" autoplay playsinline muted></video>
                    <div id="flash"></div>
                </div>

                <div class="shutter-control">
                    <button id="camera-toggle" class="btn"><i class="fas fa-video" style="margin-right: 10px;"></i> Enable Camera</button>
                    <button id="shutter" class="shutter-btn" style="display: none;">
                        <div class="shutter-btn-inner"></div>
                    </button>
                    <div id="shutter-loader" class="loader"></div>
                </div>

                <div id="result" class="result-panel">
                    <div class="name-tag" id="res-name">-</div>
                    <div class="headline-tag" id="res-headline">-</div>
                    <div class="uni-tag"><i class="fas fa-university"></i> <span id="res-uni">-</span></div>
                    
                    <div class="skills-container" id="res-skills"></div>
                    
                    <div class="summary-tag" id="res-summary">Analyzing professional profile...</div>
                    
                    <div class="social-links">
                        <a href="#" id="link-ln" class="social-btn" target="_blank" title="LinkedIn"><i class="fab fa-linkedin-in"></i></a>
                        <a href="#" id="link-gh" class="social-btn" target="_blank" title="GitHub"><i class="fab fa-github"></i></a>
                    </div>
                </div>
            </div>
        </div>
        <script>
            const video = document.getElementById('video');
            const cameraToggle = document.getElementById('camera-toggle');
            const shutter = document.getElementById('shutter');
            const flash = document.getElementById('flash');
            const resultPanel = document.getElementById('result');
            const loader = document.getElementById('shutter-loader');
            
            let ws = null;
            let enrichTimer = null;
            let seconds = 0;

            function startTimer() {
                seconds = 0;
                const summaryTag = document.getElementById('res-summary');
                summaryTag.innerHTML = `<div style="color: var(--accent); font-weight: bold; margin-bottom: 10px;">[STALE CACHE]</div> Starting background enrichment... <span id="timer">0s</span>`;
                
                clearInterval(enrichTimer);
                enrichTimer = setInterval(() => {
                    seconds++;
                    const timerElem = document.getElementById('timer');
                    if (timerElem) timerElem.innerText = seconds + 's';
                }, 1000);
            }

            function stopTimer(wasSuccessful) {
                clearInterval(enrichTimer);
            }

            function updateUI(data) {
                resultPanel.classList.add('active');
                
                // Map the nested JSON response to the UI
                const identity = data.identity || {};
                const academic = data.academic || {};
                const professional = data.professional || {};
                const contact = data.contact || {};

                document.getElementById('res-name').innerText = identity.name || data.name || "Unknown";
                document.getElementById('res-headline').innerText = identity.headline || data.headline || academic.degree || data.degree || "Professional Student";
                document.getElementById('res-uni').innerText = academic.university || data.university || "Unknown University";
                document.getElementById('res-summary').innerText = professional.summary || data.summary || "No summary available.";
                
                // Update Skills
                const skillsBox = document.getElementById('res-skills');
                skillsBox.innerHTML = '';
                const skillsList = professional.skills || data.skills || [];
                if (skillsList.length > 0) {
                    skillsList.slice(0, 8).forEach(skill => {
                        const span = document.createElement('span');
                        span.className = 'skill-badge';
                        span.innerText = skill;
                        skillsBox.appendChild(span);
                    });
                }

                // Update Links (Properly hide if empty)
                const ln = document.getElementById('link-ln');
                const gh = document.getElementById('link-gh');
                
                const linkedinUrl = contact.linkedin_url || data.linkedin_url;
                if (linkedinUrl && linkedinUrl !== "#") { 
                    ln.href = linkedinUrl; 
                    ln.style.display = 'inline-flex';
                } else {
                    ln.style.display = 'none';
                }
                
                const githubUrl = contact.github_url || data.github_url;
                if (githubUrl && githubUrl !== "#") { 
                    gh.href = githubUrl; 
                    gh.style.display = 'inline-flex';
                } else {
                    gh.style.display = 'none';
                }
            }

            cameraToggle.onclick = async () => {
                try {
                    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
                    video.srcObject = stream;
                    
                    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                    ws = new WebSocket(`${protocol}//${window.location.host}/ws`);
                    
                    ws.onmessage = (event) => {
                        const data = JSON.parse(event.data);
                        console.log("WS Message:", data);
                        
                        if (data.enrichment_failed) {
                            stopTimer();
                            const sum = document.getElementById('res-summary');
                            sum.innerHTML = `<div style="color: var(--danger); font-weight: bold;">[ENRICHMENT FAILED]</div> ${data.error}`;
                            return;
                        }
                        
                        if (data.matched) {
                            updateUI(data);
                            
                            const isStale = data.meta ? data.meta.is_stale : data.is_stale;
                            const hasSummary = (data.professional && data.professional.summary) || data.summary;
                            
                            if (data.enrichment_complete || data.is_update) {
                                stopTimer(true);
                                const sum = document.getElementById('res-summary');
                                sum.style.color = 'var(--success)';
                                setTimeout(() => sum.style.color = '', 3000);
                            } else if (isStale || !hasSummary) {
                                startTimer();
                            }
                        } else if (!data.is_update) {
                            resultPanel.classList.remove('active');
                            alert("No face recognized. Please look directly at the camera.");
                        }
                        
                        shutter.style.opacity = '1';
                        shutter.disabled = false;
                        loader.style.display = 'none';
                    };

                    cameraToggle.style.display = 'none';
                    shutter.style.display = 'flex';
                } catch (e) {
                    alert("Camera or WebSocket error: " + e);
                }
            };

            shutter.onclick = () => {
                if (!ws || ws.readyState !== WebSocket.OPEN) {
                    alert("WebSocket not connected. Please refresh.");
                    return;
                }
                flash.classList.remove('flash-anim');
                void flash.offsetWidth;
                flash.classList.add('flash-anim');
                const canvas = document.createElement('canvas');
                canvas.width = video.videoWidth;
                canvas.height = video.videoHeight;
                canvas.getContext('2d').drawImage(video, 0, 0);
                const base64 = canvas.toDataURL('image/jpeg', 0.8);
                shutter.style.opacity = '0.5';
                shutter.disabled = true;
                loader.style.display = 'block';
                ws.send(JSON.stringify({
                    request_id: 'shutter-' + Date.now(),
                    timestamp: Date.now(),
                    image: base64
                }));
            };
        </script>
    </body>
    </html>
    """

# ─── Globals (loaded once at startup) ────────────────────────────────────────
embedder: FaceEmbedder = None
db: VectorDB = None


@app.on_event("startup")
async def startup():
    global embedder, db
    log.info("=" * 60)
    log.info("Starting VR Face Recognition Server (Mohsin)")
    log.info(f"  Model          : {settings.INSIGHTFACE_MODEL}")
    log.info(f"  Threshold      : {settings.CONFIDENCE_THRESHOLD}")
    log.info(f"  Crawl mode     : {'DUMMY (simulate Fraz)' if settings.CRAWL_DUMMY_MODE else 'REAL (Internal)'}")
    log.info(f"  Redis          : {'enabled' if settings.USE_REDIS else 'disabled (single-user mode)'}")
    log.info("=" * 60)

    log.info("Loading InsightFace model...")
    embedder = FaceEmbedder()

    log.info("Connecting to Qdrant...")
    db = VectorDB()
    db.ensure_collection()

    # Create directory for person JSON files
    os.makedirs("scans", exist_ok=True)

    log.info("Server ready ✓")


# ═══════════════════════════════════════════════════════════════════════════
#  REST ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════

# ── Health ────────────────────────────────────────────────────────────────

@app.get("/health", tags=["Utility"])
def health():
    """Quick liveness check. Quest app can ping this to confirm server is up."""
    return {
        "status": "ok",
        "model": embedder.model_name if embedder else "not loaded",
        "db_count": db.count() if db else 0,
        "crawl_mode": "dummy" if settings.CRAWL_DUMMY_MODE else "real",
    }


# ── POST /match  (REST version of Quest → Server, Contract A) ────────────

class MatchRequest(BaseModel):
    """Contract A — payload sent from Quest 3S (or test client)."""
    request_id: str   # UUID string, unique per capture event
    timestamp: int    # Unix timestamp in milliseconds
    image: str        # Base64-encoded JPG of full camera frame
    bbox: dict = {}   # Optional pre-detected bbox: {x, y, w, h} in pixels
                      # If provided, server crops to this region before embedding.
                      # If omitted or empty, server detects faces itself.
    skip_crawl: bool = False # Fast DB match only


@app.post("/match", tags=["Recognition"])
async def match_rest(req: MatchRequest):
    """
    REST version of the recognition endpoint (Contract A/B).
    Use this for testing without WebSocket.

    Quest app uses /ws (WebSocket) for lower latency in production,
    but this endpoint is identical in behaviour and useful for debugging.
    """
    t0 = time.perf_counter()
    img = _b64_to_cv2(req.image)
    if img is None:
        raise HTTPException(400, "Invalid base64 image.")

    # If Quest pre-detected the face and sent a bbox, crop to it first.
    # This saves server-side detection time (Quest passthrough camera detected it).
    if req.bbox and all(k in req.bbox for k in ("x", "y", "w", "h")):
        x, y, w, h = int(req.bbox["x"]), int(req.bbox["y"]), int(req.bbox["w"]), int(req.bbox["h"])
        img_for_embed = img[y:y+h, x:x+w]
    else:
        img_for_embed = img   # server will detect face itself

    loop = asyncio.get_event_loop()
    result, scrape_meta = await loop.run_in_executor(
        None,
        lambda: _run_pipeline_sync(req.request_id, img_for_embed, skip_crawl=req.skip_crawl)
    )

    if scrape_meta:
        # spawn background task to update DB
        asyncio.create_task(_background_enrich_and_update(
            scrape_meta["linkedin_url"], req.request_id, scrape_meta["name"],
            scrape_meta["education"], scrape_meta["skills"], scrape_meta["github_url"],
            scrape_meta["person_id"]
        ))

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    log.info(
        f"[{req.request_id[:8]}] POST /match | matched={result['matched']} "
        f"conf={result.get('confidence', 0):.3f} | {elapsed_ms} ms"
    )
    return result


# ── POST /enrich/manual (Manually trigger scraping) ──────────────────────────────

class ManualEnrichRequest(BaseModel):
    person_id: str

@app.post("/enrich/manual", tags=["Scraping"])
async def enrich_manual(req: ManualEnrichRequest):
    """
    Manually trigger LinkedIn scraping and AI enrichment for a specific person.
    
    Provide the 'person_id' (UUID or name) in a JSON body.
    """
    person_id = req.person_id
    all_people = db.list_all()
    
    # Try finding by ID first, then by name
    person = next((p for p in all_people if p["person_id"] == person_id), None)
    if not person:
        person = next((p for p in all_people if p["name"].lower() == person_id.lower()), None)
        
    if not person:
        raise HTTPException(404, f"Student '{person_id}' not found in database.")
        
    linkedin_url = person.get("linkedin_url")
    if not linkedin_url:
        raise HTTPException(400, f"Student '{person['name']}' has no LinkedIn URL.")

    log.info(f"Manual enrichment triggered for: {person['name']} ({linkedin_url})")

    try:
        # Use the already-imported 'enrich' function from crawl_client.py
        request_id = f"manual-{uuid.uuid4().hex[:8]}"
        updated_data = await enrich(
            linkedin_url=linkedin_url,
            request_id=request_id,
            name=person["name"],
            education=person.get("degree", ""),
            skills=person.get("skills", []),
            github_url=person.get("github_url")
        )
        
        if not updated_data:
            raise HTTPException(500, "Scraper returned no data.")

        # Update Qdrant — filter out empty fields so we don't clobber existing data
        # Pass 'person' as the second argument to handle ADD_IF_MISSING logic
        filtered_data = _filter_scrape_fields(updated_data, person)
        filtered_data["last_scraped_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        db.update_payload(person["person_id"], filtered_data)
        
        return {
            "status": "success",
            "message": f"Successfully updated {person['name']}",
            "updated_fields": list(updated_data.keys()),
            "data": updated_data
        }
    except Exception as e:
        log.error(f"Enrichment failed for {person['name']}: {str(e)}")
        raise HTTPException(500, f"Enrichment failed: {str(e)}")


# ── POST /scrape (Directly scrape any LinkedIn profile) ─────────────────────────

class DirectScrapeRequest(BaseModel):
    linkedin_url: str
    name: str = "Test User"

@app.post("/scrape", tags=["Scraping"])
async def scrape_profile_direct(req: DirectScrapeRequest):
    """
    Directly scrape and enrich any LinkedIn profile using our scraper pipeline.
    Does not require the person to be registered in the Qdrant database first.
    """
    log.info(f"Direct scraping triggered for URL: {req.linkedin_url}")
    try:
        request_id = f"direct-{uuid.uuid4().hex[:8]}"
        updated_data = await enrich(
            linkedin_url=req.linkedin_url,
            request_id=request_id,
            name=req.name
        )
        if not updated_data:
            raise HTTPException(500, "Scraper returned no data.")
        return {
            "status": "success",
            "linkedin_url": req.linkedin_url,
            "data": updated_data
        }
    except Exception as e:
        log.error(f"Direct scrape failed for {req.linkedin_url}: {str(e)}")
        raise HTTPException(500, f"Direct scrape failed: {str(e)}")



class EnrichRequest(BaseModel):
    request_id: str
    person_id: str
    name: str
    linkedin_url: str
    education: str = ""
    skills: list[str] = []
    github_url: str | None = None

@app.post("/enrich", tags=["Recognition"])
async def enrich_rest(req: EnrichRequest):
    """
    Dedicated endpoint to trigger Fraz's scraper asynchronously.
    Use this after getting a fast DB match.
    """
    try:
        crawl_data = await enrich(
            linkedin_url=req.linkedin_url,
            request_id=req.request_id,
            name=req.name,
            education=req.education,
            skills=req.skills,
            github_url=req.github_url,
        )

        # ── Only write to DB if the scraper actually retrieved a profile ──
        scrape_ok = bool(crawl_data and (crawl_data.get("name") or crawl_data.get("experience") or crawl_data.get("photo_url")))
        if scrape_ok:
            # Fetch existing DB record BEFORE writing so we know what's already there
            all_people = db.list_all()
            existing = next((p for p in all_people if p["person_id"] == req.person_id), {})

            safe = _filter_scrape_fields(crawl_data, existing)
            safe["last_scraped_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            log.info(f"[{req.request_id[:8]}] Scrape succeeded — writing {len(safe)} fields to DB: {list(safe.keys())}")
            db.update_payload(req.person_id, safe)

            # Re-read merged DB state and save to JSON
            all_people2 = db.list_all()
            db_payload = next((p for p in all_people2 if p["person_id"] == req.person_id), {})
            full_response = _build_match_response(req.request_id, 1.0, db_payload, {}, req.person_id)
            _save_scan_result(full_response)
        else:
            log.warning(f"[{req.request_id[:8]}] Scrape returned no usable data (Apify error?). DB NOT updated.")

        return {"status": "success", "data": crawl_data}
    except Exception as e:
        log.error(f"[{req.request_id[:8]}] Async enrich error: {e}")
        raise HTTPException(500, str(e))


@app.post("/clear_cache/{person_id}", tags=["Recognition"])
async def clear_cache(person_id: str):
    """Utility endpoint for simulator/debugging to wipe a person's scraped cache.
    
    ONLY clears scraper-generated fields. Never touches registration data
    (name, degree, university, contact_info, projects, achievements, languages, skills).
    """
    clear_data = {
        # ── Scraper-generated fields reset to sentinel empty values ──
        "summary": "",
        "raw_summary": "",
        "experience": [],
        "github_repos": [],
        "github_languages": [],
        "github_bio": "",
        "github_readme": "",
        "last_scraped_at": "",  # empty string = stale flag
        "extra_links": [],
        "photo_url": "",
        "location": "",
        "open_to_work": False,
        "connections_count": 0,
        "certifications": [],
        "services": [],
        "languages_spoken": [],
        # Note: 'education' is intentionally NOT cleared — it was pre-populated in registration
    }
    db.update_payload(person_id, clear_data)
    log.info(f"Cache cleared for person_id={person_id}")
    return {"status": "Cache cleared successfully"}


# ── Registration endpoints (for Shamil / team to register faces) ──────────

class RegisterRequest(BaseModel):
    name: str
    linkedin_url: str = ""
    headline: str = ""
    university: str = "ITU Lahore"
    degree: str = ""
    about: str = ""
    github_url: str | None = None
    skills: list[str] = []
    images_b64: list[str]   # 3–5 base64-encoded JPEG/PNG strings


@app.post("/register", tags=["Database"])
async def register_person(req: RegisterRequest):
    """
    Register a person into the face DB.
    Provide 3–5 images for best accuracy (different angles, lighting).

    This is used by Shamil's pipeline to populate the university_faces DB.
    Mohsin's team can also use this for quick manual testing.
    """
    embeddings = []
    for img_b64 in req.images_b64:
        img = _b64_to_cv2(img_b64)
        if img is None:
            continue
        embs = embedder.get_embeddings(img)
        if embs:
            embeddings.append(embs[0])   # take best face per image

    if not embeddings:
        raise HTTPException(400, "No valid faces detected in any provided image.")

    # Average across all provided embeddings for robustness
    avg_embedding = np.mean(embeddings, axis=0)
    avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)

    person_id = str(uuid.uuid4())
    payload = {
        "name": req.name,
        "linkedin_url": req.linkedin_url,
        "headline": req.headline,
        "university": req.university,
        "degree": req.degree,
        "about": req.about,
        "github_url": req.github_url,
        "skills": req.skills,
        "registered_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    db.upsert(person_id, avg_embedding.tolist(), payload)
    log.info(f"Registered: {req.name} (id={person_id})")
    return {"status": "registered", "person_id": person_id, "name": req.name}


@app.get("/people", tags=["Database"])
def list_people():
    """Return all registered people (no vectors, just metadata)."""
    return db.list_all()


@app.delete("/people/{person_id}", tags=["Database"])
def delete_person(person_id: str):
    db.delete(person_id)
    return {"status": "deleted", "person_id": person_id}


# ═══════════════════════════════════════════════════════════════════════════
#  WEBSOCKET ENDPOINT (primary Quest 3S interface — Contract A/B)
# ═══════════════════════════════════════════════════════════════════════════

@app.websocket("/ws")
async def ws_recognize(websocket: WebSocket):
    """
    Primary real-time interface for Quest 3S.

    Protocol (Contract A → B):

    Client → Server (send per captured frame):
      {
        "request_id": "<UUID>",
        "timestamp": <unix ms>,
        "image": "<base64 JPG>",
        "bbox": { "x": 0, "y": 0, "w": 0, "h": 0 }   // optional
      }

    Server → Client (Contract B):
      {
        "request_id": "<same UUID>",
        "matched": true/false,
        "confidence": 0.87,
        "name": "Ali Khan",
        "university": "ITU, CS Department",
        "degree": "BS CS 2025",
        "linkedin_url": "https://linkedin.com/in/...",
        "github_url": "https://github.com/...",
        "skills": ["Python", "ML", "FastAPI", "React", "Git"],
        "summary": "Ali is a final-year CS student..."
      }

    Error response:
      { "request_id": "<UUID>", "error": "description" }
    """
    await websocket.accept()
    client_addr = websocket.client
    log.info(f"WebSocket connected: {client_addr}")

    try:
        while True:
            raw = await websocket.receive_text()
            t0 = time.perf_counter()

            # ── Parse incoming frame ──────────────────────────────────────
            try:
                msg = json.loads(raw)
                request_id = msg.get("request_id", str(uuid.uuid4()))
                img_b64 = msg["image"]
                bbox = msg.get("bbox", {})
                skip_crawl = msg.get("skip_crawl", False)
            except (KeyError, json.JSONDecodeError) as e:
                await websocket.send_text(json.dumps({"error": f"Bad message format: {e}"}))
                continue

            # ── Decode image ──────────────────────────────────────────────
            img = _b64_to_cv2(img_b64)
            if img is None:
                await websocket.send_text(json.dumps({
                    "request_id": request_id,
                    "error": "invalid image data",
                }))
                continue

            # ── Optional: crop to Quest-detected bbox ─────────────────────
            if bbox and all(k in bbox for k in ("x", "y", "w", "h")):
                x, y, w, h = int(bbox["x"]), int(bbox["y"]), int(bbox["w"]), int(bbox["h"])
                img_for_embed = img[y:y+h, x:x+w]
            else:
                img_for_embed = img

            # ── Run pipeline sync in executor ──
            loop = asyncio.get_event_loop()
            result, scrape_meta = await loop.run_in_executor(
                None,
                lambda: _run_pipeline_sync(request_id, img_for_embed, skip_crawl=skip_crawl)
            )

            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            result["_ms"] = elapsed_ms   # internal timing, not in spec but useful

            # ── Log per PDF spec (Section 4.5) ────────────────────────────
            log.info(
                f"[{request_id[:8]}] WS | matched={result['matched']} "
                f"conf={result.get('confidence', 0):.3f} "
                f"name={result.get('name', '-')!r} | {elapsed_ms} ms"
            )

            await websocket.send_text(json.dumps(result))
            
            # ── Push update if needed ─────────────────────────────────────
            if scrape_meta:
                asyncio.create_task(_enrich_and_push_ws(request_id, scrape_meta, websocket))

    except WebSocketDisconnect:
        log.info(f"WebSocket disconnected: {client_addr}")
    except Exception as e:
        log.exception(f"WebSocket error: {e}")


async def _background_enrich_and_update(linkedin_url, request_id, name, education, skills, github_url, person_id):
    """Background task to silently refresh stale LinkedIn data in Qdrant."""
    try:
        crawl_data = await enrich(
            linkedin_url=linkedin_url,
            request_id=request_id,
            name=name,
            education=education,
            skills=skills,
            github_url=github_url,
        )
        scrape_ok = bool(crawl_data and (crawl_data.get("name") or crawl_data.get("experience") or crawl_data.get("photo_url")))
        if scrape_ok:
            # Fetch existing before writing
            all_people = db.list_all()
            existing = next((p for p in all_people if p["person_id"] == person_id), {})
            safe = _filter_scrape_fields(crawl_data, existing)
            safe["last_scraped_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            db.update_payload(person_id, safe)
            log.info(f"[{request_id[:8]}] Background update complete for person {person_id}")
        else:
            log.warning(f"[{request_id[:8]}] Background scrape returned no data. DB NOT updated.")
    except Exception as e:
        log.error(f"[{request_id[:8]}] Background update error: {e}")


# ═══════════════════════════════════════════════════════════════════════════
#  CORE PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

async def _enrich_and_push_ws(request_id: str, scrape_meta: dict, websocket: WebSocket):
    """Background task to scrape, update DB, and push new data via WebSocket."""
    person_id = scrape_meta["person_id"]
    try:
        log.info(f"[{request_id[:8]}] STARTING background scrape for {scrape_meta['name']} (URL: {scrape_meta['linkedin_url']})")
        
        # Log settings to verify we aren't in dummy mode
        log.info(f"[{request_id[:8]}] Mode: {'DUMMY' if settings.CRAWL_DUMMY_MODE else 'REAL'}")
        
        crawl_data = await enrich(
            linkedin_url=scrape_meta["linkedin_url"],
            request_id=request_id,
            name=scrape_meta["name"],
            education=scrape_meta["education"],
            skills=scrape_meta["skills"],
            github_url=scrape_meta["github_url"],
        )
        
        if not crawl_data:
            log.error(f"[{request_id[:8]}] SCRAPE FAILED: enrich() returned None. Check if Gemini API key is valid or LinkedIn is blocking.")
            await websocket.send_text(json.dumps({
                "request_id": request_id,
                "enrichment_failed": True,
                "error": "Apify or Gemini failed."
            }))
            return

        log.info(f"[{request_id[:8]}] SCRAPE SUCCESS: Got data for {scrape_meta['name']}")
        crawl_data["last_scraped_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        
        # Verify scrape actually returned a real profile before touching DB
        scrape_ok = bool(crawl_data.get("name") or crawl_data.get("experience") or crawl_data.get("photo_url"))
        if not scrape_ok:
            log.warning(f"[{request_id[:8]}] WS scrape returned empty profile. DB NOT updated.")
            await websocket.send_text(json.dumps({
                "request_id": request_id,
                "enrichment_failed": True,
                "error": "Profile could not be found."
            }))
            return

        # Update DB — use existing db_payload (already in scrape_meta) to know what NOT to overwrite
        existing = scrape_meta["db_payload"]
        filtered = _filter_scrape_fields(crawl_data, existing)
        filtered["last_scraped_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        await asyncio.get_event_loop().run_in_executor(
            None, lambda: db.update_payload(person_id, filtered)
        )
        
        # Build updated result using the original db_payload + new crawl_data
        updated_result = _build_match_response(
            request_id, scrape_meta["confidence"], scrape_meta["db_payload"], crawl_data, person_id
        )
        updated_result["is_update"] = True
        
        # Push to client
        await websocket.send_text(json.dumps(updated_result))
        log.info(f"[{request_id[:8]}] PUSHED updated enriched data to WS for {scrape_meta['name']}")
    except Exception as e:
        log.error(f"[{request_id[:8]}] CRITICAL WS background update error: {str(e)}")
        import traceback
        log.error(traceback.format_exc())

def _run_pipeline_sync(request_id: str, img: np.ndarray, skip_crawl: bool = False) -> tuple[dict, dict | None]:
    """
    Synchronous pipeline: Detect face, query DB, and check cache staleness.
    Returns: (immediate_result, scrape_metadata_if_needed)
    """
    # ── Step 1: Detect + embed ────────────────────────────────────────────
    face_objects = embedder.get_face_objects(img)

    if not face_objects:
        log.info(f"[{request_id[:8]}] No face detected in frame.")
        return _no_match_response(request_id), None

    # Use the largest (closest) face
    best_face = face_objects[0]
    embedding = best_face["embedding"]

    # ── Step 2: Query Qdrant (top-3 candidates) ───────────────────────────
    candidates = db.search(embedding, top_k=settings.TOP_K)

    if not candidates:
        log.info(f"[{request_id[:8]}] DB empty or no candidates returned.")
        return _no_match_response(request_id), None

    top_hit = candidates[0]   # highest cosine similarity
    confidence = top_hit["score"]
    payload = top_hit["payload"]
    person_id = top_hit["person_id"]

    # ── Step 3: Threshold check (PDF spec: 0.6) ───────────────────────────
    if confidence < settings.CONFIDENCE_THRESHOLD:
        log.info(
            f"[{request_id[:8]}] Below threshold: "
            f"best={payload.get('name', '?')} conf={confidence:.3f} < {settings.CONFIDENCE_THRESHOLD}"
        )
        return _no_match_response(request_id), None

    # ── Step 4: Check Cache Staleness ─────────────────────────────────────
    log.info(f"[{request_id[:8]}] Match: {payload.get('name')} conf={confidence:.3f} → checking cache")

    linkedin_url = payload.get("linkedin_url", "")
    github_url = payload.get("github_url")
    skills = payload.get("skills", [])
    education = _build_education_string(payload)
    name = payload.get("name", "")

    needs_scrape = False
    summary_text = payload.get("summary", "")

    if not skip_crawl:
        last_scraped = payload.get("last_scraped_at")
        
        # Force update if the data is literally the "Simulated" placeholder
        if "[SIMULATED]" in summary_text:
            needs_scrape = True
            log.info(f"[{request_id[:8]}] Dummy data detected. Forcing real enrichment...")
        elif not last_scraped:
            needs_scrape = True
            log.info(f"[{request_id[:8]}] No previous scrape data. Needs scrape.")
        else:
            try:
                last_time = datetime.strptime(last_scraped, "%Y-%m-%dT%H:%M:%S")
                # Cache window: 24 hours
                hours_old = (datetime.now() - last_time).total_seconds() / 3600
                if hours_old > 24:
                    needs_scrape = True
                    log.info(f"[{request_id[:8]}] Cache is stale ({hours_old:.1f}h old). Needs scrape.")
                else:
                    log.info(f"[{request_id[:8]}] Cache is fresh ({hours_old:.1f}h old). Skipping background scrape.")
            except Exception as e:
                log.warning(f"Failed to parse last_scraped_at: {e}")
                needs_scrape = True

    # ── Step 5: Assemble Contract B response from CACHE ───────────────────
    result = _build_match_response(request_id, confidence, payload, {}, person_id)
    _save_scan_result(result)
    
    scrape_meta = None
    if needs_scrape:
        scrape_meta = {
            "linkedin_url": linkedin_url,
            "name": name,
            "education": education,
            "skills": skills,
            "github_url": github_url,
            "person_id": person_id,
            "confidence": confidence,
            "db_payload": payload
        }
        
    return result, scrape_meta


# ─── Response builders ────────────────────────────────────────────────────

def _save_scan_result(data: dict):
    """Store all information for a person in a dedicated JSON file."""
    # Support both flat 'name' and nested 'identity.name'
    name = data.get("name") or data.get("identity", {}).get("name")
    if not name:
        return
        
    # Clean name for filename
    safe_name = "".join([c if c.isalnum() else "_" for c in name]).lower()
    filepath = os.path.join("scans", f"{safe_name}.json")
    
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        log.info(f"Updated JSON file for person: {name} -> {filepath}")
    except Exception as e:
        log.error(f"Failed to save JSON for {name}: {e}")


def _no_match_response(request_id: str) -> dict:
    """Contract B — no match (PDF spec: matched: false, never return wrong name)."""
    return {
        "request_id": request_id,
        "matched": False,
        "confidence": 0.0,
        "person_id": "",
        "identity": {},
        "contact": {},
        "academic": {},
        "professional": {},
        "projects": [],
        "github": {},
        "resume": {},
        "meta": {}
    }


def _build_match_response(
    request_id: str,
    confidence: float,
    db_payload: dict,
    crawl_data: dict,
    person_id: str = "",
) -> dict:
    """
    Contract B — successful match response.
    Merges DB metadata (Shamil's data) with enriched crawl data (Fraz's data) OR cached data from Qdrant.
    """
    # ── 1. Basic / Professional Fields ──────────────────────────────────────
    # RULE: crawl_data (scraper) wins only if its value is non-empty. Otherwise DB wins.
    # This prevents empty scraper results from erasing manually-registered data.
    skills = crawl_data.get("skills") or db_payload.get("skills", [])
    
    summary = crawl_data.get("summary") or crawl_data.get("raw_summary") or db_payload.get("summary") or db_payload.get("raw_summary", "")
    if isinstance(summary, str):
        summary = summary.replace("[SIMULATED — set CRAWL_DUMMY_MODE=False to use Fraz's real module]", "").strip()

    education = crawl_data.get("education") or db_payload.get("education") or _build_education_string(db_payload)
    
    experience = crawl_data.get("experience") or db_payload.get("experience", [])
    certifications = crawl_data.get("certifications") or db_payload.get("certifications", [])
    services = crawl_data.get("services") or db_payload.get("services", [])
    # achievements: DB is authoritative (manually entered resume data)
    achievements = db_payload.get("achievements") or crawl_data.get("achievements", [])
    
    # ── 2. Identity / Contact ───────────────────────────────────────────────
    contact_info = db_payload.get("contact_info", {}) or {}
    photo_url = crawl_data.get("photo_url") or db_payload.get("photo_url") or ""
    location = crawl_data.get("location") or db_payload.get("location") or ""
    open_to_work = crawl_data.get("open_to_work") if crawl_data.get("open_to_work") else db_payload.get("open_to_work", False)
    connections_count = crawl_data.get("connections_count") or db_payload.get("connections_count", 0)

    # About text: prefer DB registered 'about', fallback to scraped raw_about
    about_text = db_payload.get("about") or crawl_data.get("raw_about") or db_payload.get("raw_about") or ""

    # ── 3. Projects / GitHub ────────────────────────────────────────────────
    # DB registration projects are authoritative — scraper projects only ADD new ones
    db_projects = db_payload.get("projects", []) or []
    crawl_projects = crawl_data.get("projects") or []
    # Merge by title: DB entry wins on conflict
    merged_projects = {p.get("title", ""): p for p in db_projects if p.get("title")}
    for cp in crawl_projects:
        if cp.get("title") and cp["title"] not in merged_projects:
            merged_projects[cp["title"]] = cp
    projects_list = list(merged_projects.values()) if merged_projects else (db_projects or crawl_projects)

    github_url = crawl_data.get("github_url") or db_payload.get("github_url") or ""
    github_repos = crawl_data.get("github_repos") or db_payload.get("github_repos", [])
    github_languages = crawl_data.get("github_languages") or db_payload.get("github_languages", [])
    github_bio = crawl_data.get("github_bio") or db_payload.get("github_bio") or ""
    github_readme = crawl_data.get("github_readme") or db_payload.get("github_readme") or ""

    # ── 4. Resume / Meta ────────────────────────────────────────────────────
    # 'languages_spoken' written by scraper; 'languages' is the DB registration field
    languages_spoken = (
        crawl_data.get("languages_spoken")
        or db_payload.get("languages_spoken")
        or db_payload.get("languages")
        or []
    )
    resume_url = crawl_data.get("resume_url") or db_payload.get("resume_url") or ""
    
    last_scraped_at = db_payload.get("last_scraped_at") or ""
    is_stale = not bool(last_scraped_at)

    return {
        "request_id": request_id,
        "matched": True,
        "confidence": round(confidence, 4),
        "person_id": person_id,

        "identity": {
            "name": db_payload.get("name", ""),
            "headline": crawl_data.get("headline") or db_payload.get("headline", ""),
            "photo_url": photo_url,
            "location": location,
            "open_to_work": open_to_work,
            "connections": connections_count
        },

        "contact": {
            "email": contact_info.get("email", ""),
            "phone": contact_info.get("phone", ""),
            "address": contact_info.get("address", ""),
            "linkedin_url": db_payload.get("linkedin_url", ""),
            "github_url": github_url
        },

        "academic": {
            "university": db_payload.get("university", ""),
            "degree": education,
            "education": db_payload.get("education_details", []) # Placeholder if we parse detailed edu later
        },

        "professional": {
            "summary": summary,
            "about": about_text,
            "skills": skills,
            "experience": experience,
            "certifications": certifications,
            "services": services,
            "achievements": achievements
        },

        "projects": projects_list,

        "github": {
            "url": github_url,
            "bio": github_bio,
            "repos": github_repos,
            "primary_languages": github_languages,
            "readme": github_readme
        },

        "resume": {
            "url": resume_url,
            "languages_spoken": languages_spoken
        },

        "meta": {
            "is_update": False,
            "is_stale": is_stale,
            "last_scraped_at": last_scraped_at,
            "source": "fresh" if crawl_data else "cache",
            "extra_links": crawl_data.get("extra_links") or db_payload.get("extra_links", [])
        }
    }


def _build_education_string(payload: dict) -> str:
    """Combine degree + university into a single display string."""
    degree = payload.get("degree", "")
    university = payload.get("university", "")
    if degree and university:
        return f"{degree}, {university}"
    return degree or university or ""


def _filter_scrape_fields(new_data: dict, existing: dict) -> dict:
    """
    Safely merge scraper output into the DB using a two-tier rule set.

    ALWAYS_UPDATE  — fresh LinkedIn live data, always replace what’s in DB:
        summary, raw_summary, headline, photo_url, location,
        open_to_work, connections_count, certifications, services, resume_url

    ADD_IF_MISSING — only write if the DB field is currently empty/null:
        experience, raw_about, education, github_url, github_bio,
        github_readme, github_repos, github_languages, languages_spoken,
        extra_links
        (skills is kept from registration — the manual skill groups are richer)

    Everything else is IGNORED — those are registration-owned fields:
        projects, achievements, about, skills, contact_info, languages,
        name, degree, university, registered_at, etc.

    Special rules:
      - summary / raw_summary: rejected if they contain error/unavailable text
      - open_to_work: only write if True (False is the assumed default)
      - connections_count: only write if > 0
      - Any list / string: only write if non-empty
    """
    ALWAYS_UPDATE = {
        "summary", "raw_summary",
        "headline",
        "photo_url",
        "location",
        "open_to_work",
        "connections_count",
        "certifications",
        "services",
        "resume_url",
    }
    ADD_IF_MISSING = {
        "experience",
        "raw_about",
        "education",
        "github_url",
        "github_bio",
        "github_readme",
        "github_repos",
        "github_languages",
        "languages_spoken",
        "extra_links",
        # Note: 'skills' intentionally omitted — registration skill groups are richer
        # Note: 'projects' intentionally omitted — registration projects are authoritative
    }

    filtered = {}

    for k, v in new_data.items():
        # ── Skip fields that are not scraper-owned ─────────────────────────────
        if k not in ALWAYS_UPDATE and k not in ADD_IF_MISSING:
            continue

        # ── Validate value is meaningful ────────────────────────────────────
        if v is None:
            continue
        if isinstance(v, str) and v == "":
            continue
        if isinstance(v, (list, dict)) and not v:
            continue
        if k == "open_to_work" and v is not True:
            continue  # False is the safe default, don’t overwrite with it
        if k == "connections_count" and (not isinstance(v, int) or v == 0):
            continue
        if k in ("summary", "raw_summary") and isinstance(v, str):
            if "unavailable" in v.lower() or "error" in v.lower():
                continue  # don’t poison the cache with error strings

        # ── Apply tier rule ───────────────────────────────────────────────────
        if k in ALWAYS_UPDATE:
            filtered[k] = v  # fresh data always wins
        else:  # ADD_IF_MISSING
            existing_val = existing.get(k)
            already_has = (
                existing_val is not None
                and existing_val != ""
                and existing_val != []
                and existing_val != {}
            )
            if not already_has:
                filtered[k] = v  # only fill gaps

    return filtered


# ─── Image helpers ────────────────────────────────────────────────────────

def _b64_to_cv2(b64_str: str) -> np.ndarray | None:
    """Decode a base64 JPEG/PNG string to an OpenCV BGR image."""
    try:
        if "," in b64_str:   # strip data URI prefix (data:image/jpeg;base64,...)
            b64_str = b64_str.split(",", 1)[1]
        data = base64.b64decode(b64_str)
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except Exception: 
        return None
