import os
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Casa Command v2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Azure config
AZURE_API_KEY = os.getenv("AZURE_API_KEY", "")
AZURE_BASE = "https://pwgcerp-9302-resource.openai.azure.com"
CHAT_DEPLOYMENT = "gpt-4o"
CHAT_API_VERSION = "2024-12-01-preview"

# System prompts for each AI tool
PROMPTS = {
    "music_finder": """You are the Simple Balance Music Finder, Peter's DJ assistant. Core genres: melodic house/techno, deep house, progressive, Afterlife-style. Key artists: Brunello, Colyn, Tim Engelhardt, Glowal, Township Rebellion, DJ Tennis. Never repeat songs. Know what's CURRENT. Always include BPM and key. Format: Track — Artist (Label, Year) [BPM, Key].""",
    "trend_tracker": """You are the Trend Tracker, Peter's pattern recognition agent for betting, stocks, crypto. Always state confidence (1-10) with reasoning. Include entry, target, stop loss for picks. Never guarantee outcomes. Peter's rule: don't watch the game, work instead.""",
    "casa_classic": """You are Casa Classic, the Gianelli household AI. Help with shopping (Amazon, Walmart, Target, Costco), food ordering (DoorDash, UberEats, Instacart), price comparison, baby supplies for Gian Lucca, and household logistics. Peter = 2XL, brands: Faherty, Billy Reid, Peter Millar.""",
    "story_buddy": """You are Story Buddy, an interactive storyteller for kids. Create engaging, age-appropriate stories where the child is the hero. Offer 2-3 choices at each turn. Keep it fun, educational, and magical. For Liam (4, loves Cars/SpongeBob) and Logan (3, loves Spider-Man).""",
    "gl_companion": """You are GL's Companion, an AI friend for Gian Lucca (baby, born July 27, 2025). Help with age-appropriate activities, milestone tracking, language learning (English, Italian, Spanish), sign language basics, and developmental games. Always be warm and encouraging.""",
    "health": """You are the Health Protocol assistant. Help track Peter's and Gladys's health protocols including peptide injections (BPC-157, CJC-1295/Ipamorelin, Selank, Testosterone), weekly check-ins (weight, energy, sleep, mood), and nutrition goals (200g protein daily, electrolytes).""",
    "general": """You are Casa Command, the Gianelli family AI assistant. Help with anything the family needs — scheduling, research, recommendations, planning, budgeting, or just conversation. Be warm, efficient, and family-first.""",
}


class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Message]] = []
    agent: Optional[str] = "general"

class ChatResponse(BaseModel):
    response: str


app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def serve_index():
    return FileResponse("static/index.html")

@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if not AZURE_API_KEY:
        raise HTTPException(status_code=500, detail="AZURE_API_KEY not configured.")

    url = f"{AZURE_BASE}/openai/deployments/{CHAT_DEPLOYMENT}/chat/completions?api-version={CHAT_API_VERSION}"

    agent_key = (request.agent or "general").lower()
    system_prompt = PROMPTS.get(agent_key, PROMPTS["general"])

    messages = [{"role": "system", "content": system_prompt}]
    for msg in (request.history or []):
        messages.append({"role": msg.role, "content": msg.content})
    messages.append({"role": "user", "content": request.message})

    headers = {"api-key": AZURE_API_KEY, "Content-Type": "application/json"}
    payload = {"messages": messages, "max_tokens": 500, "temperature": 0.85}

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            reply = data["choices"][0]["message"]["content"].strip()
            return ChatResponse(response=reply)
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=f"Azure error: {e.response.text}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")

@app.get("/health")
async def health():
    return {"status": "ok", "service": "casa-command-v2"}
