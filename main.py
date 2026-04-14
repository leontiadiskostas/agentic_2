import os
import time
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types

# 1. Initialize the API Interface
app = FastAPI(title="Competitor Intel Agent API")

# Allow your website frontend to communicate with this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, replace "*" with your website's URL
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is missing!")

client = genai.Client(api_key=GEMINI_API_KEY)

# 2. Define Your Custom Tools (The Agent's Data Scraper)
def scrape_website(url: str) -> str:
    """Scrapes the text content of a given URL. Use this to read competitor product pages."""
    try:
        print(f"Agent is calling tool: scrape_website with URL: {url}")
        # We use the free Jina AI reader to turn any website into clean Markdown
        response = requests.get(f"https://r.jina.ai/{url}")
        response.raise_for_status()
        # Return only the first 10,000 characters to save context window space
        return response.text[:10000] 
    except Exception as e:
        return f"Tool Error - Failed to scrape website: {str(e)}"

# 3. Architect the Agent Logic (The "Brain")
def execute_agent(user_prompt: str) -> str:
    """Passes the user prompt and available tools to Gemini with retry logic."""
    
    system_prompt = (
        "You are an autonomous competitive intelligence agent for an e-commerce company. "
        "You have access to the 'scrape_website' tool. "
        "When the user provides a competitor's URL, you MUST use the tool to read the page. "
        "Extract the product name, price, and key features. "
        "Then, formulate a brief strategy on how our company should price or position our competing product. "
        "Output your final findings clearly and concisely."
    )

    max_retries = 3
    base_delay = 2

    for attempt in range(max_retries):
        try:
            # The Gemini SDK handles the tool execution loop automatically
            response = client.models.generate_content(
                model='gemini-1.5-flash',
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    tools=[scrape_website],
                    temperature=0.1, # Low temperature for factual data extraction
                    system_instruction=system_prompt
                )
            )
            return response.text
            
        except Exception as e:
            error_message = str(e)
            if "503" in error_message or "429" in error_message:
                if attempt < max_retries - 1:
                    sleep_time = base_delay * (2 ** attempt)
                    print(f"API overloaded. Retrying in {sleep_time} seconds...")
                    time.sleep(sleep_time)
                    continue
            raise Exception(f"Agent execution failed: {error_message}")

# 4. Define the API Endpoints (The "Mouth")
class TaskRequest(BaseModel):
    prompt: str

@app.post("/api/run-agent")
async def run_agent_endpoint(request: TaskRequest):
    """The endpoint your website will call to trigger the agent."""
    try:
        final_answer = execute_agent(request.prompt)
        return {
            "status": "success",
            "agent_response": final_answer
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))