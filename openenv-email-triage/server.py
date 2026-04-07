from fastapi import FastAPI, HTTPException
import uvicorn
from environment import EmailTriageEnv, Action
from typing import Dict, Any

app = FastAPI(title="Email Triage OpenEnv")
env = EmailTriageEnv()

@app.get("/")
def read_root():
    return {"message": "Email Triage OpenEnv is running. Try /docs for API endpoints."}

@app.post("/reset/{task_id}")
def reset(task_id: str):
    try:
        obs = env.reset(task_id)
        return obs.model_dump()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/step")
def step(action: Action):
    try:
        obs, reward, done, info = env.step(action)
        return {
            "observation": obs.model_dump(),
            "reward": reward.model_dump(),
            "done": done,
            "info": info
        }
    except Exception as e:
         raise HTTPException(status_code=400, detail=str(e))

@app.get("/state")
def state():
    return env.state()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
