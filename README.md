# OpenEnv: Email Triage

A complete, real-world OpenEnv environment simulating an email triage task. The AI agent assumes the role of an email triage assistant and must categorize, reply to, or forward incoming emails based on a given knowledge base and set of internal contacts.

## Tasks & Difficulty

The environment provides 3 built-in tasks with automated deterministic graders scaling from easy to hard:

1. **Easy**: Categorize a clear customer support email into the correct category (e.g., 'refund', 'technical_support').
2. **Medium**: Draft a polite response to a user complaint using information provided in the knowledge base guarantees and policies.
3. **Hard**: Triage an advanced chain/compound email, extract multiple actionable items, and forward them to the correct internal departments/emails.

## Observation Space

At each step, the environment returns an observation with the following structure:
```json
{
  "inbox": [
    {
       "id": "e1",
       "sender": "user@example.com",
       "subject": "Email Subject",
       "body": "Email body content"
    }
  ],
  "knowledge_base": "Instructions and guidelines for the agent to follow.",
  "internal_contacts": {
    "role": "email@domain.com"
  },
  "feedback": "Feedback from the previous action."
}
```

## Action Space

The agent should output its actions with the following dictionary structure (enforced by Pydantic schema in the environment):
```json
{
  "action_type": "categorize | reply | forward | done | noop",
  "email_id": "e1",
  "category": "technical_support", 
  "content": "Drafted reply or instructions to forward context",
  "forward_to": ["sysadmin@internal.com"]
}
```

## Setup Instructions

1. **Install requirements:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run baseline script:**
   ```bash
   # Make sure OPENAI_API_KEY is exported if you want to use the real API
   # Otherwise, a mock client is supplied to produce base runs.
   export OPENAI_API_KEY="your-key-here"
   python baseline.py
   ```

3. **Deploy to Hugging Face Spaces:**
   The repository includes a `Dockerfile` set up to run via `uvicorn` on port 7860.
   Deploy this repository as a Docker Hugging Face Space. Once running, you can hit the `/reset/{task_id}`, `/step`, and `/state` API endpoints to interact with the environment remotely.

## Baseline

The built-in `baseline.py` script walks through all three tasks and returns the environment completion outputs. When utilizing the mock or real `gpt-4o`, typical baseline scores are 1.0 (Full Pass) across all Easy, Medium, and Hard task evaluations.
