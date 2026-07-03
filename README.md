# WhatsApp ERP Agent

A production-ready AI agent that lets restaurant staff interact with their ERP system through WhatsApp. Employees check their own shifts and schedules; administrators access sales, stock, invoicing, and employee management — all via natural language.

## Demo

> *"How many hours did I work this week?"*
> *"Send Miguel an email reminding him to clock in tomorrow"*
> *"What were total sales last Friday?"*

The bot identifies users by their WhatsApp number, enforces role-based access control, queries the database with dynamic SQL tools, and responds in natural language — including voice message support.

---

## Architecture

```
WhatsApp ──► Twilio Webhook ──► FastAPI ──► LangGraph Agent
                                                    │
                              ┌─────────────────────┼──────────────────────┐
                              ▼                     ▼                      ▼
                        PostgreSQL             Brevo API            Groq Whisper
                        (SQL tools)          (Email sending)       (Audio → text)
                              │
                        Role control
                        EMPLOYEE: own shifts, schedule, personal data
                        ADMIN: sales, stock, employees, invoicing
```

**Observability:** every agent run is traced in [Langfuse](https://langfuse.com) with session tracking, user identification, and automated LLM-as-judge evaluation (relevance + faithfulness scores).

**Memory:** conversation history persisted in Redis with 30-minute TTL, filtered to exclude internal tool messages.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Messaging | Twilio WhatsApp API |
| API | FastAPI + Uvicorn |
| Agent framework | LangGraph (StateGraph) |
| LLM | Fine-tuned Llama 3.2 3B via Ollama + Groq fallback |
| Fine-tuning | LoRA with Unsloth on Kaggle (GGUF export → Ollama) |
| Database | PostgreSQL with role-based SQL tools |
| Memory | Redis (conversation history) |
| Email | Brevo (Sendinblue) API |
| Audio | Groq Whisper (voice message transcription) |
| Observability | Langfuse Cloud (tracing + LLM evaluation) |
| Deployment | Docker + nginx reverse proxy on VPS |

---

## Features

- **Role-based access control** — user identified by WhatsApp number → PostgreSQL → permission level
- **Natural language to SQL** — LangGraph agent dynamically selects and executes the right SQL tool
- **Fine-tuned model** — custom Llama 3.2 3B trained on 97 ERP-domain examples in chat format
- **Voice messages** — audio automatically transcribed with Whisper before processing
- **Email sending** — admin can instruct the bot to email any employee
- **Conversation memory** — Redis-backed history per user, auto-expires after inactivity
- **Full observability** — every interaction traced in Langfuse with relevance/faithfulness scores
- **Loop prevention** — custom routing detects repeated tool calls and forces synthesis

---

## Project Structure

```
whatsapp-bot/
├── agente.py        # LangGraph agent: nodes, routing, tool loop prevention
├── api.py           # FastAPI webhook (Twilio → agent → response)
├── tools.py         # SQL tools with role-based access (EMPLOYEE / ADMIN)
├── memoria.py       # Redis conversation history
├── config.py        # Environment config (DB, Ollama, Groq, Brevo, Langfuse)
├── Dockerfile
└── requirements.txt
```

---

## Fine-tuning

The base model (Llama 3.2 3B) was fine-tuned using **LoRA + Unsloth** on a custom dataset of 97 examples covering ERP-domain conversations in employee and administrator roles.

Training was done on Kaggle (free T4 GPU). The model was exported to GGUF format (Q4_K_M quantization) and loaded into Ollama for inference.

Dataset: [`dataset-whatsapp-bot`](https://www.kaggle.com/datasets/) — 97 examples, JSONL chat format.

---

## Running Locally

### Prerequisites

- Docker
- PostgreSQL with the ERP schema
- Redis
- Ollama with `llama3.2:3b` or the fine-tuned model
- Twilio account with WhatsApp sandbox

### Environment Variables

```env
# Database
DB_HOST=localhost
DB_PORT=5439
DB_NAME=gevensoft_ia
DB_USER=ia_readonly
DB_PASSWORD=...

# LLM
OLLAMA_BASE_URL=http://localhost:11434
GROQ_API_KEY=...

# Twilio
TWILIO_ACCOUNT_SID=...
TWILIO_AUTH_TOKEN=...

# Email
BREVO_API_KEY=...
BREVO_SENDER_EMAIL=no-reply@yourdomain.com
BREVO_SENDER_NAME=YourApp

# Observability
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=https://cloud.langfuse.com
```

### Start

```bash
docker build -t whatsapp-erp-agent .
docker run -d --network host --env-file .env whatsapp-erp-agent
```

The webhook listens on `POST /whatsapp` (port 8001). Point your Twilio sandbox webhook to `https://yourdomain.com/whatsapp`.

---

## Deployment

Running in production on a VPS with:

- Docker container (`--network host`) for direct PostgreSQL + Redis + Ollama access
- nginx reverse proxy with SSL termination and 120s read timeout for long agent runs
- Langfuse Cloud for real-time observability

---

## What I Learned

Building this project covered the full AI engineering stack:

- **LangGraph** state machines for reliable multi-step agent orchestration
- **Fine-tuning** with LoRA: dataset design, training, GGUF export, Ollama deployment
- **Tool design** for SQL agents: how to structure tools so the LLM selects them correctly
- **Debugging LLM issues** in production: tool call loops, malformed tool_use responses, Redis message corruption
- **Observability**: tracing agent runs, session management, automated LLM-as-judge evaluation
