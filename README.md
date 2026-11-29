# Agentic Sourcing & RFQ Analysis Co-Pilot

An enterprise decision synthesis microservice combining deterministic Multi-Criteria Decision Analysis (MCDA) with vector-grounded LLM compliance reasoning to evaluate multi-vendor Request for Quote (RFQ) proposals.

## Architecture & Pipeline

1. **Vector Knowledge Base (`vector_store.py`)**: Indexes Master Service Agreement (MSA) and SLA baseline policies into a persistent **ChromaDB** collection using dense semantic embeddings (`all-MiniLM-L6-v2`).
2. **Quantitative MCDA Scoring Engine (`scoring_engine.py`)**: Uses **Pandas** and **NumPy** to perform Min-Max feature inversion and normalization across unit price, delivery lead time, warranty duration, and uptime SLAs to compute composite value and operational risk scores.
3. **Structured LLM Synthesis Agent (`llm_agent.py`)**: Grounded via **LangChain** and **Groq** (`temperature=0.0` greedy decoding) with strict **Pydantic** schema validation to detect clause breaches and produce deterministic trade-off briefs.
4. **Decision Synthesis REST API (`main.py`)**: Exposes a **FastAPI** endpoint (`POST /api/v1/analyze-rfq`) with interactive Swagger/OpenAPI documentation.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Add your Groq API key to .env
echo "GROQ_API_KEY=your_api_key_here" > .env

# Seed vector store and launch API
python vector_store.py
python main.py
