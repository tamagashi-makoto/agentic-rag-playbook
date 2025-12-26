# Agentic RAG Playbook

**Production-ready Agentic RAG demonstration** that goes beyond simple retrieval-augmented generation. This system automatically handles ambiguous and complex user queries through intelligent planning, iterative retrieval, verification, and structured response generation.

![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![License MIT](https://img.shields.io/badge/license-MIT-green.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-009688.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B.svg)

---

## 🎯 What is Agentic RAG?

Traditional RAG systems simply retrieve relevant documents and generate a response. **Agentic RAG** takes this further by:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           TRADITIONAL RAG                                    │
│  User Query → Retrieve Documents → Generate Response → Done                  │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│                            AGENTIC RAG                                       │
│                                                                              │
│  User Query                                                                  │
│      ↓                                                                       │
│  ┌─────────┐     ┌──────────┐     ┌───────────┐     ┌─────────┐            │
│  │  PLAN   │────▶│ RETRIEVE │────▶│ SYNTHESIZE│────▶│ VERIFY  │            │
│  │         │     │          │     │           │     │         │            │
│  │• Decompose   │• Multi-query  │• Summarize │    │• Check   │            │
│  │  query      │• Score filter │• Citations │    │  evidence│            │
│  │• Clarify    │• MMR diverse  │           │    │• Detect  │            │
│  │  ambiguity  │              │           │    │  gaps    │            │
│  └─────────┘     └──────────┘     └───────────┘     └────┬────┘            │
│       ↑                                                   │                 │
│       │              ┌──────────────────────┐            │                 │
│       └──────────────│  Need more info?     │◀───────────┘                 │
│                      │  Contradiction?       │                              │
│                      │  Hallucination risk?  │                              │
│                      └──────────────────────┘                              │
│                                ↓ No                                         │
│                          ┌─────────┐                                        │
│                          │  FINAL  │                                        │
│                          │         │                                        │
│                          │• Structured response                             │
│                          │• Citations included                              │
│                          │• Next actions suggested                          │
│                          └─────────┘                                        │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Key Differences

| Aspect | Traditional RAG | Agentic RAG |
|--------|-----------------|-------------|
| Query Handling | Single-shot retrieval | Iterative, multi-query |
| Ambiguity | Ignores or guesses | Asks clarifying questions |
| Complex Questions | Single retrieval | Decomposes into sub-queries |
| Verification | None | Checks for evidence gaps, contradictions |
| Response | Raw generation | Structured with citations |
| Observability | Minimal | Full trace of each step |

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                         Streamlit UI                              │
│                    (Chat + Trace Viewer)                          │
└─────────────────────────────┬────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                         FastAPI Server                            │
│                   /query  /runs  /ingest                          │
└─────────────────────────────┬────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                       Agent State Machine                         │
│  ┌────────┐  ┌──────────┐  ┌────────┐  ┌────────┐  ┌───────┐    │
│  │ Planner│→│ Retriever│→│Composer│→│Verifier│→│ Final │    │
│  └────────┘  └──────────┘  └────────┘  └────────┘  └───────┘    │
│                     ↑_________|                                   │
└─────────────────────────────┬────────────────────────────────────┘
                              │
          ┌───────────────────┼───────────────────┐
          ▼                   ▼                   ▼
   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
   │    Tools    │    │  Vector DB  │    │ LLM Service │
   │             │    │             │    │             │
   │ • retrieve  │    │ • FAISS     │    │ • Stub      │
   │ • summarize │    │ • Chroma    │    │ • OpenAI    │
   │ • judge     │    │             │    │ • Gemini    │
   └─────────────┘    └─────────────┘    │ • Anthropic │
                                         └─────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- (Optional) Docker & Docker Compose

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/agentic-rag-playbook.git
cd agentic-rag-playbook

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
make install
# Or with all LLM providers
make install-all
```

### Configuration

```bash
# Copy example environment file
cp .env.example .env

# Edit .env to configure:
# - LLM_PROVIDER: stub (default), openai, gemini, anthropic
# - VECTOR_DB_TYPE: faiss (default), chroma
# - Other settings as needed
```

### Ingest Sample Documents

```bash
make ingest
```

### Run the Application

```bash
# Run with Stub LLM (no API keys required)
make run-stub

# This starts:
# - FastAPI server at http://localhost:8000
# - Streamlit UI at http://localhost:8501
```

### Try It Out

1. Open http://localhost:8501 in your browser
2. Ask a question like: "How should I improve the system's security?"
3. Watch the agent:
   - Plan the query decomposition
   - Retrieve relevant documents
   - Verify the evidence
   - Generate a structured response with citations

---

## 📁 Project Structure

```
agentic-rag-playbook/
├── app/
│   ├── main.py                 # FastAPI entry point
│   ├── common/                 # Shared utilities
│   │   ├── config.py           # Configuration management
│   │   ├── logging_config.py   # Structured logging
│   │   └── types.py            # Type definitions
│   ├── rag/                    # RAG components
│   │   ├── ingest.py           # Document ingestion
│   │   ├── chunker.py          # Text chunking
│   │   ├── embeddings.py       # Embedding service
│   │   ├── vectordb.py         # Vector DB interface
│   │   ├── retriever.py        # Search logic
│   │   └── citations.py        # Citation formatting
│   ├── llm/                    # LLM providers
│   │   ├── base.py             # Abstract base class
│   │   ├── stub.py             # Local testing LLM
│   │   ├── openai_llm.py       # OpenAI integration
│   │   ├── gemini_llm.py       # Google Gemini
│   │   └── anthropic_llm.py    # Anthropic Claude
│   ├── agent/                  # Agentic components
│   │   ├── state.py            # State definitions
│   │   ├── state_machine.py    # State machine logic
│   │   ├── planner.py          # Query planning
│   │   ├── retriever_agent.py  # Retrieval agent
│   │   ├── verifier.py         # Response verification
│   │   ├── composer.py         # Response composition
│   │   ├── tools.py            # Agent tools
│   │   └── policies.py         # Safety policies
│   ├── security/               # Security features
│   │   ├── guards.py           # Prompt injection defense
│   │   └── sanitizer.py        # Input sanitization
│   ├── eval/                   # Evaluation
│   │   ├── metrics.py          # Standard metrics
│   │   ├── faithfulness.py     # Faithfulness scoring
│   │   └── agentic_metrics.py  # Agentic-specific metrics
│   ├── api/                    # API layer
│   │   ├── routes.py           # API endpoints
│   │   ├── schemas.py          # Request/response schemas
│   │   └── middleware.py       # API middleware
│   └── ui/
│       └── streamlit_app.py    # Streamlit interface
├── data/
│   ├── sample_docs/            # Sample documents
│   └── demo_scenarios.json     # Demo scenarios
├── runs/                       # Execution traces
├── tests/                      # Test suite
├── Makefile
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

---

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `LLM_PROVIDER` | LLM provider: stub, openai, gemini, anthropic | `stub` |
| `VECTOR_DB_TYPE` | Vector database: faiss, chroma | `faiss` |
| `EMBEDDING_MODEL` | Sentence-transformers model | `all-MiniLM-L6-v2` |
| `RETRIEVAL_TOP_K` | Number of results to retrieve | `5` |
| `AGENT_MAX_LOOPS` | Maximum agent iterations | `3` |
| `CHUNK_SIZE` | Text chunk size | `1000` |
| `CHUNK_OVERLAP` | Chunk overlap | `200` |

See [.env.example](.env.example) for all options.

---

## 📊 Evaluation Metrics

### Standard Metrics
- **Loop Count**: Number of agent iterations
- **Clarification Count**: Times the agent asked for clarification
- **Citation Count**: Number of citations in response
- **Faithfulness Score**: How well the response is grounded in sources

### Agentic Metrics
- **Decomposition Quality**: Sub-query count and redundancy
- **Retrieval Efficiency**: Search count and average top-k
- **Verification Trigger Rate**: How often verification triggers re-retrieval
- **Citation Density**: Citations per response character

Results are saved to `runs/<timestamp>/` as JSON and Markdown.

---

## 🔒 Security Features

1. **Prompt Injection Defense**: Detects and blocks injection attempts in retrieved content
2. **Tool Allowlist**: Only approved tools can be executed
3. **Loop Limit**: Prevents infinite agent loops (default: 3)
4. **Input Sanitization**: Size limits and dangerous pattern filtering
5. **Sensitive Data Masking**: Masks secrets in trace logs

---

## 🧪 Testing

```bash
# Run all tests
make test

# Run with coverage
make test-cov

# Run specific test file
pytest tests/test_agent.py -v
```

### Key Test Cases
- Loop limit enforcement
- Citations always present in responses
- Trace files saved correctly
- Prompt injection blocked

---

## 🐳 Docker

```bash
# Build and run with Docker Compose
make docker-run

# Or manually
docker build -t agentic-rag-playbook .
docker run -p 8000:8000 -p 8501:8501 agentic-rag-playbook
```

---

## 🔌 Extending

### Adding a New LLM Provider

1. Create `app/llm/your_provider.py`:
```python
from app.llm.base import BaseLLM

class YourLLM(BaseLLM):
    async def generate(self, prompt: str, **kwargs) -> str:
        # Your implementation
        pass
```

2. Register in `app/llm/__init__.py`

### Adding a New Vector Database

1. Implement the `VectorDBInterface` in `app/rag/vectordb.py`
2. Add configuration in `.env.example`

### Adding Custom Tools

1. Add tool in `app/agent/tools.py`:
```python
@tool
def your_tool(param: str) -> str:
    """Tool description"""
    return result
```

2. Add to allowlist in `app/security/guards.py`

---

## 📝 Demo Scenarios

The `data/demo_scenarios.json` includes three scenarios:

1. **Ambiguous Query**: Requires clarifying questions
2. **Multi-aspect Query**: Requires decomposition
3. **Contradictory Information**: Requires verification

---

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

## 🤝 Contributing

Contributions welcome! Please read our contributing guidelines and submit PRs.

---

## 📚 References

- [Retrieval-Augmented Generation (RAG)](https://arxiv.org/abs/2005.11401)
- [Self-RAG: Learning to Retrieve, Generate, and Critique](https://arxiv.org/abs/2310.11511)
- [Corrective RAG](https://arxiv.org/abs/2401.15884)