# VR Face Recognition Server

**Real-time facial recognition and profile enrichment system for Meta Quest 3S AR applications**

---

## Overview

This project is a sophisticated backend server designed for augmented reality applications on Meta Quest 3S headsets. It provides real-time face recognition capabilities combined with intelligent profile enrichment through LinkedIn and GitHub data scraping, AI-powered summarization, and vector database storage.

### Key Capabilities

- **Real-time Face Recognition**: Uses InsightFace's buffalo_l model for high-accuracy facial detection and recognition
- **Vector Database Storage**: Leverages Qdrant for efficient similarity search and face embedding storage
- **Profile Enrichment**: Automatically scrapes LinkedIn and GitHub profiles to gather comprehensive professional data
- **AI-Powered Summaries**: Generates professional summaries using Google Gemini AI
- **WebSocket Communication**: Low-latency real-time communication with AR headsets
- **Multi-Strategy Scraping**: Robust LinkedIn scraping with fallback strategies using Apify
- **RESTful API**: Complete REST API for testing and integration
- **Docker Support**: Containerized deployment for easy scaling

---

## Architecture

```
┌─────────────────┐
│  Meta Quest 3S  │
│   (AR Headset)  │
└────────┬────────┘
         │ WebSocket
         │ (Contract A)
         ▼
┌─────────────────────────────────────────────────────────────┐
│                    FastAPI Server                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │  Face Embed  │  │  Qdrant DB   │  │  Crawler     │    │
│  │  (InsightFace)│  │  (Vector DB) │  │  (LinkedIn)  │    │
│  └──────────────┘  └──────────────┘  └──────────────┘    │
│         │                 │                 │              │
│         └─────────────────┴─────────────────┘              │
│                           │                                 │
│                           ▼                                 │
│                  ┌──────────────┐                          │
│                  │ AI Summarizer│                          │
│                  │  (Gemini)    │                          │
│                  └──────────────┘                          │
└─────────────────────────────────────────────────────────────┘
         │
         │ WebSocket
         │ (Contract B)
         ▼
┌─────────────────┐
│  AR Overlay UI  │
│  (Profile Data) │
└─────────────────┘
```

---

## Technology Stack

### Core Framework
- **FastAPI 0.111.0**: Modern, fast web framework for building APIs
- **Uvicorn 0.30.1**: ASGI server for production deployment
- **WebSockets**: Real-time bidirectional communication

### Face Recognition
- **InsightFace 0.7.3**: State-of-the-art face recognition library
- **ONNX Runtime 1.24.1+**: High-performance inference engine
- **OpenCV 4.10.0+**: Image processing and computer vision
- **NumPy 2.0.0+**: Numerical computing

### Vector Database
- **Qdrant Client 1.9.1**: Vector similarity search engine
- **Cosine Similarity**: Distance metric for face matching

### Web Scraping
- **Apify**: LinkedIn profile scraping (primary strategy)
- **Playwright 1.52.0**: Browser automation for fallback scraping
- **BeautifulSoup4 4.12.3**: HTML parsing
- **LinkedIn API 2.2.0**: LinkedIn data extraction

### AI & NLP
- **Google Generative AI 1.14.0**: AI-powered profile summarization
- **Gemini 2.5 Flash**: Large language model for text generation

### HTTP & Networking
- **HTTPX 0.28.1**: Async HTTP client
- **Requests 2.32.3**: HTTP library for API calls

### Testing
- **Pytest 8.2.2**: Testing framework
- **Pytest-Asyncio 0.23.7**: Async test support

---

## Installation

### Prerequisites

- **Python 3.11+**: Download from [python.org](https://www.python.org/downloads/)
- **Visual C++ Build Tools**: Required for InsightFace (Windows)
  - Download from [Microsoft](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
  - Install "Desktop development with C++" workload
- **Git**: For version control

### Setup Steps

1. **Clone the Repository**
   ```bash
   git clone <repository-url>
   cd vr-face-server-v2
   ```

2. **Create Virtual Environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   
   *Note: First run downloads InsightFace models (~500 MB)*

4. **Configure Environment Variables**
   
   Create a `.env` file in the project root:
   ```env
   # Server Configuration
   HOST=0.0.0.0
   PORT=8000
   
   # Qdrant Configuration (Cloud Mode)
   QDRANT_URL=https://your-qdrant-cloud-url
   QDRANT_API_KEY=your-qdrant-api-key
   QDRANT_COLLECTION=university_faces
   
   # Or Local Mode (comment out above)
   QDRANT_LOCAL_PATH=./data/qdrant_storage
   
   # AI & Scraping API Keys
   GEMINI_API_KEY=your-gemini-api-key
   APIFY_API_TOKEN=your-apify-token
   
   # Face Recognition Settings
   INSIGHTFACE_MODEL=buffalo_sc
   CONFIDENCE_THRESHOLD=0.10
   CTX_ID=0
   MAX_IMAGE_SIZE=640
   
   # Crawler Settings
   CRAWL_DUMMY_MODE=False
   CRAWL_TIMEOUT_SECONDS=45
   ```

5. **Install Playwright Browsers** (for scraping fallback)
   ```bash
   playwright install chromium
   ```

---

## Configuration

### Server Settings

| Setting | Default | Description |
|---------|---------|-------------|
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8000` | Server port |
| `CONFIDENCE_THRESHOLD` | `0.10` | Minimum confidence for face match |
| `INSIGHTFACE_MODEL` | `buffalo_sc` | InsightFace model variant |
| `CTX_ID` | `0` | GPU context ID (0=CPU, >0=GPU) |
| `MAX_IMAGE_SIZE` | `640` | Maximum image dimension for processing |

### Database Settings

| Setting | Default | Description |
|---------|---------|-------------|
| `QDRANT_URL` | `""` | Qdrant Cloud URL (empty = local mode) |
| `QDRANT_API_KEY` | `""` | Qdrant Cloud API key |
| `QDRANT_LOCAL_PATH` | `./data/qdrant_storage` | Local storage path |
| `QDRANT_COLLECTION` | `university_faces` | Collection name |

### Crawler Settings

| Setting | Default | Description |
|---------|---------|-------------|
| `CRAWL_DUMMY_MODE` | `False` | Use dummy data instead of real scraping |
| `CRAWL_TIMEOUT_SECONDS` | `45` | Maximum time for scraping operation |
| `GEMINI_API_KEY` | `""` | Google AI API key for summarization |
| `APIFY_API_TOKEN` | `""` | Apify API token for LinkedIn scraping |

---

## Usage

### Starting the Server

```bash
python main.py
```

Expected output:
```
============================================================
Starting VR Face Recognition Server (Mohsin)
  Model          : buffalo_sc
  Threshold      : 0.1
  Crawl mode     : REAL (Internal)
  Redis          : disabled (single-user mode)
============================================================
Loading InsightFace model...
InsightFace model loaded.
Connecting to Qdrant...
Qdrant running in cloud mode — url: 'https://...'
Qdrant collection 'university_faces' already exists — count: 27
Server ready ✓
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### API Documentation

Once the server is running, access the interactive API documentation at:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Web Dashboard**: http://localhost:8000/

---

## API Endpoints

### Health Check

```http
GET /health
```

**Response:**
```json
{
  "status": "ok",
  "model": "buffalo_sc",
  "db_count": 27,
  "crawl_mode": "real"
}
```

### Face Recognition (REST)

```http
POST /match
Content-Type: application/json

{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "timestamp": 1712345678000,
  "image": "<base64-encoded JPG>",
  "bbox": { "x": 120, "y": 80, "w": 160, "h": 200 },
  "skip_crawl": false
}
```

**Response:**
```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "matched": true,
  "confidence": 0.87,
  "name": "Ali Khan",
  "headline": "Software Engineer",
  "university": "ITU Lahore",
  "degree": "BS CS 2025",
  "linkedin_url": "https://linkedin.com/in/ali-khan",
  "github_url": "https://github.com/ali-khan",
  "skills": ["Python", "Machine Learning", "FastAPI"],
  "summary": "Ali is a final-year CS student specializing in AI...",
  "experience": [...],
  "github_repos": [...]
}
```

### Register Person

```http
POST /register
Content-Type: application/json

{
  "name": "Ali Khan",
  "linkedin_url": "https://linkedin.com/in/ali-khan",
  "headline": "Software Engineer",
  "university": "ITU Lahore",
  "degree": "BS CS 2025",
  "github_url": "https://github.com/ali-khan",
  "skills": ["Python", "Machine Learning"],
  "images_b64": ["<base64-image-1>", "<base64-image-2>"]
}
```

### Manual Enrichment

```http
POST /enrich/manual
Content-Type: application/json

{
  "person_id": "uuid-or-name"
}
```

### Direct Profile Scraping

```http
POST /scrape
Content-Type: application/json

{
  "linkedin_url": "https://linkedin.com/in/profile",
  "name": "Test User"
}
```

### View Database

```http
GET /people
```

### Clear Cache

```http
POST /clear_cache/{person_id}
```

---

## WebSocket Protocol

### Connection

```
ws://<server-ip>:8000/ws
```

### Client → Server (Contract A)

```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "timestamp": 1712345678000,
  "image": "<base64-encoded JPG>",
  "bbox": { "x": 120, "y": 80, "w": 160, "h": 200 }
}
```

### Server → Client (Contract B)

**Match Found:**
```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "matched": true,
  "confidence": 0.87,
  "name": "Ali Khan",
  "headline": "Software Engineer",
  "university": "ITU Lahore",
  "degree": "BS CS 2025",
  "linkedin_url": "https://linkedin.com/in/ali-khan",
  "github_url": "https://github.com/ali-khan",
  "skills": ["Python", "Machine Learning", "FastAPI"],
  "summary": "Ali is a final-year CS student...",
  "identity": { ... },
  "academic": { ... },
  "professional": { ... },
  "contact": { ... },
  "meta": {
    "is_stale": false,
    "enrichment_complete": true
  }
}
```

**No Match:**
```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "matched": false,
  "confidence": 0.0
}
```

---

## Docker Deployment

### Build Image

```bash
docker build -t vr-face-server .
```

### Run Container

```bash
docker run -d \
  -p 8000:8000 \
  -e QDRANT_URL=https://your-qdrant-url \
  -e QDRANT_API_KEY=your-api-key \
  -e GEMINI_API_KEY=your-gemini-key \
  -e APIFY_API_TOKEN=your-apify-token \
  vr-face-server
```

### Docker Compose

```yaml
version: '3.8'
services:
  server:
    build: .
    ports:
      - "8000:8000"
    environment:
      - QDRANT_URL=${QDRANT_URL}
      - QDRANT_API_KEY=${QDRANT_API_KEY}
      - GEMINI_API_KEY=${GEMINI_API_KEY}
      - APIFY_API_TOKEN=${APIFY_API_TOKEN}
    restart: unless-stopped
```

---

## Crawler Pipeline

The crawler module (`crawler/`) provides comprehensive profile enrichment:

### Pipeline Stages

1. **LinkedIn Scraping**: Uses Apify as primary strategy with fallbacks
2. **GitHub Discovery**: Extracts GitHub URLs from LinkedIn profiles
3. **GitHub Scraping**: Fetches repositories, languages, and README
4. **Extra Links**: Discovers additional social profiles and websites
5. **AI Summarization**: Generates professional summaries using Gemini

### Integration

```python
from crawler.orchestrator import scrape_and_summarize

profile = scrape_and_summarize("https://linkedin.com/in/profile")
print(profile.summary)
print(profile.github_repos)
```

### Data Model

The crawler returns a `ProfileData` object with:
- Personal info (name, headline, location)
- Professional data (experience, skills, education)
- GitHub data (repos, languages, bio)
- AI-generated summary
- Social links and extra profiles

---

## Testing

### Run Tests

```bash
pytest test_server.py -v
```

### Test Coverage

Tests verify:
- Contract B field completeness
- Request ID echoing
- Confidence threshold enforcement
- No-face detection handling
- WebSocket error handling
- API endpoint functionality

---

## Performance

### Latency Benchmarks

| Hardware | Face Detection | Embedding | Search | Total |
|----------|----------------|-----------|--------|-------|
| CPU Only | 40-60ms | 20-30ms | 5-10ms | 80-150ms |
| NVIDIA GPU | 5-10ms | 3-5ms | 5-10ms | 10-20ms |

### Optimization Tips

1. **GPU Acceleration**: Replace `onnxruntime` with `onnxruntime-gpu` in requirements.txt
2. **Image Resizing**: Configure `MAX_IMAGE_SIZE` to balance accuracy and speed
3. **Batch Processing**: Use WebSocket for multiple concurrent requests
4. **Caching**: Enable Redis for multi-user scenarios

---

## Security Considerations

### API Keys

- Never commit `.env` file to version control
- Use environment variables in production
- Rotate API keys regularly
- Use separate keys for development and production

### Data Privacy

- Face embeddings are stored as vectors, not original images
- LinkedIn data is cached locally in Qdrant
- Implement data retention policies
- Ensure compliance with GDPR/privacy regulations

### Rate Limiting

- Configure appropriate rate limits for scraping
- Respect LinkedIn's terms of service
- Implement exponential backoff for failed requests

---

## Troubleshooting

### Common Issues

**"Microsoft Visual C++ 14.0 is required"**
- Install Visual C++ Build Tools from Microsoft

**Model downloads are slow on first run**
- Normal behavior - InsightFace downloads ~500 MB
- Models are cached in `~/.insightface/`

**Low recognition accuracy**
- Lower `CONFIDENCE_THRESHOLD` in `.env`
- Ensure registration photos have good lighting
- Use multiple registration images (3-5 recommended)

**Port 8000 already in use**
- Change `PORT` in `.env` file
- Or kill the process using port 8000

**LinkedIn scraping fails**
- Verify `APIFY_API_TOKEN` is valid
- Check Apify account credits
- Enable `CRAWL_DUMMY_MODE` for testing

**Qdrant connection errors**
- Verify `QDRANT_URL` and `QDRANT_API_KEY`
- Check network connectivity
- Ensure Qdrant collection exists

---

## Project Structure

```
vr-face-server-v2/
├── server.py                 # Main FastAPI application
├── database.py               # Qdrant vector database wrapper
├── embedder.py               # InsightFace face recognition
├── crawl_client.py           # Crawler interface and client
├── server_config.py          # Configuration management
├── main.py                   # Server entry point
├── requirements.txt          # Python dependencies
├── Dockerfile                # Docker configuration
├── .gitignore               # Git ignore rules
├── crawler/                 # Profile enrichment module
│   ├── orchestrator.py      # Main scraping pipeline
│   ├── models.py            # Pydantic data models
│   ├── scrapers/            # Scraping strategies
│   │   ├── linkedin_apify.py
│   │   ├── github_scraper.py
│   │   └── extras_scraper.py
│   ├── ai/                  # AI summarization
│   │   └── summarizer.py
│   └── config/              # Crawler configuration
│       └── settings.py
├── data/                    # Local data storage
│   └── qdrant_storage/      # Qdrant local DB
└── scans/                   # Scan result JSONs
```

---

## Contributing

### Development Workflow

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Code Style

- Follow PEP 8 guidelines
- Use type hints where appropriate
- Write docstrings for functions and classes
- Keep functions focused and modular

### Testing

- Write tests for new features
- Ensure all tests pass before PR
- Maintain test coverage above 80%

---

## License

This project is part of a university AR face recognition system. Contact the project maintainers for licensing information.

---

## Team

This project is developed as part of a collaborative university project:
- **Mohsin**: Backend server and face recognition
- **Shamil**: Vector database management
- **Fraz**: Profile scraping and enrichment
- **Ahmad**: Meta Quest 3S AR application

---

## Support

For issues, questions, or contributions:
- Open an issue on GitHub
- Contact the development team
- Check the troubleshooting section above

---

## Roadmap

### Upcoming Features

- [ ] Multi-face detection support
- [ ] Redis caching for multi-user scenarios
- [ ] Additional scraping strategies
- [ ] Enhanced AI summarization
- [ ] Real-time analytics dashboard
- [ ] Mobile API support
- [ ] Advanced anti-spoofing measures

### Version History

- **v2.0.0**: Current version with Qdrant Cloud integration
- **v1.0.0**: Initial release with local Qdrant

---

**Built for the future of augmented reality**
