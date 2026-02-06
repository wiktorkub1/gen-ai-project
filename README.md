# RAG Chatbot - Final Project

## Project Description

A chatbot based on the **Retrieval Augmented Generation (RAG)** technique using **LangGraph** to manage conversation flow. The project searches a document database and generates answers while citing sources.

## Requirements

- Python 3.10+
- OpenAI API key (or another LLM provider)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/TWOJ_USERNAME/rag-chatbot.git
cd rag-chatbot
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure environment variables:
```bash
cp .env.example .env
# Edit .env and add your API key
```

5. Download the data (see "Dataset" section)

## Dataset

The project uses OWASP Top 10 documentation — a collection describing the most common web application security vulnerabilities.

### Automatic download:
```bash
python src/download_data.py
```

## Running

### Interactive mode (chatbot):
```bash
python src/main.py
```

### Evaluation mode:
```bash
python src/main.py --evaluate
```

### Analysis notebook:
```bash
jupyter notebook notebooks/
```
