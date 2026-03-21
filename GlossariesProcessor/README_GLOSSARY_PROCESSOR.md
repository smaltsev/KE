# Glossary Processing Script

Extracts translation pairs from various file formats (DOCX, XLSX, RTF) and creates a JSON dictionary for your translation service.

## Features

- ✅ Supports XLSX, RTF, and DOCX files
- 🤖 Uses local Ollama for intelligent structure detection
- 💾 Regular progress updates (JSON file updated continuously)
- 📊 Processes ~100k entries with progress tracking
- 🔄 Handles different page structures automatically

## Prerequisites

1. **Python 3.13** (or 3.10+)
2. **Ollama** - Local LLM service
   - Install: https://ollama.ai/download
   - Start service: `ollama serve`
   - Pull a model: `ollama pull llama3.2`

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

conda activate att1
```

## Usage

### Basic Usage
```bash
python process_glossaries.py
```

### Advanced Options
```bash
# Specify custom folder and output
python process_glossaries.py --folder glossaries --output my_dictionary.json

# Use different Ollama model
python process_glossaries.py --model llama3.2

# Custom Ollama URL
python process_glossaries.py --ollama-url http://localhost:11434
```

## How It Works

1. **Scans files** in the glossaries folder
2. **Analyzes structure** using Ollama to understand page format
3. **Extracts pairs** - translation pairs and abbreviation explanations
4. **Updates JSON** regularly so you can track progress
5. **Outputs** `translation_dictionary.json` in format:
   ```json
   [
     {"source": "something", "translation": "что-то"},
     {"source": "API", "translation": "Application Programming Interface"},
     ...
   ]
   ```

## Progress Tracking

The script updates `translation_dictionary.json` regularly:
- After every 100 entries for RTF files
- After each chunk for XLSX files (every ~1000 rows)
- After each chunk for DOCX files

Watch the console output for real-time progress:
```
✓ Progress saved: 1250 entries
✓ Progress saved: 2500 entries
...
```

## Troubleshooting

### Ollama not connecting
```bash
# Start Ollama service
ollama serve

# In another terminal, verify it's running
ollama list
```

### Missing dependencies
```bash
pip install --upgrade -r requirements.txt
```

### Large files taking too long
- The script processes in chunks automatically
- Check console for progress updates
- JSON file is saved incrementally

## Output Format

```json
[
  {
    "source": "application",
    "translation": "приложение"
  },
  {
    "source": "API",
    "translation": "программный интерфейс приложения"
  }
]
```

## Performance

- Processes ~100k entries
- Updates JSON every few minutes
- Uses chunking to handle large files
- Memory efficient with streaming processing
