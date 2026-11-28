# KontextLoop

> A context-driven synthesis engine and terminal runtime for accelerated immersive learning.

<p align="center">
  <img src="assets/demo.gif" alt="KontextLoop Demo" width="580" />
</p>

KontextLoop (`kloop`) is an offline Python terminal application designed for contextual German language acquisition. Instead of dry flashcards or static textbook tropes, KontextLoop pairs a local LLM runtime (via Ollama) with a Rich terminal interface to immerse learners in **authentic, spoken real-life 2-person dialogues** across dynamically chosen real-life domains with **interactive CEFR level switching, target-word synonym progression, and domain-specific context vocabulary**.

---

## Highlights

- **Dynamic LLM Real-Life Spoken Domains:**
  - Zero static or hardcoded domain limits — for every word in your [`vocab.txt`](file:///home/tmdt-user/tanvir/kontextloop/vocab.txt), the LLM dynamically selects a fresh, vivid real-life spoken domain where that word is naturally used (backed by an anti-repetition session memory list).
  - Dialogues are engineered for **authentic spoken German** featuring natural modal particles (*halt, eben, mal, eigentlich, ja, doch*) and oral cadence rather than stiff written prose.
- **Target-Word Synonym Progression & Spoken Domain Context Vocab (A1 $\rightarrow$ C1):**
  - For your picked target word, discover **both** its level-calibrated synonyms **and** 3–4 bonus spoken expressions belonging to that domain (`Context Vocab`), complete with English meanings.
  - Both the target word's synonyms and the domain context vocabulary adapt dynamically when you switch CEFR levels!
- **Interactive In-Session Level Switching:**
  - Dynamic navigation prompt:
    ```text
    [Enter] next word  [1] A1  [2] B1  [3] B2  [4] C1  [q] quit
    ```
  - Seamlessly adapt the current scene and characters to a higher or lower synonym and domain-vocab register with a single keypress!
- **Triple Visual Highlighting:**
  - **Bold Yellow**: Your target word (from `vocab.txt`) and its inflected forms.
  - **Bold Cyan**: Level-adapted synonyms of your target word.
  - **Bold Bright Green**: Bonus spoken vocabulary belonging to the picked domain.
  - Distinct speaker badges and complete English translations rendered in **dim/gray** below the German conversation.
- **Embedded Lifecycle Management:**
  - **Auto-Serve:** Automatically launches `ollama serve` in the background if the service is not currently running.
  - **Zero RAM Leak:** Immediately unloads the model from memory upon session exit (`keep_alive: 0`) to free 100% of RAM/VRAM.
- **Smart Grammar Ingestion:** Automatically recognizes articles (`der`, `die`, `das`) for noun capitalization, infinitive verbs (`zu`), and flexible delimiters (`-`, `=`, `;`).
- **Fully Offline:** Runs locally via Ollama (`llama3.1:8b` by default, or `qwen2.5:3b`). Zero cloud API keys or external services required.

---

## Quick Start

### 1. Requirements

- Python `>=3.11`
- [uv](https://github.com/astral-sh/uv)
- [Ollama](https://ollama.com/)

### 2. Pull a Model

Pull your preferred model (one-time download):

```bash
# Recommended default model (best German nuance & coherence)
ollama pull llama3.1:8b

# Or lightweight model (for machines with <4 GB RAM)
ollama pull qwen2.5:3b
```

*(Note: You do not need to manually run `ollama serve` — `kloop` starts it automatically if needed!)*

### 3. Ingest Vocabulary (Ships with 3,000+ Goethe-Institut Words)

`kontextloop` ships with a comprehensive starter vocabulary base in [`vocab.txt`](vocab.txt) containing **3,050+ official Goethe-Institut A1, A2, and B1 German words** (sourced from [goethe-institute-wordlist](https://github.com/ilkermeliksitki/goethe-institute-wordlist)). You can enrich, replace, or add custom `.txt` files using flexible delimiters (`-`, `=`, `;`):

```text
abfahren = We leave at twelve o'clock.
die Abfahrt = Before departure, I'll call.
das Abenteuer = Our vacation was a great adventure.
```

Import the starter base (or any custom file) into storage:

```bash
UV_PROJECT_ENVIRONMENT=/tmp/kontextloop-venv uv run kloop add vocab.txt
```

### 4. Run an Interactive Learning Session

```bash
# Start a default session (10 words with llama3.1:8b at B1 level)
UV_PROJECT_ENVIRONMENT=/tmp/kontextloop-venv uv run kloop session

# Start directly at a specific initial level (A1, B1, B2, C1)
UV_PROJECT_ENVIRONMENT=/tmp/kontextloop-venv uv run kloop session --level B2
```

During the session:
- Press **`Enter`** to advance to the next word scenario.
- Press **`1`** for **A1**, **`2`** for **B1**, **`3`** for **B2**, or **`4`** for **C1** to adapt the current scene's synonyms and domain context vocabulary!
- Press **`q`** to quit anytime and view your session summary.

---

## CLI Reference

| Command | Description |
|---|---|
| `uv run kloop add <file.txt>` | Ingest German–English vocabulary pairs from a file |
| `uv run kloop session [--words N] [--level LEVEL] [--model MODEL]` | Start an interactive contextual learning session with instant level switching |
| `uv run kloop list` | Display all stored vocabulary in a formatted Rich table |
| `uv run kloop reset` | Clear all stored vocabulary from storage |

---

## Architecture & Layout

```
kontextloop/
├── pyproject.toml        # UV project configuration and kloop CLI entrypoint
├── uv.lock               # Pinned dependencies lockfile
├── README.md             # Project documentation & usage guide
├── spec.txt              # Specification
├── vocab.txt             # Sample vocabulary
└── src/
    ├── __init__.py       # Package marker
    ├── main.py           # CLI routing, anti-repetition domain memory, and interactive level switcher
    ├── ingestion.py      # Delimiter parsing and grammar normalization
    ├── storage.py        # ~/.kontextloop/vocab.json persistence layer
    ├── llm.py            # Dynamic spoken domain engine, synonym & context-vocab generator, Ollama lifecycle manager
    └── display.py        # Rich terminal panels, tables, context vocab bars, and triple highlighting
```
