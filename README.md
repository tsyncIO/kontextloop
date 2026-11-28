# KontextLoop

> A context-driven synthesis engine and terminal runtime for accelerated immersive learning.

<p align="center">
  <img src="assets/demo.gif" alt="KontextLoop Demo" width="580" />
</p>

KontextLoop (`kloop`) is an offline Python terminal application designed for contextual German language acquisition. Instead of dry flashcards or static textbook tropes, KontextLoop pairs a local LLM runtime (via Ollama) with a Rich terminal interface to immerse learners in **authentic, spoken real-life 2-person dialogues** across dynamically chosen or user-specified domains with **pure semantic vocabulary search, interactive CEFR level switching, target-word synonym progression, and domain-specific context vocabulary**.

---

## Highlights

- **Dual Session Modes (`--mode auto` & `--mode user`):**
  - **`--mode auto` (Default):** Automatically picks random words from your stored vocabulary (`vocab.json`) and dynamically selects a fresh, vivid real-life spoken domain where that word is naturally used (backed by an anti-repetition session memory list).
  - **`--mode user` (Custom Scenario + Pure Semantic Search):** Prompts you in natural language for any real-life scenario you want to practice (e.g., *"I am at the train station ticket counter because my train to Berlin was cancelled"*).
    - Runs **pure semantic vector search** (cosine similarity via Ollama `/api/embed`, cached in `~/.kontextloop/embeddings.json`) across your 3,035+ stored vocabulary words to pick the top 5 most relevant words from your list.
    - Generates the most probable spoken German conversation **between you (`Ich`) and the subject/counterpart of your scenario**, weaving in your 5 matched words, their level-adapted synonyms, and 4–5 augmented scenario-specific spoken expressions.
- **Target-Word Synonym Progression & Spoken Domain Context Vocab (A1 $\rightarrow$ C1):**
  - Discover **both** level-calibrated synonyms **and** bonus spoken expressions belonging to the scenario (`Context Vocab`), complete with English meanings.
  - Dialogues are engineered for **authentic spoken German** featuring natural modal particles (*halt, eben, mal, eigentlich, ja, doch*) and oral cadence rather than stiff written prose.
- **Interactive In-Session Level Switching:**
  - Dynamic navigation prompt:
    ```text
    [Enter] next word/scenario  [1] A1  [2] B1  [3] B2  [4] C1  [q] quit
    ```
  - Seamlessly adapt the current scene and characters to a higher or lower synonym and domain-vocab register with a single keypress!
- **Triple Visual Highlighting:**
  - **Bold Yellow**: Your target vocabulary (from `vocab.txt`) and its inflected forms.
  - **Bold Cyan**: Level-adapted synonyms of your target vocabulary.
  - **Bold Bright Green**: Bonus spoken vocabulary belonging to the scenario/domain.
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
# Recommended default model (best German nuance, coherence & embeddings)
ollama pull llama3.1:8b

# Or lightweight model (for machines with <4 GB RAM)
ollama pull qwen2.5:3b
```

*(Note: You do not need to manually run `ollama serve` — `kloop` starts it automatically if needed!)*

### 3. Ingest Vocabulary (Ships with 3,035+ Goethe-Institut Words)

`kontextloop` ships with a comprehensive starter vocabulary base in [`vocab.txt`](vocab.txt) containing **3,035+ official Goethe-Institut A1, A2, and B1 German–English word pairs** (sourced from [goethe-institute-wordlist](https://github.com/ilkermeliksitki/goethe-institute-wordlist)). You can enrich, replace, or add custom `.txt` files using flexible delimiters (`-`, `=`, `;`):

```text
abfahren = depart
die Abfahrt = departure
das Abenteuer = adventure
```

Import the starter base (or any custom file) into storage:

```bash
UV_PROJECT_ENVIRONMENT=/tmp/kontextloop-venv uv run kloop add vocab.txt
```

### 4. Run an Interactive Learning Session

```bash
# Mode 1 (Default --mode auto): 10 random words at A1 level
UV_PROJECT_ENVIRONMENT=/tmp/kontextloop-venv uv run kloop session

# Mode 2 (--mode user): Type any custom real-life scenario in natural language!
UV_PROJECT_ENVIRONMENT=/tmp/kontextloop-venv uv run kloop session --mode user

# Combine with custom initial CEFR level (A1, B1, B2, C1)
UV_PROJECT_ENVIRONMENT=/tmp/kontextloop-venv uv run kloop session --mode user --level B2
```

During the session:
- Press **`Enter`** to advance to the next word (`--mode auto`) or enter a new scenario (`--mode user`).
- Press **`1`** for **A1**, **`2`** for **B1**, **`3`** for **B2**, or **`4`** for **C1** to adapt the current scene's synonyms and domain context vocabulary!
- Press **`q`** to quit anytime and view your session summary.

---

## CLI Reference

| Command | Description |
|---|---|
| `uv run kloop add <file.txt>` | Ingest German–English vocabulary pairs from a file |
| `uv run kloop session [--words N] [--level LEVEL] [--mode auto\|user] [--model MODEL]` | Start an interactive contextual learning session (`--mode auto` default, or `--mode user` for custom scenarios) |
| `uv run kloop list` | Display all stored vocabulary in a formatted Rich table |
| `uv run kloop reset` | Clear all stored vocabulary and cached embeddings from storage |

---

## Architecture & Layout

```
kontextloop/
├── pyproject.toml        # UV project configuration and kloop CLI entrypoint
├── uv.lock               # Pinned dependencies lockfile
├── README.md             # Project documentation & usage guide
├── spec.txt              # Specification
├── vocab.txt             # Stock Goethe-Institut A1/A2/B1 German-English vocabulary pairs
└── src/
    ├── __init__.py       # Package marker
    ├── main.py           # CLI routing, --mode auto|user handler, and interactive level switcher
    ├── ingestion.py      # Delimiter parsing and grammar normalization
    ├── storage.py        # ~/.kontextloop/vocab.json & embeddings.json persistence layer
    ├── llm.py            # Dynamic spoken domain engine, pure semantic vector search, synonym & context-vocab generator
    └── display.py        # Rich terminal panels, tables, vocab cluster headers, and triple highlighting
```
