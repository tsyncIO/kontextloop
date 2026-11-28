"""Ollama HTTP client, dynamic real-life spoken domain engine, semantic vocab search, and scenario generator for KontextLoop."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from src.storage import load_embeddings, save_embeddings

DEFAULT_OLLAMA_BASE = "http://localhost:11434"
DEFAULT_OLLAMA_URL = f"{DEFAULT_OLLAMA_BASE}/api/generate"
DEFAULT_OLLAMA_EMBED_URL = f"{DEFAULT_OLLAMA_BASE}/api/embed"
DEFAULT_MODEL = "llama3.1:8b"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
REQUEST_TIMEOUT = 120.0

# Tracks subprocess if spawned by this session
_SPAWNED_OLLAMA_PROC: subprocess.Popen[Any] | None = None

# CEFR spoken profiles calibrating both target-word synonyms and domain-specific spoken vocabulary
CEFR_SYNONYM_PROFILES: dict[str, dict[str, str]] = {
    "A1": {
        "register": "Elementary Spoken & Everyday Core",
        "synonym_rule": (
            "Identify 2-3 basic, high-frequency spoken synonyms or simple everyday alternatives for '{german}'. "
            "Also select 3-4 essential, foundational spoken vocabulary words belonging to this domain (A1/A2 level). "
            "Use natural, simple spoken German sentences."
        ),
    },
    "B1": {
        "register": "Natural Conversational Spoken",
        "synonym_rule": (
            "Identify 3-4 natural intermediate spoken synonyms for '{german}' used in daily conversation. "
            "Also select 3-4 practical spoken domain vocabulary words or routine expressions from this setting (B1 level). "
            "Use authentic spoken German with conversational particles (e.g., 'mal', 'ja', 'eigentlich', 'halt')."
        ),
    },
    "B2": {
        "register": "Fluent Situational & Insider Spoken",
        "synonym_rule": (
            "Identify 3-4 nuanced, expressive, or professional spoken synonyms for '{german}' (B2 level). "
            "Also select 3-4 authentic domain-specific spoken terms, insider collocations, or idiomatic expressions "
            "naturally spoken by people in this domain. Maintain natural spoken cadence and modal particles ('eben', 'doch', 'sowieso')."
        ),
    },
    "C1": {
        "register": "High-Register & Idiomatic Native Spoken",
        "synonym_rule": (
            "Identify 3-4 elevated, high-precision, or idiomatic spoken synonyms for '{german}' (C1 level). "
            "Also select 3-4 sophisticated domain-specific expressions, specialized jargon, or native spoken idioms from this field. "
            "Keep the dialogue authentic to how experts or articulate native speakers actually talk in real life."
        ),
    },
}


class OllamaError(Exception):
    """Custom exception for Ollama communication errors with user-friendly messages."""


@dataclass
class ScenarioDialogue:
    """Represents a spoken real-life dialogue scenario with target word(s), level synonyms, and domain vocab."""
    domain: str
    theme: str
    level: str
    synonyms: list[str] = field(default_factory=list)  # Active synonyms of target word(s)
    domain_vocab: list[tuple[str, str]] = field(default_factory=list)  # [(German term, English meaning)]
    german_paragraphs: list[tuple[str, str]] = field(default_factory=list)  # (Speaker, Text)
    english_paragraphs: list[tuple[str, str]] = field(default_factory=list)  # (Speaker, Text)


def is_ollama_running(base_url: str = DEFAULT_OLLAMA_BASE) -> bool:
    """Check whether the Ollama server is responding."""
    try:
        with httpx.Client(timeout=1.5) as client:
            resp = client.get(base_url)
            return resp.status_code == 200
    except Exception:
        return False


def ensure_ollama_running(base_url: str = DEFAULT_OLLAMA_BASE) -> bool:
    """Ensure Ollama is running, automatically starting it in the background if installed."""
    global _SPAWNED_OLLAMA_PROC

    if is_ollama_running(base_url):
        return True

    ollama_path = shutil.which("ollama")
    if not ollama_path:
        raise OllamaError(
            "Ollama binary not found on your system.\n"
            "Please install Ollama first from https://ollama.com or your package manager."
        )

    try:
        _SPAWNED_OLLAMA_PROC = subprocess.Popen(
            [ollama_path, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except Exception as e:
        raise OllamaError(f"Failed to automatically start 'ollama serve': {e}")

    start_time = time.time()
    while time.time() - start_time < 8.0:
        if is_ollama_running(base_url):
            return True
        time.sleep(0.5)

    if not is_ollama_running(base_url):
        raise OllamaError(
            "Started 'ollama serve' but could not establish a connection at http://localhost:11434.\n"
            "Please try running 'ollama serve' manually in another terminal."
        )

    return True


def ensure_embed_model(
    embed_model: str = DEFAULT_EMBED_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE,
) -> None:
    """Ensure the embedding model (e.g. nomic-embed-text) is available locally, auto-pulling it if missing."""
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{base_url}/api/tags")
            if resp.status_code == 200:
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                if any(m == embed_model or m.startswith(f"{embed_model}:") for m in models):
                    return
    except Exception:
        pass

    ollama_path = shutil.which("ollama")
    if not ollama_path:
        raise OllamaError("Ollama binary not found to pull embedding model.")

    try:
        subprocess.run([ollama_path, "pull", embed_model], check=True)
    except subprocess.CalledProcessError as e:
        raise OllamaError(f"Failed to pull embedding model '{embed_model}': {e}")


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two float vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _embed_batch(
    texts: list[str],
    embed_model: str = DEFAULT_EMBED_MODEL,
    embed_url: str = DEFAULT_OLLAMA_EMBED_URL,
) -> list[list[float]]:
    """Call Ollama /api/embed to embed a batch of text strings."""
    payload = {
        "model": embed_model,
        "input": texts,
    }
    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT) as client:
            resp = client.post(embed_url, json=payload)
            if resp.status_code == 404:
                ensure_embed_model(embed_model)
                resp = client.post(embed_url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            embeddings = data.get("embeddings", [])
            if not embeddings or len(embeddings) != len(texts):
                raise OllamaError("Failed to retrieve valid embeddings from Ollama.")
            return embeddings
    except httpx.HTTPError as e:
        raise OllamaError(f"Embedding request failed: {e}")


def semantic_search_vocab(
    scenario_query: str,
    vocab_entries: list[dict[str, Any]],
    top_k: int = 5,
    embed_model: str = DEFAULT_EMBED_MODEL,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Perform pure semantic vector search over stored vocab_entries for the user's scenario query.
    
    Caches embeddings in ~/.kontextloop/embeddings.json so indexing happens once and subsequent
    searches execute in milliseconds.
    """
    ensure_embed_model(embed_model)
    cache = load_embeddings()

    missing_keys: list[str] = []
    entry_keys: list[str] = []

    for entry in vocab_entries:
        de = entry.get("german", "").strip()
        en = entry.get("english", "").strip()
        key = f"{de} = {en}"
        entry_keys.append(key)
        if key not in cache:
            missing_keys.append(key)

    if missing_keys:
        batch_size = 250
        total_missing = len(missing_keys)
        for start in range(0, total_missing, batch_size):
            batch = missing_keys[start : start + batch_size]
            vecs = _embed_batch(batch, embed_model=embed_model)
            for k, v in zip(batch, vecs):
                cache[k] = v
            if progress_callback:
                progress_callback(min(start + batch_size, total_missing), total_missing)
        save_embeddings(cache)

    query_vec = _embed_batch([scenario_query], embed_model=embed_model)[0]

    scored: list[tuple[float, dict[str, Any]]] = []
    for entry, key in zip(vocab_entries, entry_keys):
        vec = cache.get(key)
        if vec:
            score = _cosine_similarity(query_vec, vec)
            scored.append((score, entry))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in scored[:top_k]]


def build_scenario_prompt(
    german: str,
    english: str,
    pos: str,
    level: str = "A1",
    recent_domains: list[str] | None = None,
    fixed_domain: str | None = None,
    fixed_theme: str | None = None,
) -> str:
    """Build a single-shot prompt where the LLM dynamically selects a real-life spoken domain
    and generates spoken German dialogue with target-word synonyms and domain context vocabulary.
    """
    norm_level = level.upper() if level.upper() in CEFR_SYNONYM_PROFILES else "A1"
    profile = CEFR_SYNONYM_PROFILES[norm_level]
    synonym_instruction = profile["synonym_rule"].format(german=german)

    if fixed_domain and fixed_theme:
        domain_instruction = (
            f"Keep the exact domain '{fixed_domain}' and scenario/characters '{fixed_theme}', "
            f"but adapt the spoken dialogue, target-word synonyms, and domain context vocabulary to CEFR {norm_level}."
        )
    else:
        avoid_str = ""
        if recent_domains:
            avoid_str = f" Do NOT repeat or overlap with these recently used domains: {', '.join(recent_domains[-8:])}."
        domain_instruction = (
            "Dynamically pick a specific, vivid, real-life spoken domain where people naturally use "
            f"'{german}' in authentic conversation (e.g., workplace shift handovers, craft/workshop troubleshooting, "
            "municipal or neighborhood disputes, medical triage, backstage live event coordination, "
            "family estate discussions, apartment subletting, kitchen prep, field engineering, etc. — "
            f"avoid cliché tourist textbook tropes).{avoid_str}"
        )

    return f"""You are an expert German dialogue writer and spoken-language coach.

Target Word: {german} (English meaning: {english}, Part of speech: {pos})
Target CEFR Level: {norm_level} ({profile['register']})

DOMAIN & SCENARIO SELECTION:
{domain_instruction}

LEXICAL & SPOKEN GERMAN REQUIREMENTS:
1. {synonym_instruction}
2. SPOKEN CADENCE: Write genuine, real-life spoken German — how people actually talk out loud to each other (using natural spoken particles like 'halt', 'eben', 'mal', 'eigentlich', 'ja', 'doch' and oral sentence rhythm, NOT stiff bookish written prose). Keep sentence lengths balanced and normalized.
3. ACTIVE USAGE: In the 6-to-8 turn 2-person conversation, the speakers MUST naturally use:
   - The target word '{german}' (or its inflected forms)
   - The 3-4 listed {norm_level} synonyms of '{german}'
   - The 3-4 listed {norm_level} domain context vocabulary terms

FORMAT YOUR RESPONSE STRICTLY AS FOLLOWS (each header on a single line, using realistic German character first names instead of Speaker1/Speaker2):
DOMAIN: <Specific real-life domain name>
SYNONYMS: <synonym1>, <synonym2>, <synonym3>
DOMAIN_VOCAB: <German domain term 1> = <English meaning 1>; <German domain term 2> = <English meaning 2>; <German domain term 3> = <English meaning 3>
THEME: <1-sentence specific spoken scenario and the 2 characters>

GERMAN CONVERSATION:
<Name1>: <Spoken German dialogue turn>
<Name2>: <Spoken German dialogue turn>
...

ENGLISH TRANSLATION:
<Name1>: <Natural spoken English translation>
<Name2>: <Natural spoken English translation>
...

Do not output any introductory or concluding meta-commentary."""


def build_user_scenario_prompt(
    user_scenario: str,
    target_entries: list[dict[str, Any]],
    level: str = "A1",
) -> str:
    """Build a prompt for `--mode user` generating the most probable spoken German conversation
    between the user ('Ich') and the subject(s) of the user's scenario, weaving in the semantically
    matched vocabulary words from vocab.json, their level synonyms, and augmented scenario vocabulary.
    """
    norm_level = level.upper() if level.upper() in CEFR_SYNONYM_PROFILES else "A1"
    profile = CEFR_SYNONYM_PROFILES[norm_level]

    vocab_list_str = ", ".join(
        f"'{e.get('german', '')}' ({e.get('english', '')})" for e in target_entries
    )
    german_only_str = ", ".join(f"'{e.get('german', '')}'" for e in target_entries)

    return f"""You are an expert German dialogue writer and spoken-language coach.

USER'S CUSTOM SCENARIO:
"{user_scenario}"

Target CEFR Level: {norm_level} ({profile['register']})
Matched Vocabulary from User's List: {vocab_list_str}

YOUR TASK:
Generate the most probable, authentic spoken German conversation between the user ("Ich") and the other person/subject in the scenario "{user_scenario}".

LEXICAL & SPOKEN GERMAN REQUIREMENTS:
1. ACTIVE MATCHED VOCABULARY: Weave the matched words from the user's list ({german_only_str}) naturally into the conversation.
2. SYNONYMS ({norm_level}): Identify 3-4 level-appropriate ({norm_level}) German synonyms for the key matched vocabulary words and use them in the dialogue.
3. AUGMENTED CONTEXT VOCABULARY ({norm_level}): Augment the lesson with 4-5 additional highly relevant spoken German words or conversational expressions specifically needed to talk through "{user_scenario}" at {norm_level} level, and actively use them in the dialogue.
4. SPOKEN CADENCE: Write genuine, real-life spoken German between "Ich" (the user) and the counterpart (give the counterpart a realistic role/name, e.g. 'Vermieter Herr Weber', 'Ärztin Dr. Klein', 'Mechaniker Tom'), using natural spoken particles ('halt', 'eben', 'mal', 'eigentlich', 'ja', 'doch') and normalized sentence length.

FORMAT YOUR RESPONSE STRICTLY AS FOLLOWS (each header on a single line):
DOMAIN: <Specific real-life domain of the user's scenario>
SYNONYMS: <synonym1>, <synonym2>, <synonym3>
DOMAIN_VOCAB: <Augmented German term 1> = <English meaning 1>; <Augmented German term 2> = <English meaning 2>; <Augmented German term 3> = <English meaning 3>; <Augmented German term 4> = <English meaning 4>
THEME: <1-sentence summary of the spoken scenario between Ich and the counterpart>

GERMAN CONVERSATION:
Ich: <Spoken German dialogue turn>
<Counterpart Name/Role>: <Spoken German dialogue turn>
... (6 to 8 turns total)

ENGLISH TRANSLATION:
Ich: <Natural spoken English translation>
<Counterpart Name/Role>: <Natural spoken English translation>
...

Do not output any introductory or concluding meta-commentary."""


def _parse_domain_vocab_line(raw_vocab: str) -> list[tuple[str, str]]:
    """Parse 'term1 = meaning1; term2 = meaning2' into list of (german_term, english_meaning)."""
    items: list[tuple[str, str]] = []
    chunks = raw_vocab.split(";") if ";" in raw_vocab else raw_vocab.split(",")
    for chunk in chunks:
        cleaned = chunk.strip().lstrip("-•* ").replace("*", "")
        if not cleaned:
            continue
        if "=" in cleaned:
            de, en = cleaned.split("=", 1)
            items.append((de.strip(), en.strip()))
        elif " - " in cleaned:
            de, en = cleaned.split(" - ", 1)
            items.append((de.strip(), en.strip()))
        elif ":" in cleaned:
            de, en = cleaned.split(":", 1)
            items.append((de.strip(), en.strip()))
        elif "(" in cleaned and cleaned.endswith(")"):
            de, en = cleaned.split("(", 1)
            items.append((de.strip(), en[:-1].strip()))
        else:
            items.append((cleaned, ""))
    return [(de, en) for de, en in items if de]


def parse_scenario_response(
    text: str,
    level: str,
    fallback_domain: str | None = None,
) -> ScenarioDialogue:
    """Parse the raw LLM output into domain, theme, synonyms, domain_vocab, German dialogue, and English translation."""
    domain = fallback_domain or "Real-Life Spoken Context"
    theme = "Authentic Spoken Conversation"
    synonyms: list[str] = []
    domain_vocab: list[tuple[str, str]] = []
    german_paragraphs: list[tuple[str, str]] = []
    english_paragraphs: list[tuple[str, str]] = []

    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    current_section = "preamble"

    for line in lines:
        clean_header = line.lstrip("*#- ")
        upper = clean_header.upper()

        if upper.startswith("DOMAIN:"):
            parsed_dom = clean_header.split(":", 1)[1].strip().replace("*", "")
            if parsed_dom:
                domain = parsed_dom
            current_section = "domain"
            continue
        elif upper.startswith("SYNONYMS:") or upper.startswith("LEVEL SYNONYMS:"):
            raw_syns = clean_header.split(":", 1)[1].strip()
            if raw_syns:
                synonyms.extend([s.strip().replace("*", "") for s in re.split(r"[,;•]", raw_syns) if s.strip()])
            current_section = "synonyms"
            continue
        elif (
            upper.startswith("DOMAIN_VOCAB:")
            or upper.startswith("DOMAIN VOCAB:")
            or upper.startswith("CONTEXT_VOCAB:")
            or upper.startswith("CONTEXT VOCAB:")
        ):
            raw_vocab = clean_header.split(":", 1)[1].strip()
            if raw_vocab:
                domain_vocab.extend(_parse_domain_vocab_line(raw_vocab))
            current_section = "domain_vocab"
            continue
        elif upper.startswith("THEME:") or upper.startswith("SCENARIO:"):
            theme = clean_header.split(":", 1)[1].strip().replace("*", "")
            current_section = "theme"
            continue
        elif "GERMAN CONVERSATION" in upper or "GERMAN DIALOGUE" in upper:
            current_section = "german"
            continue
        elif "ENGLISH TRANSLATION" in upper or upper.startswith("ENGLISH:"):
            current_section = "english"
            continue

        # Handle multi-line bullets under SYNONYMS or DOMAIN_VOCAB
        if current_section == "synonyms":
            synonyms.extend([s.strip().lstrip("-•* ").replace("*", "") for s in re.split(r"[,;•]", line) if s.strip()])
            continue
        elif current_section == "domain_vocab":
            domain_vocab.extend(_parse_domain_vocab_line(line))
            continue

        if ":" in line and current_section in ("german", "english"):
            parts = line.split(":", 1)
            speaker = parts[0].strip().replace("*", "")
            content = parts[1].strip()
            if speaker and content:
                if current_section == "german":
                    german_paragraphs.append((speaker, content))
                elif current_section == "english":
                    english_paragraphs.append((speaker, content))
        else:
            if current_section == "german" and german_paragraphs:
                prev_spk, prev_txt = german_paragraphs[-1]
                german_paragraphs[-1] = (prev_spk, f"{prev_txt} {line}")
            elif current_section == "english" and english_paragraphs:
                prev_spk, prev_txt = english_paragraphs[-1]
                english_paragraphs[-1] = (prev_spk, f"{prev_txt} {line}")

    if not german_paragraphs and lines:
        for line in lines:
            if ":" in line:
                spk, txt = line.split(":", 1)
                german_paragraphs.append((spk.strip(), txt.strip()))

    return ScenarioDialogue(
        domain=domain,
        theme=theme,
        level=level,
        synonyms=synonyms,
        domain_vocab=domain_vocab,
        german_paragraphs=german_paragraphs,
        english_paragraphs=english_paragraphs,
    )


def _execute_prompt(
    prompt: str,
    level: str,
    fallback_domain: str | None = None,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
) -> ScenarioDialogue:
    """Execute a generation prompt against Ollama and parse the scenario dialogue."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }

    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT) as client:
            response = client.post(base_url, json=payload)
            if response.status_code == 404:
                raise OllamaError(
                    f"Model '{model}' not found in Ollama.\n"
                    f"Please pull the model first using:\n\n"
                    f"  ollama pull {model}\n"
                )
            response.raise_for_status()
            data = response.json()
            raw_response = data.get("response", "")
            parsed = parse_scenario_response(raw_response, level=level, fallback_domain=fallback_domain)
            if not parsed.german_paragraphs:
                raise OllamaError("Failed to parse scenario dialogue from LLM response. Please try again.")
            return parsed

    except httpx.ConnectError:
        raise OllamaError(
            "Ollama is not running or unreachable at http://localhost:11434.\n"
            "Please start Ollama with 'ollama serve'."
        )
    except httpx.TimeoutException:
        raise OllamaError(
            f"Ollama request timed out after {int(REQUEST_TIMEOUT)}s.\n"
            "Generating the scenario took too long. Please try again."
        )
    except httpx.HTTPStatusError as e:
        raise OllamaError(f"Ollama HTTP error ({e.response.status_code}): {e.response.text}")
    except OllamaError:
        raise
    except Exception as e:
        raise OllamaError(f"Unexpected error communicating with Ollama: {e}")


def generate_scenario(
    german: str,
    english: str,
    pos: str,
    level: str = "A1",
    recent_domains: list[str] | None = None,
    fixed_domain: str | None = None,
    fixed_theme: str | None = None,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
) -> ScenarioDialogue:
    """Call Ollama local LLM to synthesize a spoken real-life scenario with level synonyms and domain vocabulary."""
    prompt = build_scenario_prompt(
        german,
        english,
        pos,
        level=level,
        recent_domains=recent_domains,
        fixed_domain=fixed_domain,
        fixed_theme=fixed_theme,
    )
    return _execute_prompt(prompt, level=level, fallback_domain=fixed_domain, model=model, base_url=base_url)


def generate_user_scenario(
    user_scenario: str,
    target_entries: list[dict[str, Any]],
    level: str = "A1",
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
) -> ScenarioDialogue:
    """Call Ollama local LLM to synthesize a user-specified spoken scenario using semantically matched vocab."""
    prompt = build_user_scenario_prompt(
        user_scenario=user_scenario,
        target_entries=target_entries,
        level=level,
    )
    return _execute_prompt(prompt, level=level, fallback_domain=user_scenario, model=model, base_url=base_url)


def unload_model(
    model: str = DEFAULT_MODEL,
    embed_model: str = DEFAULT_EMBED_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
    embed_url: str = DEFAULT_OLLAMA_EMBED_URL,
) -> None:
    """Instruct Ollama to immediately unload both chat and embedding models from memory upon session end.
    
    If kloop spawned the background 'ollama serve' process, terminate it cleanly.
    """
    global _SPAWNED_OLLAMA_PROC
    try:
        with httpx.Client(timeout=5.0) as client:
            client.post(base_url, json={"model": model, "keep_alive": 0})
            client.post(embed_url, json={"model": embed_model, "input": "", "keep_alive": 0})
    except Exception:
        pass

    if _SPAWNED_OLLAMA_PROC is not None:
        try:
            _SPAWNED_OLLAMA_PROC.terminate()
            _SPAWNED_OLLAMA_PROC.wait(timeout=2.0)
        except Exception:
            try:
                _SPAWNED_OLLAMA_PROC.kill()
            except Exception:
                pass
        finally:
            _SPAWNED_OLLAMA_PROC = None
