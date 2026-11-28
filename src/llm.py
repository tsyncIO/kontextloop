"""Ollama HTTP client, dynamic real-life spoken domain engine, and scenario generator for KontextLoop."""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

DEFAULT_OLLAMA_BASE = "http://localhost:11434"
DEFAULT_OLLAMA_URL = f"{DEFAULT_OLLAMA_BASE}/api/generate"
DEFAULT_MODEL = "llama3.1:8b"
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
    target_vocab: list[tuple[str, str]] = field(default_factory=list)  # [(German word, English meaning)] for user mode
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

FORMAT YOUR RESPONSE STRICTLY AS FOLLOWS (each header on a single line, using realistic German character first names instead of Speaker1/Speaker2, and placing the exact English translation prefixed with 'EN:' immediately below each German turn):
DOMAIN: <Specific real-life domain name>
SYNONYMS: <synonym1>, <synonym2>, <synonym3>
DOMAIN_VOCAB: <German domain term 1> = <English meaning 1>; <German domain term 2> = <English meaning 2>; <German domain term 3> = <English meaning 3>
THEME: <1-sentence specific spoken scenario and the 2 characters>

CONVERSATION:
<Name1>: <Spoken German dialogue turn 1>
EN: <Exact line-by-line English translation of turn 1>
<Name2>: <Spoken German dialogue turn 2>
EN: <Exact line-by-line English translation of turn 2>
... (6 to 8 turns total)

Do not output any introductory or concluding meta-commentary."""


def build_user_scenario_prompt(
    user_scenario: str,
    level: str = "A1",
) -> str:
    """Build a prompt for `--mode user` generating relevant target vocabulary, level synonyms,
    spoken context expressions, and the most probable spoken German conversation between
    the user ('Ich') and the counterpart in the user's scenario.
    """
    norm_level = level.upper() if level.upper() in CEFR_SYNONYM_PROFILES else "A1"
    profile = CEFR_SYNONYM_PROFILES[norm_level]

    return f"""You are an expert German dialogue writer and spoken-language coach.

USER'S CUSTOM SCENARIO:
"{user_scenario}"

Target CEFR Level: {norm_level} ({profile['register']})

YOUR TASK:
Generate the most probable, authentic spoken German conversation between the user ("Ich") and the other person/counterpart in the scenario "{user_scenario}", along with the exact vocabulary needed for this scenario at CEFR {norm_level} level.

LEXICAL & SPOKEN GERMAN REQUIREMENTS:
1. TARGET_VOCAB ({norm_level}): Select 4-5 core German vocabulary words (with articles for nouns, e.g. 'die Fahrkarte', and English meanings) that are most essential for "{user_scenario}" at {norm_level} level.
2. SYNONYMS ({norm_level}): Provide 3-4 natural {norm_level}-level German synonyms or alternative ways of saying those core target words.
3. DOMAIN_VOCAB ({norm_level}): Provide 3-4 additional practical spoken German phrases, insider terms, or conversational expressions used in this exact situation.
4. ACTIVE USAGE & SPOKEN CADENCE: Write a 6-to-8 turn spoken German dialogue between "Ich" and the counterpart (give the counterpart a realistic role/name, e.g. 'Schalterbeamter Herr Müller', 'Vermieter Herr Weber', 'Ärztin Dr. Klein').
   - Actively weave ALL items from TARGET_VOCAB, SYNONYMS, and DOMAIN_VOCAB naturally into the conversation!
   - Use authentic spoken German with natural modal particles ('halt', 'eben', 'mal', 'eigentlich', 'ja', 'doch') and normalized sentence length.
   - Immediately after EVERY German turn, write its exact 1-to-1 English translation on the next line prefixed with 'EN: '.

FORMAT YOUR RESPONSE STRICTLY AS FOLLOWS (each header on a single line):
DOMAIN: <Specific real-life domain of the user's scenario>
TARGET_VOCAB: <German word 1> = <English meaning 1>; <German word 2> = <English meaning 2>; <German word 3> = <English meaning 3>; <German word 4> = <English meaning 4>
SYNONYMS: <synonym1>, <synonym2>, <synonym3>
DOMAIN_VOCAB: <Spoken expression/term 1> = <English meaning 1>; <Spoken expression/term 2> = <English meaning 2>; <Spoken expression/term 3> = <English meaning 3>
THEME: <1-sentence summary of the spoken scenario between Ich and the counterpart>

CONVERSATION:
Ich: <Spoken German dialogue turn 1>
EN: <Exact 1-to-1 English translation of turn 1>
<Counterpart Name/Role>: <Spoken German dialogue turn 2>
EN: <Exact 1-to-1 English translation of turn 2>
... (6 to 8 turns total)

Do not output any introductory or concluding meta-commentary."""


def _clean_synonyms_list(raw_syns: str) -> list[str]:
    """Clean raw synonym string, stripping 'word =' prefixes or parenthetical annotations."""
    if "inflected form" in raw_syns.lower():
        return []
    if "=" in raw_syns and "," in raw_syns and raw_syns.index("=") < raw_syns.index(","):
        raw_syns = raw_syns.split("=", 1)[1].strip()
    items: list[str] = []
    for s in re.split(r"[,;•]", raw_syns):
        cleaned = s.strip().lstrip("-•* ").replace("*", "")
        if "=" in cleaned:
            cleaned = cleaned.split("=", 1)[0].strip()
        if cleaned and not cleaned.lower().startswith("inflected"):
            items.append(cleaned)
    return items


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
    """Parse the raw LLM output into domain, theme, target_vocab, synonyms, domain_vocab, German dialogue, and English translation."""
    domain = fallback_domain or "Real-Life Spoken Context"
    theme = "Authentic Spoken Conversation"
    target_vocab: list[tuple[str, str]] = []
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
        elif upper.startswith("TARGET_VOCAB:") or upper.startswith("TARGET VOCAB:"):
            raw_tv = clean_header.split(":", 1)[1].strip()
            if raw_tv:
                target_vocab.extend(_parse_domain_vocab_line(raw_tv))
            current_section = "target_vocab"
            continue
        elif upper.startswith("SYNONYMS:") or upper.startswith("LEVEL SYNONYMS:"):
            raw_syns = clean_header.split(":", 1)[1].strip()
            if raw_syns:
                synonyms.extend(_clean_synonyms_list(raw_syns))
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
        elif (
            "GERMAN CONVERSATION" in upper
            or "GERMAN DIALOGUE" in upper
            or upper.startswith("CONVERSATION:")
            or upper.startswith("DIALOGUE:")
        ):
            current_section = "german"
            continue
        elif "ENGLISH TRANSLATION" in upper or upper.startswith("ENGLISH:"):
            current_section = "english"
            continue

        # Handle multi-line bullets under headers, or transition to german dialogue if a Speaker: line appears
        if current_section in ("target_vocab", "synonyms", "domain_vocab", "theme", "domain"):
            if re.match(r"^(?:EN|English|Translation)\s*:\s*", clean_header, flags=re.IGNORECASE):
                current_section = "german"
            elif ":" in clean_header and "=" not in clean_header and current_section == "theme":
                # A 'Speaker: utterance' line appeared right after THEME: without a CONVERSATION: header
                current_section = "german"

        if current_section == "target_vocab":
            target_vocab.extend(_parse_domain_vocab_line(line))
            continue
        elif current_section == "synonyms":
            synonyms.extend(_clean_synonyms_list(line))
            continue
        elif current_section == "domain_vocab":
            domain_vocab.extend(_parse_domain_vocab_line(line))
            continue

        # Handle interleaved EN: translation line right below a German turn
        if current_section == "german" and re.match(r"^(?:EN|English|Translation)\s*:\s*", clean_header, flags=re.IGNORECASE):
            en_content = re.sub(r"^(?:EN|English|Translation)\s*:\s*", "", clean_header, flags=re.IGNORECASE).strip()
            if german_paragraphs:
                last_speaker = german_paragraphs[-1][0]
                if en_content.lower().startswith(f"{last_speaker.lower()}:"):
                    en_content = en_content.split(":", 1)[1].strip()
                english_paragraphs.append((last_speaker, en_content))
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
        reserved_headers = (
            "DOMAIN", "TARGET_VOCAB", "TARGET VOCAB", "SYNONYMS", "LEVEL SYNONYMS",
            "DOMAIN_VOCAB", "DOMAIN VOCAB", "CONTEXT_VOCAB", "CONTEXT VOCAB",
            "THEME", "SCENARIO", "CONVERSATION", "GERMAN CONVERSATION",
            "GERMAN DIALOGUE", "DIALOGUE", "ENGLISH TRANSLATION", "ENGLISH",
        )
        for line in lines:
            clean_h = line.lstrip("*#- ")
            if re.match(r"^(?:EN|English|Translation)\s*:\s*", clean_h, flags=re.IGNORECASE):
                en_c = re.sub(r"^(?:EN|English|Translation)\s*:\s*", "", clean_h, flags=re.IGNORECASE).strip()
                if german_paragraphs:
                    last_spk = german_paragraphs[-1][0]
                    english_paragraphs.append((last_spk, en_c))
                continue
            if ":" in clean_h:
                spk, txt = clean_h.split(":", 1)
                spk_clean = spk.strip().replace("*", "")
                if spk_clean.upper() not in reserved_headers and txt.strip():
                    german_paragraphs.append((spk_clean, txt.strip()))

    return ScenarioDialogue(
        domain=domain,
        theme=theme,
        level=level,
        target_vocab=target_vocab,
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
    level: str = "A1",
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
) -> ScenarioDialogue:
    """Call Ollama local LLM to synthesize a user-specified spoken scenario and its relevant vocabulary directly."""
    prompt = build_user_scenario_prompt(
        user_scenario=user_scenario,
        level=level,
    )
    return _execute_prompt(prompt, level=level, fallback_domain=user_scenario, model=model, base_url=base_url)


def build_continuation_prompt(
    scenario: ScenarioDialogue,
    target_words: list[str],
    extra_turns: int = 6,
) -> str:
    """Build a prompt to continue an existing conversation by `extra_turns` spoken turns."""
    norm_level = scenario.level.upper() if scenario.level.upper() in CEFR_SYNONYM_PROFILES else "A1"
    profile = CEFR_SYNONYM_PROFILES[norm_level]

    speakers = list(dict.fromkeys(spk for spk, _ in scenario.german_paragraphs))
    speakers_str = " and ".join(speakers) if speakers else "the two characters"
    targets_str = ", ".join(target_words) if target_words else ""
    syns_str = ", ".join(scenario.synonyms) if scenario.synonyms else ""
    dom_vocab_str = ", ".join(de for de, _ in scenario.domain_vocab) if scenario.domain_vocab else ""

    # Include last 4 turns as continuation context
    recent_turns_lines: list[str] = []
    tail_de = scenario.german_paragraphs[-4:]
    tail_en = scenario.english_paragraphs[-4:]
    for i, (spk, de_txt) in enumerate(tail_de):
        recent_turns_lines.append(f"{spk}: {de_txt}")
        if i < len(tail_en):
            recent_turns_lines.append(f"EN: {tail_en[i][1]}")
    recent_context = "\n".join(recent_turns_lines)

    return f"""You are an expert German dialogue writer and spoken-language coach.

Continue the following spoken German conversation between {speakers_str} in the domain "{scenario.domain}" (Scenario: {scenario.theme}) at CEFR {norm_level} level ({profile['register']}).

RECENT DIALOGUE SO FAR:
{recent_context}

CONTINUATION REQUIREMENTS:
1. Write the NEXT {extra_turns} spoken dialogue turns picking up immediately where the last line left off.
2. Introduce a natural follow-up development, practical detail, question, or negotiation step so the conversation progresses realistically without repeating previous lines.
3. Continue weaving in the active vocabulary ({targets_str}), level synonyms ({syns_str}), and domain expressions ({dom_vocab_str}).
4. Keep genuine spoken German cadence (with natural particles like 'halt', 'eben', 'mal', 'eigentlich', 'ja', 'doch') and put the exact 1-to-1 English translation prefixed with 'EN: ' immediately below each German turn.

FORMAT YOUR RESPONSE STRICTLY AS FOLLOWS (ONLY output CONVERSATION: and the dialogue turns, NO other headers):
CONVERSATION:
<Speaker1>: <Next spoken German dialogue turn>
EN: <Exact 1-to-1 English translation>
<Speaker2>: <Next spoken German dialogue turn>
EN: <Exact 1-to-1 English translation>
... ({extra_turns} new turns total)

Do not repeat the previous turns and do not output any meta-commentary."""


def continue_scenario_dialogue(
    scenario: ScenarioDialogue,
    target_words: list[str],
    extra_turns: int = 6,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
) -> ScenarioDialogue:
    """Extend an existing ScenarioDialogue by generating and appending `extra_turns` new turns."""
    prompt = build_continuation_prompt(scenario, target_words=target_words, extra_turns=extra_turns)
    continuation = _execute_prompt(
        prompt,
        level=scenario.level,
        fallback_domain=scenario.domain,
        model=model,
        base_url=base_url,
    )

    scenario.german_paragraphs.extend(continuation.german_paragraphs)
    scenario.english_paragraphs.extend(continuation.english_paragraphs)

    existing_dom_keys = {de.lower() for de, _ in scenario.domain_vocab}
    for de, en in continuation.domain_vocab:
        if de.lower() not in existing_dom_keys:
            scenario.domain_vocab.append((de, en))
            existing_dom_keys.add(de.lower())

    return scenario


def unload_model(
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_URL,
) -> None:
    """Instruct Ollama to immediately unload the model from memory upon session end.
    
    If kloop spawned the background 'ollama serve' process, terminate it cleanly.
    """
    global _SPAWNED_OLLAMA_PROC
    try:
        with httpx.Client(timeout=5.0) as client:
            client.post(base_url, json={"model": model, "keep_alive": 0})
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
