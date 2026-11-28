"""CLI entry point and command router for KontextLoop."""

from __future__ import annotations

import argparse
import random
import sys
import time
from datetime import datetime, timezone

from src.display import (
    console,
    display_error,
    display_info,
    display_navigation_prompt,
    display_scenario_dialogue,
    display_session_summary,
    display_success,
    display_user_scenario_prompt,
    display_vocab_cluster_header,
    display_vocab_table,
    display_word_header,
)
from src.ingestion import parse_vocab_file
from src.llm import (
    DEFAULT_MODEL,
    OllamaError,
    continue_scenario_dialogue,
    ensure_ollama_running,
    generate_scenario,
    generate_user_scenario,
    unload_model,
)
from src.storage import add_vocab_entries, load_vocab, reset_vocab, save_vocab


def handle_add(file_path: str) -> None:
    """Handle 'kloop add <file.txt>' command."""
    try:
        entries = parse_vocab_file(file_path)
    except FileNotFoundError as e:
        display_error(str(e))
        sys.exit(1)
    except Exception as e:
        display_error(f"Failed to read vocabulary file: {e}")
        sys.exit(1)

    if not entries:
        display_info(f"No valid vocabulary pairs found in '{file_path}'.")
        return

    added, updated = add_vocab_entries(entries)
    msg = f"Imported vocabulary from {file_path}: {added} added"
    if updated > 0:
        msg += f", {updated} updated"
    display_success(msg)


def handle_list() -> None:
    """Handle 'kloop list' command."""
    entries = load_vocab()
    display_vocab_table(entries)


def handle_reset() -> None:
    """Handle 'kloop reset' command."""
    entries = load_vocab()
    if not entries:
        display_info("Vocabulary storage is already empty.")
        return

    reset_vocab()
    display_success("All stored vocabulary has been cleared.")


def _run_user_mode_session(
    model: str = DEFAULT_MODEL,
    level: str = "A1",
) -> int:
    """Run '--mode user' interactive loop where user inputs a scenario in natural language
    and the LLM directly generates relevant scenario vocabulary, synonyms, and spoken dialogue.
    """
    display_info(
        f"Starting user-scenario mode [Level: {level.upper()}] using model '{model}'..."
    )
    words_seen = 0
    level_map = {"1": "A1", "2": "B1", "3": "B2", "4": "C1"}

    while True:
        display_user_scenario_prompt()
        try:
            user_scenario = input().strip()
        except (KeyboardInterrupt, EOFError):
            console.print()
            display_info("Session ended.")
            break

        if not user_scenario:
            continue
        if user_scenario.lower() == "q":
            display_info("Session ended by user.")
            break

        with console.status(
            f"[bold cyan]Synthesizing {level.upper()} vocabulary & conversation for your scenario...[/bold cyan]"
        ):
            try:
                scenario = generate_user_scenario(
                    user_scenario=user_scenario,
                    level=level,
                    model=model,
                )
            except OllamaError as err:
                display_error(str(err))
                break

        target_words = [de for de, _ in scenario.target_vocab if de]
        display_vocab_cluster_header(scenario.target_vocab)
        display_scenario_dialogue(scenario, target_words)
        words_seen += max(len(target_words), 1)

        # Interactive CEFR level adaptation loop for this user scenario
        while True:
            display_navigation_prompt(mode="user")
            try:
                choice = input().strip().lower()
            except (KeyboardInterrupt, EOFError):
                console.print()
                choice = "q"

            if choice == "q":
                display_info("Session ended early by user.")
                return words_seen
            elif choice == "+":
                display_info("Extending conversation (+6 turns)...")
                with console.status(
                    "[bold cyan]Synthesizing next 6 turns of the conversation...[/bold cyan]"
                ):
                    try:
                        scenario = continue_scenario_dialogue(
                            scenario=scenario,
                            target_words=target_words,
                            extra_turns=6,
                            model=model,
                        )
                    except OllamaError as err:
                        display_error(str(err))
                        continue
                display_vocab_cluster_header(scenario.target_vocab)
                display_scenario_dialogue(scenario, target_words)
            elif choice in level_map:
                target_lvl = level_map[choice]
                display_info(f"Adapting your scenario to [{target_lvl}] level vocabulary & synonyms...")
                with console.status(
                    f"[bold cyan]Regenerating dialogue at {target_lvl} level...[/bold cyan]"
                ):
                    try:
                        scenario = generate_user_scenario(
                            user_scenario=user_scenario,
                            level=target_lvl,
                            model=model,
                        )
                    except OllamaError as err:
                        display_error(str(err))
                        break
                target_words = [de for de, _ in scenario.target_vocab if de]
                display_vocab_cluster_header(scenario.target_vocab)
                display_scenario_dialogue(scenario, target_words)
            else:
                # Enter moves to prompt for the next user scenario
                break

    return words_seen


def handle_session(
    words_count: int = 10,
    model: str = DEFAULT_MODEL,
    level: str = "A1",
    mode: str = "auto",
) -> None:
    """Handle 'kloop session [--words N] [--model MODEL] [--level LEVEL] [--mode auto|user]' command."""
    # Ensure Ollama service is running, auto-spawning it if needed
    try:
        ensure_ollama_running()
    except OllamaError as err:
        display_error(str(err))
        return

    start_time = time.time()
    words_seen = 0

    try:
        if mode.lower() == "user":
            words_seen = _run_user_mode_session(model=model, level=level)
            return

        all_vocab = load_vocab()
        if not all_vocab:
            display_error("No vocabulary stored yet. Add pairs first using:\n\n  kloop add <vocab.txt>\n")
            return

        sample_size = min(words_count, len(all_vocab))
        session_words = random.sample(all_vocab, sample_size)

        display_info(f"Starting session with {sample_size} words [Level: {level.upper()}] using model '{model}'...")
        recent_domains: list[str] = []

        for idx, entry in enumerate(session_words, start=1):
            german = entry.get("german", "")
            english = entry.get("english", "")
            meta = entry.get("metadata", {})
            pos = meta.get("partOfSpeech", "word")

            with console.status(f"[bold cyan]Synthesizing {level.upper()} scenario for '{german}'...[/bold cyan]"):
                try:
                    scenario = generate_scenario(
                        german,
                        english,
                        pos,
                        level=level,
                        recent_domains=recent_domains,
                        model=model,
                    )
                except OllamaError as err:
                    display_error(str(err))
                    return

            if scenario.domain and scenario.domain not in recent_domains:
                recent_domains.append(scenario.domain)

            display_word_header(german, english)
            display_scenario_dialogue(scenario, german)

            # Update word metadata
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            meta["lastSeen"] = now_iso
            meta["streak"] = meta.get("streak", 0) + 1
            words_seen += 1

            # Save progress incrementally
            save_vocab(all_vocab)

            # Interactive navigation loop with instant level switching
            level_map = {"1": "A1", "2": "B1", "3": "B2", "4": "C1"}

            while True:
                display_navigation_prompt(mode="auto")
                try:
                    choice = input().strip().lower()
                except (KeyboardInterrupt, EOFError):
                    console.print()
                    choice = "q"

                if choice == "q":
                    display_info("Session ended early by user.")
                    return
                elif choice == "+":
                    display_info(f"Extending '{german}' conversation (+6 turns)...")
                    with console.status(
                        "[bold cyan]Synthesizing next 6 turns of the conversation...[/bold cyan]"
                    ):
                        try:
                            scenario = continue_scenario_dialogue(
                                scenario=scenario,
                                target_words=[german],
                                extra_turns=6,
                                model=model,
                            )
                        except OllamaError as err:
                            display_error(str(err))
                            continue
                    display_word_header(german, english)
                    display_scenario_dialogue(scenario, german)
                elif choice in level_map:
                    target_lvl = level_map[choice]
                    display_info(f"Adapting '{german}' scenario to [{target_lvl}] level synonyms...")
                    with console.status(f"[bold cyan]Regenerating dialogue with {target_lvl} synonyms...[/bold cyan]"):
                        try:
                            scenario = generate_scenario(
                                german,
                                english,
                                pos,
                                level=target_lvl,
                                fixed_domain=scenario.domain,
                                fixed_theme=scenario.theme,
                                model=model,
                            )
                        except OllamaError as err:
                            display_error(str(err))
                            break
                    display_word_header(german, english)
                    display_scenario_dialogue(scenario, german)
                else:
                    # Enter or any other key advances to next word
                    break

            if idx == sample_size:
                display_info("All words in this session completed!")

    finally:
        # Immediately unload model from memory to free RAM
        unload_model(model=model)
        elapsed = time.time() - start_time
        if words_seen > 0:
            display_session_summary(words_seen, elapsed)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for kloop."""
    parser = argparse.ArgumentParser(
        prog="kloop",
        description="KontextLoop — Contextual German vocabulary learning via local LLM.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # kloop add <file.txt>
    add_parser = subparsers.add_parser("add", help="Ingest vocab pairs from a plain text file")
    add_parser.add_argument("file", help="Path to vocabulary file (.txt)")

    # kloop session [--words N] [--model MODEL] [--level LEVEL] [--mode auto|user]
    session_parser = subparsers.add_parser("session", help="Start an interactive learning session")
    session_parser.add_argument(
        "--words",
        type=int,
        default=10,
        help="Number of words in this session (default: 10)",
    )
    session_parser.add_argument(
        "--level",
        type=str,
        default="A1",
        choices=["A1", "A2", "B1", "B2", "C1", "C2", "a1", "a2", "b1", "b2", "c1", "c2"],
        help="CEFR difficulty synonym level: A1 to C2 (default: A1)",
    )
    session_parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["auto", "user", "AUTO", "USER"],
        help="Session mode: 'auto' (default stock vocab & LLM domain) or 'user' (type custom scenario to generate relevant vocab & conversation)",
    )
    session_parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Ollama model to use (default: {DEFAULT_MODEL})",
    )

    # kloop list
    subparsers.add_parser("list", help="Show all stored vocabulary")

    # kloop reset
    subparsers.add_parser("reset", help="Clear all stored vocabulary")

    return parser


def main() -> None:
    """Main CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "add":
        handle_add(args.file)
    elif args.command == "session":
        handle_session(
            words_count=args.words,
            model=args.model,
            level=args.level,
            mode=args.mode,
        )
    elif args.command == "list":
        handle_list()
    elif args.command == "reset":
        handle_reset()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
