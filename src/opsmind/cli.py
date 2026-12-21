"""Command-line tool for OpsMind.

``opsmind index`` builds the search index, ``opsmind search`` shows matching
passages, ``opsmind ask`` writes one cited answer, ``opsmind chat`` keeps
everything loaded so that follow-up questions start immediately, ``opsmind
eval`` scores the evaluation questions, and ``opsmind cache`` shows or clears
saved answers.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import textwrap
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from opsmind import __version__
from opsmind.config import Settings, get_settings
from opsmind.evaluation.dataset import SPLITS
from opsmind.models import SearchHit

STATUS_NOTES = {
    "answered": "every sentence is confirmed by a passage; the passages are shown below",
    "partly_supported": "some sentences are not confirmed by the passages; check those",
    "unsupported": "WARNING: no sentence is confirmed by the passages; check the policy text",
    "contradicted": "WARNING: a sentence contradicts the policy text; do not rely on this answer",
    "not_covered": "the model found no answer in the sources",
    "no_sources": "the search found no passages, so the model was not asked",
    "uncited": "WARNING: the answer cites no sources; do not rely on it",
    "unknown_citation": "WARNING: the answer cites a source it was never given",
    "cut_off": "WARNING: the answer hit the length limit and may be incomplete",
}
INDENT = "    "
# Statuses that come from the sentence check. With its warnings off they are all shown as one
# neutral line, because "every sentence is confirmed" is also the check's claim.
CHECKED_STATUSES = {"answered", "partly_supported", "unsupported", "contradicted"}
CHECK_OFF_NOTE = (
    "answered (compare it with the policy text shown; the automatic sentence check's "
    "warnings are off, see OPSMIND_SHOW_CHECK_WARNINGS)"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="opsmind", description="Search internal policy documents."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="Rebuild the search index from the documents folder.")
    search = commands.add_parser("search", help="Show the passages most similar to a question.")
    search.add_argument("question", help="The question, in quotes.")
    search.add_argument("--top-k", type=int, help="How many passages to show.")
    ask = commands.add_parser("ask", help="Answer one question from the documents, with citations.")
    ask.add_argument("question", help="The question, in quotes.")
    ask.add_argument("--top-k", type=int, help="How many passages to give the model.")
    chat = commands.add_parser(
        "chat", help="Ask several questions; models stay loaded between them."
    )
    chat.add_argument("--top-k", type=int, help="How many passages to give the model.")
    evaluate = commands.add_parser("eval", help="Score answers to the evaluation questions.")
    evaluate.add_argument(
        "--questions", type=Path, default=Path("evals/questions.jsonl"), help="Question file."
    )
    evaluate.add_argument("--split", choices=list(SPLITS), help="Only this split.")
    evaluate.add_argument("--top-k", type=int, help="How many passages to give the model.")
    evaluate.add_argument(
        "--limit", type=int, help="Only the first N questions, for a quick check."
    )
    rescore = commands.add_parser(
        "rescore", help="Score the answers of saved eval runs again, with the current evaluator."
    )
    rescore.add_argument("runs", type=Path, nargs="+", help="Run folders (artifacts/evals/...).")
    rescore.add_argument(
        "--questions", type=Path, default=Path("evals/questions.jsonl"), help="Question file."
    )
    rescore.add_argument(
        "--out", type=Path, default=Path("artifacts/rescores"), help="Where to save the results."
    )
    cache = commands.add_parser("cache", help="Show or delete saved answers.")
    cache.add_argument("action", choices=["info", "clear"], help="info: count; clear: delete all.")
    args = parser.parse_args(argv)

    from opsmind.generation.base import GenerationError

    settings = get_settings()
    try:
        if args.command == "index":
            return run_index(settings)
        if args.command == "cache":
            return run_cache(settings, args.action)
        if args.command == "rescore":
            return run_rescore(args.runs, args.questions, args.out)
        top_k = args.top_k or settings.top_k
        if args.command == "search":
            return run_search(settings, args.question, top_k)
        if args.command == "ask":
            return run_ask(settings, args.question, top_k)
        if args.command == "eval":
            return run_eval(settings, args.questions, args.split, top_k, args.limit)
        return run_chat(settings, top_k)
    except (ValueError, FileNotFoundError, NotADirectoryError, GenerationError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


def run_index(settings: Settings) -> int:
    # Imported here so that `opsmind --help` stays fast; these load ML libraries.
    from opsmind.retrieval.chroma_store import delete_collection
    from opsmind.retrieval.embeddings import MODEL_NAME, Embedder
    from opsmind.retrieval.retriever import build_index

    print(f"Loading embedding model {MODEL_NAME} ...")
    embedder = Embedder.load(settings.model_cache_dir)
    if delete_collection(settings.index_dir, settings.collection_name):
        print(f"Removed the previous index '{settings.collection_name}'.")
    report = build_index(
        settings.documents_dir,
        open_store(settings),
        embedder,
        include_superseded=settings.index_superseded,
    )
    print(
        f"Indexed {report.chunks} sections from {report.documents} document(s) "
        f"in {settings.documents_dir} into {settings.index_dir}."
    )
    if report.skipped:
        print(f"Left out superseded version(s): {', '.join(report.skipped)}.")
    return 0


def run_search(settings: Settings, question: str, top_k: int) -> int:
    from opsmind.retrieval.embeddings import Embedder
    from opsmind.retrieval.retriever import Retriever

    store = open_store(settings)
    if len(store) == 0:
        print("The index is empty. Build it first with: opsmind index", file=sys.stderr)
        return 1
    hits = Retriever(store, Embedder.load(settings.model_cache_dir)).search(question, top_k=top_k)
    print(f"Question: {question}\n")
    for hit in hits:
        print(format_hit(hit))
    print("Scores show similarity to the question, not whether a passage answers it.")
    return 0


def run_ask(settings: Settings, question: str, top_k: int) -> int:
    loaded = load_answer_service(settings, top_k)
    if loaded is None:
        return 1
    service, generator = loaded
    try:
        ask_and_print(service, question, show_check_warnings=settings.show_check_warnings)
    finally:
        generator.close()
    return 0


def run_chat(settings: Settings, top_k: int, read_line: Callable[[str], str] = input) -> int:
    from opsmind.generation.base import GenerationError

    print("Loading the search, meaning-check and answer models (only once) ...")
    loaded = load_answer_service(settings, top_k)
    if loaded is None:
        return 1
    service, generator = loaded
    try:
        generator.preload()
        print(
            f"Ready ({answer_model_name(settings)}). Type a question; an empty line ends the chat."
        )
        while True:
            try:
                question = read_line("\nQuestion> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if question.lower() in {"", "exit", "quit"}:
                break
            try:
                ask_and_print(
                    service,
                    question,
                    echo_question=False,
                    show_check_warnings=settings.show_check_warnings,
                )
            except (ValueError, GenerationError) as error:
                print(f"Error: {error}", file=sys.stderr)
    finally:
        generator.close()
    return 0


def run_cache(settings: Settings, action: str) -> int:
    from opsmind.generation.cache import AnswerCache

    cache = AnswerCache(settings.answer_cache_path, namespace="")
    if action == "clear":
        print(f"Deleted {cache.clear()} saved answer(s) from {cache.path}.")
    else:
        state = "on" if settings.answer_cache else "off"
        print(f"{cache.count()} saved answer(s) in {cache.path} (answer cache is {state}).")
    return 0


def run_rescore(runs: list[Path], questions_path: Path, out_root: Path) -> int:
    """Re-score saved answers. The run folders are only read; results go to ``out_root``."""
    from opsmind.evaluation.dataset import load_questions
    from opsmind.evaluation.provenance import benchmark_identity, evaluator_identity
    from opsmind.evaluation.rescore import rescore_run

    questions = load_questions(questions_path)
    identity = {
        "evaluator": evaluator_identity(),
        "benchmark": benchmark_identity(questions_path, questions),
    }
    out_root.mkdir(parents=True, exist_ok=True)
    for run in runs:
        report = rescore_run(run, questions)
        report.update(identity)
        target = out_root / f"{run.name}.json"
        target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
        saved, now = report["saved"]["passed"], report["rescored"]["passed"]
        print(
            f"{run.name}  {report['answer_model'] or '(model not recorded)'}\n"
            f"  passed when saved {saved['found']}/{saved['total']}, "
            f"now {now['found']}/{now['total']} (evaluator {identity['evaluator']['version']})"
        )
        for change in report["changed"]:
            why = "; ".join(
                [f"missing: {', '.join(change['facts_missing'])}"] * bool(change["facts_missing"])
                + [f"forbidden: {', '.join(change['forbidden_found'])}"]
                * bool(change["forbidden_found"])
            )
            print(
                f"    {change['id']}: {'PASS' if change['saved'] else 'FAIL'} -> "
                f"{'PASS' if change['now'] else 'FAIL'}" + (f" ({why})" if why else "")
            )
        if report["skipped"]:
            print(f"    not re-scored: {', '.join(report['skipped'])}")
        print(f"  saved to {target}")
    return 0


def git_state():
    from opsmind.evaluation.provenance import git_state as read_git_state

    return read_git_state()


def run_eval(
    settings: Settings,
    questions_path: Path,
    split: str | None,
    top_k: int,
    limit: int | None,
    out_root: Path = Path("artifacts/evals"),
) -> int:
    from opsmind.evaluation.dataset import load_questions
    from opsmind.evaluation.runner import file_sha256, run_evaluation, summarize, write_report
    from opsmind.generation.answer import system_prompt
    from opsmind.generation.verification import NLI_MODEL, NLI_REVISION
    from opsmind.retrieval.embeddings import MODEL_NAME, MODEL_REVISION

    questions = load_questions(questions_path, split=split)[:limit]
    # Never reuse saved answers here: the evaluation measures the model.
    loaded = load_answer_service(settings, top_k, use_cache=False)
    if loaded is None:
        return 1
    service, generator = loaded
    run_info = {
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "opsmind_version": __version__,
        "git_commit": _git_commit(),
        "questions_file": str(questions_path),
        "questions_sha256": file_sha256(questions_path),
        "split": split,
        "limit": limit,
        "top_k": top_k,
        "answer_backend": settings.answer_backend,
        "answer_model": answer_model_name(settings),
        "decoding": generator.decoding_settings(settings.answer_max_tokens),
        "keep_alive": (settings.ollama_keep_alive if settings.answer_backend == "ollama" else None),
        "answer_style": settings.answer_style,
        "system_prompt_sha256": hashlib.sha256(
            system_prompt(settings.answer_style).encode()
        ).hexdigest(),
        "embedding_model": f"{MODEL_NAME}@{MODEL_REVISION}",
        "verification_model": (
            f"{NLI_MODEL}@{NLI_REVISION}"
            if getattr(service, "verifier", None) is not None
            else None
        ),
        "index_superseded": settings.index_superseded,
        "evidence_passages": settings.evidence_passages,
        "evidence_min_score": settings.evidence_min_score,
        "answer_cache": False,
    }
    code, diff = git_state()
    run_info["provenance"] = eval_provenance(settings, questions_path, questions, service, code)
    differs = run_info["provenance"]["environment"]["constraints"].get("differs") or {}
    if differs:
        listed = ", ".join(f"{n} {v['installed']} (lock {v['pinned']})" for n, v in differs.items())
        print(
            f"Warning: {len(differs)} installed package(s) differ from constraints.txt: {listed}. "
            'Reinstall with: python -m pip install -e ".[dev]" -c constraints.txt'
        )
    if code.get("dirty"):
        print(
            "Warning: the working tree has uncommitted changes. They are recorded in the run "
            "folder (code.diff, untracked file hashes); commit before runs you will compare."
        )
    print(
        f"Evaluating {len(questions)} question(s) with {answer_model_name(settings)}, top {top_k}, "
        f"citations by {'OpsMind' if settings.answer_style == 'opsmind_cites' else 'the model'} ..."
    )

    def show(number: int, total: int, result) -> None:
        print(f"[{number}/{total}] {format_result_line(result)}", flush=True)

    try:
        generator.preload()
        model = run_info["provenance"]["model"]
        model["ollama_digest"] = (
            generator.model_digest() if hasattr(generator, "model_digest") else None
        )
        results = run_evaluation(questions, service.answer, progress=show)
    finally:
        generator.close()
    model["served_models"] = sorted(
        {
            str(r.generation_settings["served_model"])
            for r in results
            if "served_model" in r.generation_settings
        }
    )
    model["system_fingerprints"] = sorted(
        {
            str(r.generation_settings["system_fingerprint"])
            for r in results
            if "system_fingerprint" in r.generation_settings
        }
    )
    summary = summarize(questions, results)
    folder = write_report(
        results, summary, run_info, out_root, extra_files={"code.diff": diff} if diff else None
    )
    print()
    print(format_summary(summary))
    print(f"\nSaved results to {folder}")
    return 0


def format_result_line(result) -> str:
    if result.error:
        return f"{result.id} ERROR {result.error}"
    score = result.score
    mark = "PASS" if score.passed else "FAIL"
    should = "answered" if result.answerable else "refused"
    behaviour = "" if score.behaviour_correct else f" (should have {should})"
    parts = [f"{mark} {result.id} {result.status}{behaviour}"]
    if result.answerable:
        found = len(score.facts_found)
        parts.append(f"facts {found}/{found + len(score.facts_missing)}")
    if score.citations:
        supported = sum(c.supported for c in score.citations)
        parts.append(f"citations {supported}/{len(score.citations)} supported")
    if score.forbidden_found:
        parts.append(f"FORBIDDEN: {', '.join(score.forbidden_found)}")
    if score.facts_missing and result.answerable:
        parts.append(f"missing: {', '.join(score.facts_missing)}")
    parts.append(f"{result.seconds:.1f} s")
    return " | ".join(parts)


def format_summary(summary: dict) -> str:
    def part(key: str) -> str:
        value = summary[key]
        return f"{value['found']}/{value['total']}" if value["total"] else "n/a"

    width = max((len(name) for name in summary["passed_by_kind"]), default=0)
    return "\n".join(
        [
            f"Summary of {summary['questions']} question(s), {summary['errors']} error(s):",
            f"  Passed                {part('passed')}  "
            "(right behaviour, all required facts, no forbidden claim)",
            f"  Correct behaviour     {part('correct_behaviour')}  "
            f"(answered {part('answerable_answered')}, refused {part('unanswerable_refused')})",
            f"  Required facts        {part('required_facts')}  "
            f"(top passage alone: {part('baseline_required_facts')}; "
            f"passages shown first: {part('evidence_required_facts')})",
            f"  Forbidden claims      {summary['forbidden_claims']}",
            f"  Flagged for checking  wrong answers {part('wrong_answers_flagged')}, "
            f"correct answers {part('correct_answers_flagged')} "
            "(wrong = forbidden claim, correct = passed)",
            f"  Supported citations   {part('supported_citations')}  "
            f"(sentences without a citation: {summary['uncited_sentences']})",
            f"  Right section found   first: {part('retrieval_hit_at_1')}, "
            f"anywhere in the passages: {part('retrieval_hit_at_k')}, "
            f"all needed sections: {part('retrieval_all_at_k')}",
            f"  Time per question     median {summary['seconds_median']} s, "
            f"max {summary['seconds_max']} s "
            f"(passages shown after median {summary['search_seconds_median']} s)",
            f"  Passed by split       {_groups(summary['passed_by_split'])}",
            "  Passed by kind        (weakest first)",
            *(
                f"    {name:<{width}}  {value['found']}/{value['total']}"
                for name, value in summary["passed_by_kind"].items()
            ),
        ]
    )


def _groups(fractions: dict) -> str:
    return ", ".join(f"{name} {v['found']}/{v['total']}" for name, v in fractions.items())


def eval_provenance(settings: Settings, questions_path: Path, questions, service, code) -> dict:
    """Everything needed to reproduce an evaluation run (see evaluation/provenance.py)."""
    from opsmind.evaluation import provenance
    from opsmind.retrieval.chroma_store import INDEX_FORMAT

    store = getattr(service, "index_store", None)
    index = (
        provenance.index_identity(
            store.all_chunks(), collection=settings.collection_name, index_format=INDEX_FORMAT
        )
        if store is not None
        else {"available": False}
    )
    guard = getattr(getattr(service, "_generator", None), "payload_guard", None)
    # Every setting except secrets, so nothing that changes a run is left out.
    recorded_settings = json.loads(settings.model_dump_json(exclude={"llm_api_key"}))
    for name in ("ollama_url", "llm_base_url"):
        recorded_settings[name] = provenance.redact_url(recorded_settings[name])
    return {
        "version": provenance.PROVENANCE_VERSION,
        "code": code,
        "evaluator": provenance.evaluator_identity(),
        "benchmark": provenance.benchmark_identity(questions_path, questions),
        "index": index,
        "prompt": provenance.prompt_identity(settings.answer_style),
        "model": {
            "backend": settings.answer_backend,
            "name": answer_model_name(settings),
            "base_url": provenance.redact_url(
                settings.ollama_url
                if settings.answer_backend == "ollama"
                else settings.llm_base_url
            ),
        },
        "egress": {
            "sends_outside": sends_outside(settings),
            "allowed_classifications": list(settings.outside_allowed_classifications),
            "passages_not_cleared": getattr(guard, "denied_count", None),
        },
        "settings": recorded_settings,
        "environment": provenance.environment(),
    }


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def answer_model_name(settings: Settings) -> str:
    """The model that writes answers, with the host for hosted or remote models."""
    if settings.answer_backend == "ollama":
        if sends_outside(settings):
            from urllib.parse import urlparse

            return f"{settings.ollama_model} @ {urlparse(settings.ollama_url).hostname}"
        return settings.ollama_model
    from urllib.parse import urlparse

    return f"{settings.llm_model} @ {urlparse(settings.llm_base_url).hostname}"


def sends_outside(settings: Settings) -> bool:
    """Will passages leave this machine? Hosted APIs always; Ollama unless it is local."""
    from opsmind.security import is_local_url

    return settings.answer_backend != "ollama" or not is_local_url(settings.ollama_url)


def make_generator(settings: Settings, payload_guard=None):
    """The answer model chosen in the settings.

    A model outside this machine needs ``payload_guard`` (built from the index by
    ``load_answer_service``); without one the generator refuses to be created.
    """
    if settings.answer_backend == "ollama":
        from opsmind.generation.ollama import OllamaGenerator

        return OllamaGenerator(
            settings.ollama_model,
            base_url=settings.ollama_url,
            context_tokens=settings.ollama_context_tokens,
            timeout_seconds=settings.ollama_timeout_seconds,
            keep_alive=settings.ollama_keep_alive,
            payload_guard=payload_guard,
        )
    from opsmind.generation.base import GenerationError
    from opsmind.generation.openai_compatible import OpenAICompatibleGenerator

    # A third, coarse line of defence; the real checks are in opsmind.security.
    if "private" in {part.lower() for part in settings.documents_dir.parts}:
        raise GenerationError(
            f"Refusing to send passages from {settings.documents_dir} to a hosted model. "
            "Use OPSMIND_ANSWER_BACKEND=ollama for private documents."
        )
    if payload_guard is None:
        raise GenerationError(
            "A hosted model needs a payload guard built from the index; "
            "use load_answer_service (opsmind ask, chat or eval)."
        )
    key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else ""
    return OpenAICompatibleGenerator(
        settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=key,
        timeout_seconds=settings.llm_timeout_seconds,
        reasoning_effort=settings.llm_reasoning_effort or None,
        payload_guard=payload_guard,
    )


def load_answer_service(settings: Settings, top_k: int, *, use_cache: bool = True):
    """Open the index and load both models. Returns None if the index is empty."""
    import json

    from opsmind.generation.answer import AnswerService
    from opsmind.generation.cache import AnswerCache
    from opsmind.retrieval.embeddings import Embedder
    from opsmind.retrieval.retriever import Retriever

    store = open_store(settings)
    if len(store) == 0:
        print("The index is empty. Build it first with: opsmind index", file=sys.stderr)
        return None
    embedder = Embedder.load(settings.model_cache_dir)
    embedder.encode_one("warm-up")  # the first encoding is slow; do it before any question
    verifier = None
    if settings.verify_answers and settings.answer_style == "opsmind_cites":
        from opsmind.generation.verification import NliScorer

        verifier = NliScorer.load(settings.model_cache_dir)
        verifier.score([("warm-up", "warm-up")])
    guard = egress_check = None
    if sends_outside(settings):
        from opsmind.security import PayloadGuard, ProvenancePolicy

        allowed = settings.outside_allowed_classifications
        destination = answer_model_name(settings)
        guard = PayloadGuard.from_store(store, allowed)
        egress_check = ProvenancePolicy(allowed, destination=destination).check
        print(
            f"Passages go to {destination} only if classified {', '.join(allowed)} and "
            f"unchanged since indexing; {guard.denied_count} indexed passage(s) are not cleared."
        )
    generator = make_generator(settings, guard)
    cache = None
    if use_cache and settings.answer_cache:
        # Saved answers are reused only for this exact model and these settings.
        namespace = json.dumps(
            {
                "model": answer_model_name(settings),
                **generator.decoding_settings(settings.answer_max_tokens),
            },
            sort_keys=True,
        )
        cache = AnswerCache(settings.answer_cache_path, namespace=namespace)
    service = AnswerService(
        Retriever(store, embedder),
        generator,
        top_k=top_k,
        max_tokens=settings.answer_max_tokens,
        style=settings.answer_style,
        evidence_passages=settings.evidence_passages,
        evidence_min_score=settings.evidence_min_score,
        cache=cache,
        verifier=verifier,
        egress_check=egress_check,
    )
    service.index_store = store  # read by eval_provenance for the index fingerprint
    return service, generator


def ask_and_print(
    service, question: str, *, echo_question: bool = True, show_check_warnings: bool = False
) -> None:
    """Answer one question: show the best passages at once, then the answer as it is written."""
    started = perf_counter()
    first_text_at: list[float] = []

    def show_evidence(evidence, seconds: float) -> None:
        if evidence:
            print(f"Policy text (found in {seconds:.2f} s):")
            for source in evidence:
                print(format_hit(source.hit, label=source.label))
        else:
            print(f"Policy text: no passage closely matches this question ({seconds:.2f} s).\n")
        print(f"Answer:\n{INDENT}", end="", flush=True)

    def show(piece: str) -> None:
        if not first_text_at:
            first_text_at.append(perf_counter() - started)
        print(piece.replace("\n", "\n" + INDENT), end="", flush=True)

    if echo_question:
        print(f"Question: {question}\n")
    answer = service.answer(question, on_text=show, on_evidence=show_evidence)
    total = perf_counter() - started
    if answer.generation is None:
        print(answer.text, end="")
    print("\n")

    if answer.style == "opsmind_cites" and answer.cited_labels:
        print("With sources added by OpsMind:")
        print(textwrap.indent(answer.text, INDENT))
        print()
    status = answer.status.value
    if show_check_warnings:
        contradicted = set(answer.contradicted_sentences)
        for sentence in answer.unsupported_sentences:
            if sentence in contradicted:
                print(f"{INDENT}!! Contradicts the policy text: {sentence}")
            else:
                print(f"{INDENT}! Not confirmed by the passages, check it: {sentence}")
        if answer.unsupported_sentences:
            print()
        print(f"Status: {status} ({STATUS_NOTES[status]})")
    elif status in CHECKED_STATUSES:
        print(f"Status: {CHECK_OFF_NOTE}")
    else:
        print(f"Status: {status} ({STATUS_NOTES[status]})")
    g = answer.generation
    if g is not None and answer.from_cache:
        print(
            f"Time: {total:.2f} s in total | answer reused from an earlier identical question "
            f"(it first took {g.seconds:.1f} s; {g.model})"
        )
    elif g is not None:
        first = f"first words after {first_text_at[0]:.1f} s | " if first_text_at else ""
        print(
            f"Time: {total:.1f} s in total | passages after {answer.search_seconds:.2f} s | "
            f"{first}model: loading {g.load_seconds:.1f} s, "
            f"reading {g.prompt_tokens} tokens {g.prompt_seconds:.1f} s, "
            f"writing {g.output_tokens} tokens {g.output_seconds:.1f} s ({g.model})"
        )
    print("\nSources given to the model:")
    shown = {source.label for source in answer.evidence}
    for source in answer.sources:
        mark = "cited" if source.label in answer.cited_labels else "not cited"
        if source.label in shown:
            print(format_hit(source.hit, label=f"{source.label}, {mark}", body=False))
        else:
            print(format_hit(source.hit, label=f"{source.label}, {mark}"))


def open_store(settings: Settings):
    from opsmind.retrieval.chroma_store import ChromaVectorStore
    from opsmind.retrieval.embeddings import MODEL_NAME, MODEL_REVISION

    return ChromaVectorStore(
        settings.index_dir,
        embedding_model=MODEL_NAME,
        embedding_revision=MODEL_REVISION,
        collection_name=settings.collection_name,
    )


def format_hit(hit: SearchHit, *, label: str | None = None, body: bool = True) -> str:
    chunk = hit.chunk
    header = (
        f"[{label or hit.rank}] score {hit.score:.3f} | {_document_name(chunk)} | {chunk.section}"
    )
    if not body:
        return f"{header} (shown above)"
    return f"{header}\n{textwrap.indent(chunk.text.strip(), INDENT)}\n"


def _document_name(chunk) -> str:
    name = f"{chunk.document_id} v{chunk.version}"
    return f"{chunk.title} ({name})" if chunk.title else name


if __name__ == "__main__":
    raise SystemExit(main())
