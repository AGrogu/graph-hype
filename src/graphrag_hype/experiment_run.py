import time
from collections.abc import Callable
from pathlib import Path

from graphrag_hype.experiment import ExperimentError, REFUSAL, answer_messages, fingerprint, read_json, write_json
from graphrag_hype.gateway import Gateway, Message

REQUESTS_PER_MINUTE = 20
TOKENS_PER_MINUTE = 100_000
WINDOW_SECONDS = 60
REQUEST_INTERVAL = 3.2


def load_run(path: Path, plan: dict) -> dict:
    plan_id = fingerprint(plan)
    if not path.exists():
        return {"plan_id": plan_id, "answers": {}}
    run = read_json(path)
    if run.get("plan_id") != plan_id or not isinstance(run.get("answers"), dict):
        raise ExperimentError(f"Файл {path} относится к другому плану. Укажите отдельный файл результатов.")
    return run


def reserve_request(path: Path, messages: list[Message], max_output_tokens: int) -> list:
    reserved = sum(len(message["content"].encode("utf-8")) for message in messages) + 256 + max_output_tokens
    if reserved > TOKENS_PER_MINUTE:
        raise ExperimentError("Контекст превышает минутный лимит эксперимента.")
    events = read_json(path)["requests"] if path.is_file() else []
    while True:
        now = time.time()
        events = [event for event in events if now - event["start"] < WINDOW_SECONDS]
        wait = events[-1]["start"] + REQUEST_INTERVAL - now if events else 0
        if len(events) >= REQUESTS_PER_MINUTE or sum(event["tokens"] for event in events) + reserved > TOKENS_PER_MINUTE:
            wait = max(wait, events[0]["start"] + WINDOW_SECONDS - now)
        if wait > 0:
            time.sleep(min(wait, WINDOW_SECONDS))
            continue
        events.append({"start": now, "tokens": reserved})
        write_json(path, {"requests": events})
        return events


def run_experiment(
    plan: dict,
    results: Path,
    *,
    max_requests: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> tuple[int, int]:
    import fcntl

    results.parent.mkdir(parents=True, exist_ok=True)
    lock_path = results.parent / ".gateway.lock"
    with lock_path.open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ExperimentError("В этой папке уже выполняется другой прогон учебного шлюза.") from error
        return run_locked(plan, results, max_requests, on_progress)


def run_locked(
    plan: dict,
    results: Path,
    max_requests: int | None,
    on_progress: Callable[[int, int], None] | None,
) -> tuple[int, int]:
    run = load_run(results, plan)
    recorded = run["answers"]
    total = sum(len(variants) for variants in plan["cases"].values())
    quota_path = results.parent / ".gateway-quota.json"
    requests = 0
    gateway = None
    for question_id, variants in plan["cases"].items():
        for variant_id, case in variants.items():
            case_id = f"{question_id}/{variant_id}"
            if case_id in recorded:
                continue
            context = case["context"]
            if context:
                if max_requests is not None and requests >= max_requests:
                    return len(recorded), total
                if gateway is None:
                    gateway = Gateway()
                messages = answer_messages(plan["questions"][question_id]["text"], context)
                max_tokens = plan["max_output_tokens"]
                events = reserve_request(quota_path, messages, max_tokens)
                completion = gateway.complete(messages, max_tokens=max_tokens)
                requests += 1
                answer = {
                    "text": completion.text,
                    "input_tokens": completion.input_tokens,
                    "output_tokens": completion.output_tokens,
                    "gateway": True,
                }
                if completion.input_tokens is not None and completion.output_tokens is not None:
                    actual = completion.input_tokens + completion.output_tokens
                    if actual > events[-1]["tokens"]:
                        events[-1]["tokens"] = actual
                        write_json(quota_path, {"requests": events})
            else:
                answer = {"text": REFUSAL, "input_tokens": 0, "output_tokens": 0, "gateway": False}
            recorded[case_id] = answer
            write_json(results, run)
            if on_progress and (len(recorded) % 10 == 0 or len(recorded) == total):
                on_progress(len(recorded), total)
    return len(recorded), total
