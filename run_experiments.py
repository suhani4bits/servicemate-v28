"""Experiment runner.

Runs groups of test cases ("suites") against the agent, scores every case, and writes
  logs/servicemate_run.jsonl   one line per model call, tool call and event (the evidence log)
  results/experiments.json     one record per case: pass/fail, reply, calls, tokens
Then run  python3 scripts/summarize_results.py  to get the tables for the report.

  python3 run_experiments.py --list
  python3 run_experiments.py --suites V2_FEW_HARD,V2_ZERO_HARD --repeat 3 --pause 2
  python3 run_experiments.py --suites SECONDARY_MODEL_HARD --append     # add to the same log and results file

Without --append the log and results file are replaced, so the first run of a final session starts clean.
A case passes when the expected keyword is in the reply AND every expected_db check holds.
"""
import argparse
import json
import os
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from src.agent import ServiceMateAgent
from src.db import DB_PATH, init_db
from src.logger import TelemetryLogger, environment_snapshot
from src.memory import MemoryManager
from src.tools import GroomingTools

LOG_PATH = os.path.join("logs", "servicemate_run.jsonl")
RESULTS_PATH = os.path.join("results", "experiments.json")
TEST_DATA_PATH = os.path.join("data", "test_data.json")
HARD_CATEGORIES = {"missing_details", "multi_intent", "business_rule_refusal"}


def select_cases(all_cases: List[Dict[str, Any]], subset: str) -> List[Dict[str, Any]]:
    if subset == "hard":
        return [c for c in all_cases if c["category"] in HARD_CATEGORIES]
    if subset == "multistep":
        return [c for c in all_cases if c["category"].startswith("multi_step")]
    return list(all_cases)


def build_suites(primary_model: str, secondary_model: str) -> Dict[str, Tuple[str, Dict[str, Any]]]:
    """name -> (case subset, agent settings). Suites that are compared with each other use the same subset."""
    base = dict(model_name=primary_model, prompt_version="v2", prompting_mode="few_shot", mode="react", temperature=0.0)
    return {
        "FINAL_V2_REACT": ("all", dict(base)),
        # prompt version x prompting mode, same hard cases (Task 2a, 2b)
        "V1_FEW_HARD": ("hard", dict(base, prompt_version="v1")),
        "V1_ZERO_HARD": ("hard", dict(base, prompt_version="v1", prompting_mode="zero_shot")),
        "V2_FEW_HARD": ("hard", dict(base)),
        "V2_ZERO_HARD": ("hard", dict(base, prompting_mode="zero_shot")),
        # ReAct against the one-step baseline, same multi-step cases (Task 3c)
        # Task 3(c) - Compare ReAct and linear orchestration on the same multi-step subset.
        "REACT_MULTISTEP": ("multistep", dict(base)),
        "LINEAR_MULTISTEP": ("multistep", dict(base, mode="linear_baseline")),
        # second model, compared with V2_FEW_HARD (Task 5a)
        "SECONDARY_MODEL_HARD": ("hard", dict(base, model_name=secondary_model)),
        # generation temperature, compared with V2_FEW_HARD (Task 2d)
        "TEMP_0_3_HARD": ("hard", dict(base, temperature=0.3)),
        "TEMP_0_7_HARD": ("hard", dict(base, temperature=0.7)),
    }


def check_expected_db(db_path: str, expected: Optional[List[Dict[str, Any]]]) -> List[str]:
    """Run each {"sql": ..., "equals": ...} check against the database; return the failures (empty list = all hold)."""
    failures: List[str] = []
    conn = sqlite3.connect(db_path)
    try:
        for item in expected or []:
            try:
                row = conn.execute(item["sql"]).fetchone()
            except sqlite3.Error as exc:
                failures.append(f"{item['sql']} -> SQL error: {exc}")
                continue
            value = row[0] if row else None
            if str(value) != str(item["equals"]):
                failures.append(f"{item['sql']} -> {value!r}, expected {item['equals']!r}")
    finally:
        conn.close()
    return failures


def read_log_since(log_path: str, offset: int, test_case_id: str) -> List[Dict[str, Any]]:
    """Log lines written after `offset` that belong to one test case."""
    rows: List[Dict[str, Any]] = []
    with open(log_path, "rb") as f:
        f.seek(offset)
        text = f.read().decode("utf-8")
    for line in text.splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if rec.get("test_case_id") == test_case_id:
            rows.append(rec)
    return rows


# Task 3(c): Aggregate logged calls, token counts and latency to compare orchestration cost.
def case_usage(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    llm = [r for r in rows if r["event_type"] == "llm_call"]
    ok = [r for r in llm if r["payload"]["status"] == "SUCCESS"]
    return {
        "llm_calls": len(llm),
        "llm_failed_calls": len(llm) - len(ok),
        "prompt_tokens": sum(r["payload"]["prompt_tokens"] for r in llm),
        "completion_tokens": sum(r["payload"]["completion_tokens"] for r in llm),
        "thinking_tokens": sum(r["payload"].get("thinking_tokens", 0) for r in llm),
        "latency_ms_sum": round(sum(r["payload"]["latency_ms"] for r in llm), 1),
        "tool_calls": sum(1 for r in rows if r["event_type"] == "tool_call"),
    }


def run_case(tc: Dict[str, Any], label: str, repeat: int, agent_kwargs: Dict[str, Any], db_path: str,
             logger: TelemetryLogger, pause: float = 0.0) -> Dict[str, Any]:
    test_case_id = f"{label}@r{repeat}:{tc['id']}"
    # Task 3(d): Enable simulated storage failure for cases that request it.
    tools = GroomingTools(db_path=db_path, simulate_db_error=tc.get("simulate_db_error", False))

    def new_agent() -> ServiceMateAgent:
        return ServiceMateAgent(logger=logger, memory=MemoryManager(db_path=db_path), tools=tools, **agent_kwargs)

    agent = new_agent()
    offset = os.path.getsize(logger.log_path) if os.path.exists(logger.log_path) else 0
    replies: List[str] = []
    for turn in tc["turns"]:
        # Task 3(d) - Recreate the agent to exercise recovery from persisted SQLite state.
        if turn == "__SIMULATE_RESTART__":       # a new agent object reloads everything from SQLite
            # Task 3(d): Replace the agent object while retaining the database and session ID; this is not a full process restart.
            agent = new_agent()
            continue
        out = agent.handle_turn(
            session_id=f"{label}@r{repeat}_{tc['session_id']}", account_id=tc["account_id"], member_id=tc["member_id"],
            session_date=tc["date"], user_message=turn, test_case_id=test_case_id,
        )
        replies.append(out["reply"])
        if pause:
            time.sleep(pause)

    keyword = tc["expected_keyword"].lower()
    checked = replies if tc.get("keyword_scope") == "any" else replies[-1:]
    # Task 3(c): Match the expected keyword in the configured reply scope; this is a proxy for response correctness.
    keyword_ok = any(keyword in r.lower() for r in checked)
    # Task 3(c,d) - Check actual database outcomes as well as response keywords.
    db_failures = check_expected_db(db_path, tc.get("expected_db"))
    # Task 3(c): A case passes only if its keyword check and all configured database assertions pass.
    record = {
        "case_id": tc["id"], "category": tc["category"], "label": label, "repeat": repeat,
        "passed": keyword_ok and not db_failures, "keyword_ok": keyword_ok, "db_ok": not db_failures,
        "db_failures": db_failures, "expected_keyword": tc["expected_keyword"],
        "last_reply": replies[-1] if replies else "", "messages": len(replies),
    }
    record.update(case_usage(read_log_since(logger.log_path, offset, test_case_id)))
    return record


def run_suite(label: str, subset: str, cases: List[Dict[str, Any]], agent_kwargs: Dict[str, Any], repeat: int,
              logger: TelemetryLogger, db_path: str = DB_PATH, pause: float = 0.0) -> Dict[str, Any]:
    init_db(db_path=db_path, reset=True)
    config = ServiceMateAgent(logger=logger, memory=MemoryManager(db_path=db_path), **agent_kwargs).config_snapshot()
    logger.log_run_config(f"{label}@r{repeat}", dict(config, suite=label, repeat=repeat, subset=subset, n_cases=len(cases)))
    started = time.time()
    results = []
    for tc in cases:
        if not tc["category"].startswith("multi_session"):     # multi-session cases continue from the previous case's data
            init_db(db_path=db_path, reset=True)
        results.append(run_case(tc, label, repeat, agent_kwargs, db_path, logger, pause))
    return {"label": label, "repeat": repeat, "subset": subset, "config": config,
            "seconds": round(time.time() - started, 1), "cases": results}


def run_summary_line(run: Dict[str, Any]) -> str:
    cases = run["cases"]
    return "%-22s r%d | passed %2d/%-2d | keyword only %2d | db checks failed %2d | model calls %3d | tokens in/out %d/%d" % (
        run["label"], run["repeat"], sum(c["passed"] for c in cases), len(cases), sum(c["keyword_ok"] for c in cases),
        sum(not c["db_ok"] for c in cases), sum(c["llm_calls"] for c in cases),
        sum(c["prompt_tokens"] for c in cases), sum(c["completion_tokens"] for c in cases))


def save_results(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run ServiceMate experiment suites")
    parser.add_argument("--suites", default="all", help="comma separated suite names, or 'all'")
    parser.add_argument("--repeat", type=int, default=1, help="repeat each suite N times (the model varies between runs)")
    parser.add_argument("--pause", type=float, default=0.0, help="seconds to wait after every message (rate limits)")
    parser.add_argument("--append", action="store_true", help="keep the existing log and results and add to them")
    parser.add_argument("--allow-same-model", action="store_true", help="run SECONDARY_MODEL_HARD even if it equals PRIMARY_MODEL")
    parser.add_argument("--db", default=DB_PATH, help="database file the experiments reset and use")
    parser.add_argument("--log", default=LOG_PATH)
    parser.add_argument("--results", default=RESULTS_PATH)
    parser.add_argument("--list", action="store_true", help="list the suites and exit")
    args = parser.parse_args(argv)

    load_dotenv()
    primary = os.getenv("PRIMARY_MODEL", "gemini-3.5-flash-lite")
    secondary = os.getenv("SECONDARY_MODEL", primary)
    suites = build_suites(primary, secondary)
    if args.list:
        for name, (subset, kw) in suites.items():
            print("%-22s subset=%-9s model=%s prompt=%s/%s mode=%s temperature=%s" % (
                name, subset, kw["model_name"], kw["prompt_version"], kw["prompting_mode"], kw["mode"], kw["temperature"]))
        return 0
    if not os.getenv("GEMINI_API_KEY"):
        print("GEMINI_API_KEY is not set (copy .env.example to .env).", file=sys.stderr)
        return 2

    names = list(suites) if args.suites == "all" else [n.strip() for n in args.suites.split(",") if n.strip()]
    unknown = [n for n in names if n not in suites]
    if unknown:
        print("Unknown suite(s): %s. Use --list." % ", ".join(unknown), file=sys.stderr)
        return 2
    if "SECONDARY_MODEL_HARD" in names and secondary == primary and not args.allow_same_model:
        print("SECONDARY_MODEL equals PRIMARY_MODEL (%s): skipping SECONDARY_MODEL_HARD, it would not be a model comparison." % primary)
        names.remove("SECONDARY_MODEL_HARD")

    if not args.append:
        for path in (args.log, args.results):
            if os.path.exists(path):
                os.remove(path)
    logger = TelemetryLogger(log_path=args.log)
    with open(TEST_DATA_PATH, "r", encoding="utf-8") as f:
        all_cases = json.load(f)

    data: Dict[str, Any] = {"environments": [], "runs": []}
    if args.append and os.path.exists(args.results):
        with open(args.results, "r", encoding="utf-8") as f:
            data = json.load(f)
    environment = environment_snapshot()
    environment["primary_model"], environment["secondary_model"] = primary, secondary
    if environment["git_uncommitted_changes"]:
        print("Warning: there are uncommitted changes. For the final log, commit first: the log records the commit hash.")
    data["environments"].append(environment)
    logger.log_event("run_start", "-", "-", "-", environment)
    save_results(args.results, data)

    for name in names:
        subset, kwargs = suites[name]
        cases = select_cases(all_cases, subset)
        for repeat in range(1, args.repeat + 1):
            run = run_suite(name, subset, cases, kwargs, repeat, logger, db_path=args.db, pause=args.pause)
            data["runs"].append(run)
            save_results(args.results, data)          # saved after every run, so an interrupted session keeps its results
            print(run_summary_line(run), flush=True)
    print("\nLog: %s\nResults: %s\nNext: python3 scripts/summarize_results.py" % (args.log, args.results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
