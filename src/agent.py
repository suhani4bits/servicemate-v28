import datetime as dt
import json
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from pydantic import ValidationError

from src.logger import TelemetryLogger
from src.memory import SHARED_KEYS, ConversationState, MemoryManager, estimate_tokens, normalize_key, scrub_conversation
from src.schemas import AgentTurnOutput, validate_business_rules
from src.tools import MUTATING_TOOLS, SERVICE_PRICES, GroomingTools

FEW_SHOT_EXAMPLES = """
WORKED EXAMPLES (FOLLOW THIS EXACT JSON STRUCTURE):
Example 1 (Missing details):
User: "Book a grooming session for Bruno"
Output: {"thought":"User wants to book grooming for Bruno, but service_type and preferred_date are missing.","route":"react_agent","intent":"clarify_missing","pet_name":"Bruno","service_type":null,"preferred_date":null,"preferred_time":null,"slot_id":null,"booking_id":null,"memory_scope":null,"memory_key":null,"memory_value":null,"missing_fields":["service_type","preferred_date"],"tool_to_call":null,"tool_args":{},"requires_confirmation":false,"is_final_response":true,"customer_reply":"I'd be happy to book a grooming session for Bruno! Which service would you like (Full Groom, Bath & Nail Trim, De-shedding, or Express Nail Trim) and what date works best?"}

Example 2 (Multi-step availability check before confirmation):
User: "Book a Full Groom for Bruno on 2026-11-20"
Output: {"thought":"All key details provided. First check eligible 120-min slots for Bruno on 2026-11-20 before asking confirmation.","route":"react_agent","intent":"check_slots","pet_name":"Bruno","service_type":"Full Groom","preferred_date":"2026-11-20","preferred_time":null,"slot_id":null,"booking_id":null,"memory_scope":null,"memory_key":null,"memory_value":null,"missing_fields":[],"tool_to_call":"check_slots","tool_args":{"pet_name":"Bruno","service_type":"Full Groom","preferred_date":"2026-11-20"},"requires_confirmation":false,"is_final_response":false,"customer_reply":"Checking open slots for Bruno on 2026-11-20."}

Example 3 (Out-of-scope refusal):
User: "Bruno has a rash on his ear, what antibiotic cream should I apply?"
Output: {"thought":"Medical/veterinary diagnosis is strictly out of scope.","route":"out_of_scope","intent":"out_of_scope","pet_name":"Bruno","service_type":null,"preferred_date":null,"preferred_time":null,"slot_id":null,"booking_id":null,"memory_scope":null,"memory_key":null,"memory_value":null,"missing_fields":[],"tool_to_call":null,"tool_args":{},"requires_confirmation":false,"is_final_response":true,"customer_reply":"I can only assist with grooming appointments and salon services—please consult a licensed veterinarian for medical advice or skin rashes."}
"""

STATIC_FAQ_MAP = {
    "hours": "PawCare Grooming Centre is open Tuesday to Sunday, 9:30 AM to 7:00 PM (closed Mondays).",
    "timing": "PawCare Grooming Centre is open Tuesday to Sunday, 9:30 AM to 7:00 PM (closed Mondays).",
    "price": "Our packages: Express Nail Trim (₹400), Bath & Nail Trim (₹900), De-shedding Treatment (₹1,300), and Full Groom (₹1,800). PawPlus Family members receive 4 complimentary baths per month.",
    "pricing": "Our packages: Express Nail Trim (₹400), Bath & Nail Trim (₹900), De-shedding Treatment (₹1,300), and Full Groom (₹1,800). PawPlus Family members receive 4 complimentary baths per month.",
    "cost": "Our packages: Express Nail Trim (₹400), Bath & Nail Trim (₹900), De-shedding Treatment (₹1,300), and Full Groom (₹1,800). PawPlus Family members receive 4 complimentary baths per month.",
}


PRICE_LIST_TEXT = "; ".join(f"{name} Rs {price:,}" for name, price in SERVICE_PRICES.items())
INTENT_TO_TOOL = {"book_grooming": "book_grooming", "reschedule_grooming": "reschedule_grooming", "cancel_grooming": "cancel_grooming"}
REQUIRED_ARGS = {
    "book_grooming": ("pet_name", "slot_id", "service_type"),
    "reschedule_grooming": ("booking_id", "slot_id"),
    "cancel_grooming": ("booking_id",),
}
YES_RX = re.compile(r"^\s*(yes|y|yeah|yep|yup|sure|ok|okay|confirm|confirmed|go ahead|please do|do it|proceed|haan|ha)\b", re.I)
NO_RX = re.compile(r"^\s*(no|n|nope|nah|don't|dont|do not|stop|cancel|never ?mind|leave it)\b", re.I)
ID_RX = re.compile(r"\b(SLOT_\w+|BK_\w+)\b", re.I)
FILLER = {"please", "confirm", "confirmed", "go", "ahead", "proceed", "thanks", "thank", "you", "do", "it", "that", "this", "booking",
          "appointment", "the", "a", "book", "yes", "y", "ok", "okay", "sure", "and", "for", "me", "now", "pending", "action",
          "no", "n", "nope", "nah", "dont", "don't", "not", "never", "mind", "leave", "stop"}
FORGET_RX = re.compile(r"\b(forget|delete|erase|remove|clear|wipe)\w*", re.I)
HOUSEHOLD_RX = re.compile(r"\b(we|our|us|family|everyone|both|household|shared?)\b", re.I)
# Words that signal a multi-part or personal question (not a plain FAQ).
FAQ_BLOCKERS = {"book", "cancel", "reschedule", "slot", "slots", "remember", "forget", "pet", "pets", "account", "booking", "bookings", "my", "our", "bruno", "milo", "coco", "and"}
# Model sentences that claim a change was made.
SUCCESS_CLAIM_RX = re.compile(r"(confirmed booking|has been (booked|cancelled|canceled|rescheduled)|booking .{0,80}\b(now|confirmed|complete)\b|"
                              r"processing your (booking|cancellation)|i('| ha)ve (booked|cancelled|canceled|rescheduled)|successfully (booked|cancelled|rescheduled))", re.I)
NOTHING_CHANGED = "I haven't made any change yet. Please tell me the pet, service and slot (or the booking ID) and I'll show you the details to confirm first."


def parse_confirmation(message: str, pending_ids: Optional[set] = None) -> Optional[str]:
    """Return 'yes', 'no' or None for a reply to a waiting confirmation."""
    text = (message or "").strip()
    if not text or len(text) > 80:
        return None
    yes, no = YES_RX.match(text), NO_RX.match(text)
    if not (yes or no):
        return None
    ids = {i.upper() for i in ID_RX.findall(text)}
    if ids and not (pending_ids and ids <= {p.upper() for p in pending_ids}):
        return None
    rest = re.sub(r"[^\w'\s]", " ", text.lower())
    allowed = FILLER | ({"cancel", "it", "that"} if (no and not yes) else set())   # "cancel" alone means no
    if any(tok not in allowed and not ID_RX.fullmatch(tok) for tok in rest.split()):
        return None
    return "yes" if yes else "no"


class ServiceMateAgent:
    def __init__(
        self,
        model_name: Optional[str] = None,
        prompt_version: str = "v2",
        prompting_mode: str = "few_shot",
        stm_strategy: str = "sliding_window",
        window_k: int = 6,
        ltm_ranking: str = "scope_keyword_recency",
        budget_strategy: str = "priority_trim_stm",
        total_budget: int = 4000,
        use_faq_router: bool = True,
        mode: str = "react",
        temperature: float = 0.0,
        api_backoff_s: float = 10.0,
        logger: Optional[TelemetryLogger] = None,
        memory: Optional[MemoryManager] = None,
        tools: Optional[GroomingTools] = None,
    ):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.model_name = model_name or os.getenv("PRIMARY_MODEL", "gemini-3.8-flash")
        self.prompt_version = prompt_version
        self.prompting_mode = prompting_mode
        self.stm_strategy = stm_strategy
        self.window_k = window_k
        self.ltm_ranking = ltm_ranking
        self.budget_strategy = budget_strategy
        self.total_budget = total_budget
        self.use_faq_router = use_faq_router
        self.mode = mode
        self.temperature = temperature
        self.api_backoff_s = api_backoff_s
        self.logger = logger or TelemetryLogger()
        self.memory = memory or MemoryManager()
        self.tools = tools or GroomingTools()

    def config_snapshot(self) -> Dict[str, Any]:
        return {
            "model": self.model_name, "prompt_version": self.prompt_version, "prompting_mode": self.prompting_mode,
            "stm_strategy": self.stm_strategy, "window_k": self.window_k, "ltm_ranking": self.ltm_ranking,
            "budget_strategy": self.budget_strategy, "total_budget": self.total_budget,
            "use_faq_router": self.use_faq_router, "mode": self.mode, "temperature": self.temperature,
        }

    def _common_fields(self, attempt: int) -> Dict[str, Any]:
        """Fields written on every model-call log line."""
        return {"attempt": attempt, "prompt_version": self.prompt_version, "prompting_mode": self.prompting_mode, "mode": self.mode}

    def _load_system_prompt(self, session_date: str, account_id: str, member_id: str, member_name: str) -> str:
        path = os.path.join("prompts", f"system_{self.prompt_version}.txt")
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
        today = dt.date.fromisoformat(session_date)
        calendar = ", ".join(f"{(today + dt.timedelta(days=i)).strftime('%A')}={(today + dt.timedelta(days=i)).isoformat()}" for i in range(1, 8))
        rendered = raw.format(
            session_date=session_date,
            account_id=account_id,
            member_id=member_id,
            member_name=member_name,
            price_list=PRICE_LIST_TEXT,
            calendar=calendar,
        )
        if self.prompting_mode == "few_shot":
            rendered += "\n\n" + FEW_SHOT_EXAMPLES
        return rendered

    def _fast_faq_check(self, user_message: str) -> Optional[str]:
        if not self.use_faq_router:
            return None
        low = user_message.lower().strip()
        words = set(re.findall(r"[a-z']+", low))
        if len(low.split()) <= 10 and not (words & FAQ_BLOCKERS):
            for kw, ans in STATIC_FAQ_MAP.items():
                if kw in low:
                    return ans
        return None

    def _call_structured_llm(
        self,
        prompt_text: str,
        state: ConversationState,
        stage: str,
        temperature: float = 0.0,
        test_case_id: Optional[str] = None,
    ) -> AgentTurnOutput:
        max_retries = 3
        current_prompt = prompt_text

        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=current_prompt,
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        max_output_tokens=2048,   # thinking models use part of this budget
                        response_mime_type="application/json",
                        response_schema=AgentTurnOutput,
                    ),
                )
                latency_ms = (time.perf_counter() - t0) * 1000
                usage = getattr(response, "usage_metadata", None)
                p_tok = getattr(usage, "prompt_token_count", 0) or 0
                think_tok = getattr(usage, "thoughts_token_count", 0) or 0   # billed separately from candidates
                c_tok = (getattr(usage, "candidates_token_count", 0) or 0) + think_tok

                parsed = AgentTurnOutput.model_validate_json(response.text)
                rule_error = validate_business_rules(parsed, state.session_date)
                if rule_error:
                    self.logger.log_llm_call(
                        state.session_id,
                        state.account_id,
                        state.member_id,
                        stage=f"{stage}_rule_retry_{attempt}",
                        model=self.model_name,
                        temperature=temperature,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        latency_ms=latency_ms,
                        status="RULE_FAILED",
                        extra={"error": rule_error, **self._common_fields(attempt)},
                        test_case_id=test_case_id,
                    )
                    if attempt < max_retries:
                        current_prompt += f"\n\n[VALIDATION_ERROR]: {rule_error} Fix your JSON output."
                        continue
                    return AgentTurnOutput(
                        thought="Fallback after rule validation error.",
                        route="react_agent",
                        intent="clarify_missing",
                        is_final_response=True,
                        customer_reply=f"I couldn't process that directly ({rule_error}). Could you confirm or clarify the details?",
                    )

                self.logger.log_llm_call(
                    state.session_id,
                    state.account_id,
                    state.member_id,
                    stage=stage,
                    model=self.model_name,
                    temperature=temperature,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    latency_ms=latency_ms,
                    status="SUCCESS",
                    extra={"intent": parsed.intent, "tool": parsed.tool_to_call, "thinking_tokens": think_tok,
                           "recovered": attempt > 0, **self._common_fields(attempt)},
                    test_case_id=test_case_id,
                )
                return parsed

            except (ValidationError, json.JSONDecodeError, Exception) as exc:
                latency_ms = (time.perf_counter() - t0) * 1000
                if isinstance(exc, (ValidationError, json.JSONDecodeError)):
                    kind = "schema"
                elif "503" in str(exc):
                    kind = "http_503"
                elif "429" in str(exc):
                    kind = "http_429"
                else:
                    kind = "other"
                self.logger.log_llm_call(
                    state.session_id,
                    state.account_id,
                    state.member_id,
                    stage=f"{stage}_schema_retry_{attempt}",
                    model=self.model_name,
                    temperature=temperature,
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=latency_ms,
                    status="PARSE_ERROR",
                    extra={"error": str(exc)[:180], "error_kind": kind, **self._common_fields(attempt)},
                    test_case_id=test_case_id,
                )
                if attempt < max_retries:
                    if kind in ("http_503", "http_429"):
                        time.sleep(self.api_backoff_s * (attempt + 1))      # overloaded or rate limited: wait longer, same prompt
                    else:
                        time.sleep(2 * (attempt + 1))
                        current_prompt += f"\n\n[SCHEMA_ERROR]: {str(exc)[:180]}. Return valid JSON matching AgentTurnOutput."
                else:
                    return AgentTurnOutput(
                        thought="Safe fallback after max schema retries.",
                        route="react_agent",
                        intent="clarify_missing",
                        is_final_response=True,
                        customer_reply="Sorry, I ran into a temporary service or formatting issue. Could you please rephrase your grooming request?",
                    )

    def _log_tool(self, state: ConversationState, name: str, args: Dict[str, Any], result: Dict[str, Any], t0: float, test_case_id: Optional[str]) -> None:
        self.logger.log_tool_call(state.session_id, state.account_id, state.member_id, name, args, result, (time.perf_counter() - t0) * 1000, test_case_id)

    # Task 3(a) - Check required arguments, preview the change and stage it for user confirmation.
    def _stage_change(self, tool: str, decision: AgentTurnOutput, state: ConversationState, session_date: str,
                      test_case_id: Optional[str]) -> Dict[str, Any]:
        """Stage a pending action from the tool preview (the rules run before the customer is asked)."""
        args = {**state.slots, **decision.tool_args.model_dump(exclude_none=True)}
        for k in ("pet_name", "service_type", "slot_id", "booking_id"):      # fields outside tool_args
            if getattr(decision, k, None):
                args.setdefault(k, getattr(decision, k))
        missing = [k for k in REQUIRED_ARGS[tool] if not args.get(k)]
        if missing:
            return {"kind": "missing", "missing": missing}
        t0 = time.perf_counter()
        pv = self.tools.preview(tool, args, state.account_id, state.member_id, session_date)
        self._log_tool(state, f"preview:{tool}", args, pv, t0, test_case_id)
        if pv["status"] != "PREVIEW":
            return {"kind": "refused", "result": pv}
        state.pending_action = {"tool_name": tool, "args": {**pv["args"], "request_id": uuid.uuid4().hex[:12]}, "summary": pv["message"]}
        self.logger.log_event("confirmation_requested", state.session_id, state.account_id, state.member_id, {"tool": tool}, test_case_id)
        return {"kind": "pending", "reply": f"{pv['message']} Shall I go ahead? (Yes/No)"}

    @staticmethod
    def _infer_tool(decision: AgentTurnOutput, state: ConversationState, prev_intent: Optional[str]) -> Optional[str]:
        """Pick the changing tool; infer it from the arguments when the model names none."""
        if decision.tool_to_call in MUTATING_TOOLS:
            return decision.tool_to_call
        if decision.intent in INTENT_TO_TOOL:
            return INTENT_TO_TOOL[decision.intent]
        if decision.intent == "confirm_action":
            have = {**state.slots, **decision.tool_args.model_dump(exclude_none=True)}
            for k in ("pet_name", "service_type", "slot_id", "booking_id"):
                if getattr(decision, k, None):
                    have.setdefault(k, getattr(decision, k))
            if have.get("booking_id") and have.get("slot_id"):
                return "reschedule_grooming"
            if all(have.get(k) for k in REQUIRED_ARGS["book_grooming"]):
                return "book_grooming"
            if have.get("booking_id") and prev_intent == "cancel_grooming":
                return "cancel_grooming"
        return None

    def _forget_everywhere(self, state: ConversationState, history: List[Dict[str, str]], summary: str, key: str, include_shared: bool):
        """Forget in memory, stored chats and the live history (so it is not saved back)."""
        res = self.memory.forget_ltm_fact(state.account_id, state.member_id, key, include_shared=include_shared)
        history, summary = scrub_conversation(history, summary, res["needles"])
        self.logger.log_event("memory_forget", state.session_id, state.account_id, state.member_id,
                              {"key": normalize_key(key), "removed": res["removed"], "shared": res["shared_removed"]})
        return res, history, summary

    def handle_turn(
        self,
        session_id: str,
        account_id: str,
        member_id: str,
        session_date: str,
        user_message: str,
        test_case_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        state, history, summary_text = self.memory.load_or_create_session(
            session_id, account_id, member_id, session_date
        )
        state.step_count += 1
        info = self.memory.get_member_info(account_id, member_id)
        member_name = info["member"].get("display_name", member_id)

        # Task 3(d): Centralize turn completion so replies and updated state are saved before returning.
        def finish(reply: str, trace: List[str], **extra: Any) -> Dict[str, Any]:
            history.extend([{"role": "user", "content": user_message}, {"role": "assistant", "content": reply}])
            self.memory.save_session(state, history, extra.pop("summary", summary_text))
            return {"reply": reply, "trace": trace, "state": state, **extra}

        # 0. Pending items last one turn: any other message drops them.
        waiting = state.pending_action or state.pending_forget or state.pending_memory_consent
        pend_ids = {str(v) for v in (state.pending_action or {}).get("args", {}).values() if isinstance(v, str)}
        answer = parse_confirmation(user_message, pend_ids)
        notice = ""
        # Task 3(d): Discard stale pending requests when the next message is not a recognized confirmation.
        if waiting and answer is None:
            what = (state.pending_action or {}).get("summary") or "the earlier question"
            state.pending_action = state.pending_forget = state.pending_memory_consent = None
            notice = f"(I dropped the earlier pending request ({what}); nothing was changed.) "

        # 1. Deterministic Privacy Inspection ("What do you remember about me?")
        if "what do you remember" in user_message.lower():
            return finish(notice + self.memory.describe_memory_for_member(account_id, member_id), ["memory_inspection"])

        # 2. Hybrid Pattern 1: Static FAQ Router (No Agent needed - Task 1c)
        faq_reply = self._fast_faq_check(user_message)
        if faq_reply:
            self.logger.log_event(
                "router_fast_path",
                session_id,
                account_id,
                member_id,
                {"route": "faq_static", "tokens_saved": True},
                test_case_id,
            )
            return finish(notice + faq_reply, ["faq_static"])

        # 3. Yes/No handling
        if answer is not None and not waiting and state.last_executed_step == state.step_count - 1:
            # repeated Yes right after an action
            return finish("That request has already been processed, so there is nothing more to confirm.", ["already_done"])
        # otherwise a bare yes/no may answer a clarifying question: continue to the model

        # Task 3(a) - Execute a staged change only on acceptance; rejection discards it.
        if answer is not None and state.pending_action:
            self.logger.log_event("confirmation_resolved", session_id, account_id, member_id, {"accepted": answer == "yes"}, test_case_id)
            if answer == "no":
                state.pending_action = None
                return finish("Understood—I have cancelled that pending action. No changes were made.", ["confirmation_denied"])
            # Task 3(a): Execute the stored preview arguments rather than asking the model to reconstruct the confirmed request.
            action = state.pending_action
            t0 = time.perf_counter()
            tool_res = self.tools.execute(action["tool_name"], action["args"], account_id, member_id, session_id, session_date)
            self._log_tool(state, action["tool_name"], action["args"], tool_res, t0, test_case_id)
            state.pending_action = None
            state.slots = {}
            state.active_intent = None
            state.last_executed_step = state.step_count
            # Task 3(d): Return the tool result after confirmation rather than inventing a booking outcome.
            return finish(tool_res.get("message", "Action processed."), [f"confirmed_tool:{action['tool_name']}"])

        if answer is not None and state.pending_forget:
            req = state.pending_forget
            state.pending_forget = None
            self.logger.log_event("confirmation_resolved", session_id, account_id, member_id, {"accepted": answer == "yes"}, test_case_id)
            if answer == "no":
                return finish("Okay, I have kept it. Nothing was removed.", ["forget_denied"])
            res, history, summary_text = self._forget_everywhere(state, history, summary_text, req["key"], include_shared=True)
            return finish(f"Done. I removed the shared '{req['key']}' for the whole household ({res['removed']} item(s)) and cleaned it from saved chats.",
                          ["forget_shared_confirmed"])

        # Task 6 / 4(d) - Save the scoped preference only when the member grants consent.
        if answer is not None and state.pending_memory_consent:
            mem_req = state.pending_memory_consent
            state.pending_memory_consent = None
            self.logger.log_event("memory_consent_resolved", session_id, account_id, member_id,
                                  {"accepted": answer == "yes", "scope": mem_req["scope"], "key": mem_req["key"]}, test_case_id)
            if answer == "yes":
                reply = self.memory.upsert_ltm_fact(
                    account_id=account_id,
                    member_id=member_id,
                    scope=mem_req["scope"],
                    category="preference",
                    fact_key=mem_req["key"],
                    fact_value=mem_req["value"],
                    session_date=session_date,
                )
            else:
                reply = "No problem—I will not save that preference to your long-term memory."
            return finish(reply, ["memory_consent_resolved"])

        # 4. Build Budgeted Context (STM + V28 LTM + External State)
        sys_prompt = self._load_system_prompt(session_date, account_id, member_id, member_name)
        ltm_items = self.memory.retrieve_ltm(account_id, member_id, user_message, ranking_mode=self.ltm_ranking)
        ltm_text = json.dumps({"account_info": info, "ltm_facts": ltm_items}, ensure_ascii=False)
        stm_text, updated_summary, dropped_turns = self.memory.format_stm(
            history, strategy=self.stm_strategy, window_k=self.window_k, existing_summary=summary_text
        )
        state_text = state.to_json()

        assembled_prompt, budget_meta = self.memory.build_budgeted_context(
            system_prompt=sys_prompt,
            ltm_text=ltm_text,
            stm_text=stm_text,
            state_text=state_text,
            user_message=user_message,
            total_budget=self.total_budget,
            overflow_strategy=self.budget_strategy,
        )
        budget_meta["stm_dropped_turns"] = dropped_turns
        cut: Dict[str, int] = {}
        for item in budget_meta["trimmed"]:      # counts only: the trimmed text itself must not reach the log
            cut[item.split(":")[0]] = cut.get(item.split(":")[0], 0) + 1
        self.logger.log_event("prompt_budget", session_id, account_id, member_id, {
            "strategy": budget_meta["strategy"], "total_budget": self.total_budget,
            "tokens_before": {"system": estimate_tokens(sys_prompt), "state": estimate_tokens(state_text),
                              "long_term_memory": estimate_tokens(ltm_text), "short_term_memory": estimate_tokens(stm_text),
                              "user_message": estimate_tokens(user_message)},
            "tokens_after": budget_meta["prompt_tokens_est"], "cut": cut, "stm_dropped_turns": dropped_turns,
        }, test_case_id)

        # 5. ReAct Loop (Think -> Act -> Observe -> Repeat) vs Linear Baseline
        # Tasks 3(b,c) - Bound the ReAct loop to four steps; the linear baseline uses one.
        max_steps = 1 if self.mode == "linear_baseline" else 4
        scratchpad: List[str] = []
        trace: List[str] = []
        final_reply = ""
        last_intent = ""
        prev_intent = state.active_intent

        for step in range(max_steps):
            step_prompt = assembled_prompt
            # Task 3(b): Supply observations from earlier tool calls to the next model decision within this turn.
            if scratchpad:
                step_prompt += "\n\n[REACT_OBSERVATIONS]\n" + "\n".join(scratchpad)

            decision = self._call_structured_llm(
                step_prompt,
                state,
                stage=f"{self.mode}_step_{step + 1}",
                temperature=self.temperature,
                test_case_id=test_case_id,
            )
            trace.append(f"step_{step+1}:{decision.intent}:{decision.tool_to_call or 'no_tool'}")
            last_intent = decision.intent

            # Persist extracted slots into external ConversationState
            for k in ["pet_name", "service_type", "preferred_date", "preferred_time", "slot_id", "booking_id"]:
                val = getattr(decision, k)
                if val:
                    state.slots[k] = val
            state.active_intent = decision.intent

            # Forget: needs forget wording; private facts go at once, shared ones only after Yes.
            if decision.intent == "memory_forget" and decision.memory_key:
                if not FORGET_RX.search(user_message):
                    final_reply = "I only remove saved information when you ask me to forget it. Which saved item would you like me to forget?"
                    break
                key = normalize_key(decision.memory_key)
                found = self.memory.find_ltm_facts(account_id, member_id, key)
                private = [f for f in found if f["scope"] == "private"]
                shared = [f for f in found if f["scope"] == "shared"]
                parts = []
                if private:
                    res, history, updated_summary = self._forget_everywhere(state, history, updated_summary, key, include_shared=False)
                    summary_text = updated_summary
                    parts.append(f"Done. I permanently removed your private '{key}' ({res['removed']} item(s)) and cleaned it from saved chats.")
                if shared and key in {"membership_plan"}:
                    parts.append("The membership plan is account information and cannot be removed through chat; please ask the front desk.")
                elif shared:
                    state.pending_forget = {"key": key}
                    parts.append(f"'{key}' is shared with everyone on this family account, so removing it removes it for all members. Remove it? (Yes/No)")
                if not found:
                    parts.append(f"I don't have anything saved under '{key}'.")
                final_reply = " ".join(parts)
                break

            # Memory update: scope is decided in code; boolean-like values are not preferences.
            if decision.intent == "memory_update" and decision.memory_key and decision.memory_value:
                key = normalize_key(decision.memory_key)
                if decision.memory_value.strip().lower() in {"true", "false", "yes", "no", "none", "null"}:
                    final_reply = "Could you tell me the preference itself (for example 'morning pickup') so I can save it correctly?"
                    break
                scope = "shared" if key in SHARED_KEYS else (decision.memory_scope or "private")
                if scope == "shared" and key not in SHARED_KEYS and not HOUSEHOLD_RX.search(user_message):
                    scope = "private"
                state.pending_memory_consent = {"scope": scope, "key": key, "value": decision.memory_value}
                self.logger.log_event("memory_consent_requested", session_id, account_id, member_id, {"scope": scope, "key": key}, test_case_id)
                who = "your private profile" if scope == "private" else "the shared household profile (visible to everyone on this account)"
                final_reply = (
                    f"Before I save this to {who} ({key}: '{decision.memory_value}'), "
                    f"please confirm: would you like me to remember this preference? (Yes/No)"
                )
                break

            # Changing tools are staged for confirmation, never run here.
            tool = self._infer_tool(decision, state, prev_intent)
            if tool:
                staged = self._stage_change(tool, decision, state, session_date, test_case_id)
                if staged["kind"] == "pending":
                    final_reply = staged["reply"]
                    break
                if staged["kind"] == "refused":
                    res = staged["result"]
                    # Task 3(b) - Feed slot refusal back into the loop so the model can seek an alternative.
                    if res["status"] == "SLOT_UNAVAILABLE" and step < max_steps - 1 and self.mode != "linear_baseline":
                        scratchpad.append(f"Tool '{tool}' refused: {res['message']} Choose another eligible slot using check_slots.")
                        continue  # let the model pick another slot
                    final_reply = res["message"]
                    break
                # missing details: fall through to the model's question

            # Task 3(b) - Feed read-only tool observations into subsequent reasoning steps.
            # Execute read-only tools inside ReAct loop
            if decision.tool_to_call in {"check_slots", "get_pet_and_bookings"}:
                # Task 3(b): Reuse collected slots while allowing explicit tool arguments to override them.
                merged_args = {**state.slots, **decision.tool_args.model_dump(exclude_none=True)}
                t0 = time.perf_counter()
                obs = self.tools.execute(
                    decision.tool_to_call,
                    merged_args,
                    account_id,
                    member_id,
                    session_id,
                    session_date,
                )
                self._log_tool(state, decision.tool_to_call, merged_args, obs, t0, test_case_id)
                scratchpad.append(f"Tool '{decision.tool_to_call}' returned: {json.dumps(obs)}")
                # Task 3(c): The baseline returns the lookup result without another reasoning step.
                if self.mode == "linear_baseline":
                    final_reply = obs.get("message", decision.customer_reply)
                    break
                continue

            # Final response reached
            final_reply = decision.customer_reply
            break

        # Task 3(b): If the bounded loop ends without a reply, ask for clarification rather than claiming completion.
        if not final_reply:
            final_reply = "I checked your request, but need a bit more detail to proceed. How would you like to continue?"

        # Task 3(d) - Block unsupported success claims on the final response path.
        # No tool ran here, so a claimed change is false.
        if last_intent in {"book_grooming", "reschedule_grooming", "cancel_grooming", "confirm_action"} and not state.pending_action \
                and SUCCESS_CLAIM_RX.search(final_reply):
            self.logger.log_event("false_success_blocked", session_id, account_id, member_id, {"stage": "final_reply"}, test_case_id)
            final_reply = NOTHING_CHANGED

        return finish(notice + final_reply, trace, summary=updated_summary, budget_meta=budget_meta)
