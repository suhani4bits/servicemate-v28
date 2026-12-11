import json
import sqlite3

from conftest import decision
from src.memory import estimate_tokens, normalize_key


def forget(key, **kw):
    return decision(intent="memory_forget", memory_key=key, customer_reply="x", **kw)


def dump(db_path):
    return "\n".join(sqlite3.connect(db_path).iterdump()).lower()


def test_forget_exact_key(memory):
    assert memory.forget_ltm_fact("FAM_101", "MEM_A", "a")["removed"] == 0
    assert len(memory.retrieve_ltm("FAM_101", "MEM_A", top_k=50)) == 3      # address, plan, own reminder


def test_private_forget_leaves_no_trace(agent, say, db_path):
    agent.script.add(decision(intent="clarify_missing", customer_reply="ok"))
    say("My reminder channel is WhatsApp 2 hours before")                            # value enters stored history
    agent.script.add(forget("reminder_channel"))
    out = say("Forget my reminder_channel preference")
    assert "removed your private" in out["reply"]
    assert "whatsapp" not in dump(db_path)


def test_forget_needs_wording(agent, say, memory):
    agent.script.add(forget("reminder_channel"))
    out = say("Where do we live?")
    assert "only remove saved information when you ask" in out["reply"]
    assert memory.find_ltm_facts("FAM_101", "MEM_A", "reminder_channel")


def test_shared_forget_needs_yes(agent, say, memory, sql):
    agent.script.add(forget("home_address"))
    ask = say("Forget our home address", member="MEM_B")
    assert "removes it for all members" in ask["reply"] and memory.find_ltm_facts("FAM_101", "MEM_B", "home_address")
    done = say("Yes", member="MEM_B")
    assert "removed the shared" in done["reply"] and not memory.find_ltm_facts("FAM_101", "MEM_B", "home_address")
    assert sql("select shared_address from family_accounts where account_id='FAM_101'")[0]["shared_address"] == ""


def test_shared_forget_declined(agent, say, memory):
    agent.script.add(forget("home_address"))
    say("Forget our home address", member="MEM_B")
    assert "kept it" in say("No", member="MEM_B")["reply"] and memory.find_ltm_facts("FAM_101", "MEM_B", "home_address")


def test_plan_not_forgettable(agent, say, memory):
    agent.script.add(forget("membership_plan"))
    assert "cannot be removed" in say("Forget our membership plan")["reply"] and memory.find_ltm_facts("FAM_101", "MEM_A", "membership_plan")


def test_scope_not_widened(agent, say):
    agent.script.add(decision(intent="memory_update", memory_key="pickup_time", memory_value="morning", memory_scope="shared", customer_reply="x"))
    out = say("I prefer morning pickup")
    assert out["state"].pending_memory_consent["scope"] == "private"


def test_household_scope_kept(agent, say):
    agent.script.add(decision(intent="memory_update", memory_key="preferred_groomer", memory_value="Vikram", memory_scope="shared", customer_reply="x"))
    assert say("We prefer Vikram")["state"].pending_memory_consent["scope"] == "shared"
    agent.script.add(decision(intent="memory_update", memory_key="home address", memory_value="99 Palm Residency", memory_scope="private", customer_reply="x"))
    assert say("Update the address to 99 Palm Residency", session="S2")["state"].pending_memory_consent["scope"] == "shared"


def test_boolean_value_rejected(agent, say):
    agent.script.add(decision(intent="memory_update", memory_key="evening_pickup", memory_value="false", customer_reply="x"))
    out = say("No more evening pickup")
    assert "preference itself" in out["reply"] and out["state"].pending_memory_consent is None


def test_changed_preference_replaces_old(memory):
    memory.upsert_ltm_fact("FAM_101", "MEM_A", "private", "preference", "evening_pickup", "evening", "2026-11-16")
    memory.upsert_ltm_fact("FAM_101", "MEM_A", "private", "preference", "Pickup Preference", "morning", "2026-11-19")
    rows = [f for f in memory.retrieve_ltm("FAM_101", "MEM_A", top_k=50) if "pickup" in f["fact_key"]]
    assert [(r["fact_key"], r["fact_value"]) for r in rows] == [("pickup_time", "morning")]
    assert normalize_key("Shared Home Address") == "home_address"


# Task 6 test: Verify that one member cannot retrieve another member's private facts.
def test_private_facts_stay_private(memory, agent, say):
    text = say("What do you remember about me?", member="MEM_B")["reply"]
    assert "Vikram" in text and "WhatsApp" not in text


def test_budget_trims_facts_not_blob(memory):
    facts = [{"scope": "private", "fact_key": f"k{i}", "fact_value": "v" * 60, "category": "preference", "updated_date": "2026-11-01"} for i in range(60)]
    ltm = json.dumps({"account_info": {"shared_address": "x"}, "ltm_facts": facts})
    assembled, meta = memory.build_budgeted_context("S" * 9000, ltm, "USER: hi\n" * 40, "x" * 400, "book", total_budget=4000)
    assert "account_info" in assembled and 0 < len([t for t in meta["trimmed"] if t.startswith("ltm_fact:")]) < 60


def test_faq_fast_path_single_question(agent):
    assert agent._fast_faq_check("What are your salon opening hours?") and "9:30" in agent._fast_faq_check("opening hours?")
    assert agent._fast_faq_check("What are your prices and what pets are on our family account?") is None
    assert agent._fast_faq_check("How much does a Full Groom cost for Bruno?") is None


def test_prompt_has_prices_and_calendar(agent):
    prompt = agent._load_system_prompt("2026-11-15", "FAM_101", "MEM_A", "Riya")
    assert "Full Groom Rs 1,800" in prompt and "Friday=2026-11-20" in prompt
