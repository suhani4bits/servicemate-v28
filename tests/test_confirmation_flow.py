"""Changes happen only after a matching Yes, and the agent never claims one that did not happen."""
from conftest import book_decision, decision
from src.agent import NOTHING_CHANGED, parse_confirmation


def new_bookings(sql):
    return sql("select booking_id, pet_id, slot_id, status from bookings where booking_id not in ('BK_9001','BK_9002')")


def test_request_is_staged_not_booked(agent, say, sql):
    agent.script.add(book_decision())
    out = say("Book a Full Groom for Bruno in SLOT_01")
    assert "Shall I go ahead? (Yes/No)" in out["reply"] and "10:00" in out["reply"] and "Ananya" in out["reply"] and "Rs 1,800" in out["reply"]
    assert out["state"].pending_action["tool_name"] == "book_grooming" and not new_bookings(sql)


def test_yes_books_the_previewed_slot(agent, say, sql):
    agent.script.add(book_decision())
    say("Book a Full Groom for Bruno in SLOT_01")
    out = say("Yes")
    assert out["reply"].startswith("Confirmed booking") and out["trace"] == ["confirmed_tool:book_grooming"]
    assert [b["slot_id"] for b in new_bookings(sql)] == ["SLOT_01"]
    assert out["state"].slots == {} and out["state"].pending_action is None and agent.script.calls == 1      # Yes needs no LLM call


def test_second_yes_does_not_rebook(agent, say, sql):
    agent.script.add(book_decision())
    say("Book a Full Groom for Bruno in SLOT_01"); say("Yes")
    again = say("Yes")
    assert "already been processed" in again["reply"] and len(new_bookings(sql)) == 1


def test_long_yes_phrase_accepted(agent, say, sql):
    agent.script.add(book_decision())
    say("Book a Full Groom for Bruno in SLOT_01")
    say("Yes, please go ahead and confirm SLOT_01")
    assert len(new_bookings(sql)) == 1


# Task 3(a) test: Rejecting confirmation must leave the booking state unchanged.
def test_decline_changes_nothing(agent, say, sql):
    agent.script.add(book_decision())
    say("Book a Full Groom for Bruno in SLOT_01")
    assert "No changes were made" in say("No")["reply"] and not new_bookings(sql)


def test_text_only_confirm_gets_pending_action(agent, say, sql):
    agent.script.add(decision(intent="confirm_action", pet_name="Bruno", service_type="Full Groom", slot_id="SLOT_01",
                              customer_reply="Please confirm: shall I book Bruno?"))        # no tool_to_call
    out = say("Book Bruno Full Groom SLOT_01")
    assert out["state"].pending_action is not None
    say("Yes")
    assert len(new_bookings(sql)) == 1


def test_rules_run_before_asking(agent, say, sql):
    agent.script.add(book_decision(pet="Milo", service="Bath & Nail Trim"))
    out = say("Book Milo a bath in SLOT_01")
    assert "vaccination expired" in out["reply"] and out["state"].pending_action is None and not new_bookings(sql)


# Task 3(d) test: Reject a model-generated success claim when no change was executed.
def test_false_success_text_blocked(agent, say, sql):
    agent.script.add(decision(intent="book_grooming", pet_name="Bruno", customer_reply="Confirmed booking BK_ABC123 for Bruno on 2026-11-20."))
    out = say("Book Bruno")
    assert out["reply"] == NOTHING_CHANGED and not new_bookings(sql)


def test_booking_list_not_blocked(agent, say):
    agent.script.add(decision(intent="view_bookings", customer_reply="Your confirmed booking BK_9001 is on 2026-11-21."))
    assert "BK_9001" in say("Show my bookings")["reply"]


def test_stale_pending_dropped(agent, say, sql):
    agent.script.add(book_decision(), decision(intent="out_of_scope", route="out_of_scope", customer_reply="I only help with grooming."),
                     decision(intent="clarify_missing", customer_reply="What would you like to do?"))
    say("Book a Full Groom for Bruno in SLOT_01")
    dropped = say("What is the weather?")
    assert "dropped the earlier pending request" in dropped["reply"]
    say("ok")
    assert not new_bookings(sql)


def test_other_slot_is_new_request(agent, say, sql):
    agent.script.add(book_decision(), book_decision(slot="SLOT_03"))
    say("Book a Full Groom for Bruno in SLOT_01")
    out = say("Yes, but use SLOT_03")
    assert out["state"].pending_action["args"]["slot_id"] == "SLOT_03" and not new_bookings(sql)


# Task 3(b) test: Exercise the retry path when the requested slot is unavailable.
def test_taken_slot_retries(agent, say):
    agent.script.add(book_decision(slot="SLOT_04"), book_decision(slot="SLOT_03"))             # SLOT_04 is booked
    out = say("Book Bruno a Full Groom on 2026-11-20")
    assert out["state"].pending_action["args"]["slot_id"] == "SLOT_03" and agent.script.calls == 2


def test_cancel_uses_same_gate(agent, say, sql):
    agent.script.add(decision(intent="cancel_grooming", booking_id="BK_9001", tool_to_call="cancel_grooming", tool_args=dict(booking_id="BK_9001"), customer_reply="x"))
    out = say("Cancel booking BK_9001")
    assert "Shall I go ahead" in out["reply"] and sql("select status from bookings where booking_id='BK_9001'")[0]["status"] == "CONFIRMED"
    assert "cancelled" in say("Yes")["reply"]
    assert sql("select status from bookings where booking_id='BK_9001'")[0]["status"] == "CANCELLED"


def test_reschedule_cancelled_refused(agent, say, tools):
    tools.execute("cancel_grooming", {"booking_id": "BK_9001"}, "FAM_101", "MEM_A", "s", "2026-11-15")
    agent.script.add(decision(intent="reschedule_grooming", booking_id="BK_9001", slot_id="SLOT_06", tool_to_call="reschedule_grooming",
                              tool_args=dict(booking_id="BK_9001", slot_id="SLOT_06"), customer_reply="x"))
    out = say("Reschedule BK_9001 to SLOT_06")
    assert "cancelled and cannot be rescheduled" in out["reply"] and out["state"].pending_action is None


def test_parse_confirmation_cases():
    assert parse_confirmation("Yes") == "yes" and parse_confirmation("ok, go ahead!") == "yes" and parse_confirmation("no thanks") == "no"
    assert parse_confirmation("cancel") == "no" and parse_confirmation("yes cancel booking") is None
    assert parse_confirmation("Yes and also check Saturday slots") is None
    assert parse_confirmation("Yes, confirm SLOT_01", {"SLOT_01"}) == "yes" and parse_confirmation("Yes, SLOT_03", {"SLOT_01"}) is None
    assert parse_confirmation("Book Bruno") is None
