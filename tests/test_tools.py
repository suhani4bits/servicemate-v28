import sqlite3

PREVIEW_ARGS = {"pet_name": "Bruno", "slot_id": "SLOT_01", "service_type": "Full Groom"}


def run(tools, name, args, member="MEM_A", account="FAM_101", date="2026-11-15", session="s"):
    return tools.execute(name, args, account, member, session, date)


def test_seed_slot_marked_booked(sql):
    assert sql("select is_booked from grooming_slots where slot_id='SLOT_02'")[0]["is_booked"] == 1


def test_generated_slots_skip_mondays(sql):
    assert sql("select count(*) n from grooming_slots where slot_date='2026-12-20'")[0]["n"] > 0
    assert sql("select count(*) n from grooming_slots where slot_date='2026-11-23'")[0]["n"] == 0   # a Monday


# Task 3(a) test: Verify that preview does not create a booking.
def test_preview_writes_nothing(tools, sql):
    pv = tools.preview("book_grooming", PREVIEW_ARGS, "FAM_101", "MEM_A", "2026-11-15")
    assert pv["status"] == "PREVIEW" and "Rs 1,800" in pv["message"]
    assert sql("select count(*) n from bookings")[0]["n"] == 2 and sql("select is_booked from grooming_slots where slot_id='SLOT_01'")[0]["is_booked"] == 0


def test_preview_refuses_expired_vaccination(tools):
    pv = tools.preview("book_grooming", {"pet_name": "Milo", "slot_id": "SLOT_01", "service_type": "Bath & Nail Trim"}, "FAM_101", "MEM_A", "2026-11-15")
    assert pv["status"] == "RULE_REFUSED" and "vaccination expired" in pv["message"]


# Task 6 test: Exercise the duration advisor by rejecting an insufficient slot.
def test_preview_refuses_short_slot_for_large_dog(tools):
    pv = tools.preview("book_grooming", {"pet_name": "Bruno", "slot_id": "SLOT_20261201_1230", "service_type": "Full Groom"}, "FAM_101", "MEM_A", "2026-11-15")
    assert pv["status"] == "RULE_REFUSED" and "requires at least 120" in pv["message"]


def test_past_slot_refused(tools):
    pv = tools.preview("book_grooming", PREVIEW_ARGS, "FAM_101", "MEM_A", "2026-11-25")
    assert pv["status"] == "RULE_REFUSED" and "earlier than" in pv["message"]


def test_slot_held_by_booking_unavailable(tools, db_path):
    c = sqlite3.connect(db_path)
    c.execute("update grooming_slots set is_booked=0 where slot_id='SLOT_02'")      # booking exists but flag is clear
    c.commit(); c.close()
    pv = tools.preview("book_grooming", {"pet_name": "Bruno", "slot_id": "SLOT_02", "service_type": "Bath & Nail Trim"}, "FAM_101", "MEM_A", "2026-11-15")
    assert pv["status"] == "SLOT_UNAVAILABLE"


# Task 3(a) test: Repeating the same request must not create another booking.
def test_booking_is_idempotent_per_request(tools, sql):
    args = dict(PREVIEW_ARGS, request_id="req-1")
    first = run(tools, "book_grooming", args)
    again = run(tools, "book_grooming", args)
    assert first["status"] == "SUCCESS" and again["idempotent_replay"] is True and again["booking_id"] == first["booking_id"]
    assert sql("select count(*) n from bookings where pet_id='PET_01'")[0]["n"] == 2          # seed BK_9001 + one new


def test_replay_of_cancelled_not_confirmed(tools):
    args = dict(PREVIEW_ARGS, request_id="req-2")
    booking = run(tools, "book_grooming", args)
    run(tools, "cancel_grooming", {"booking_id": booking["booking_id"]})
    replay = run(tools, "book_grooming", args)
    assert replay["status"] == "ALREADY_PROCESSED" and "cancelled" in replay["message"]


def test_cancelled_booking_cannot_be_rescheduled(tools, sql):
    run(tools, "cancel_grooming", {"booking_id": "BK_9001"})
    pv = tools.preview("reschedule_grooming", {"booking_id": "BK_9001", "slot_id": "SLOT_06"}, "FAM_101", "MEM_A", "2026-11-15")
    res = run(tools, "reschedule_grooming", {"booking_id": "BK_9001", "slot_id": "SLOT_06"})
    assert pv["status"] == "RULE_REFUSED" and res["status"] == "RULE_REFUSED"
    assert sql("select is_booked from grooming_slots where slot_id='SLOT_06'")[0]["is_booked"] == 0


def test_reschedule_frees_old_slot(tools, sql):
    res = run(tools, "reschedule_grooming", {"booking_id": "BK_9001", "slot_id": "SLOT_05"})
    assert res["status"] == "SUCCESS"
    assert sql("select is_booked from grooming_slots where slot_id='SLOT_04'")[0]["is_booked"] == 0
    assert sql("select is_booked from grooming_slots where slot_id='SLOT_05'")[0]["is_booked"] == 1


def test_past_appointment_not_cancellable(tools):
    res = run(tools, "cancel_grooming", {"booking_id": "BK_9001"}, date="2026-11-22")
    assert res["status"] == "RULE_REFUSED" and "already passed" in res["message"]


def test_second_cancel_is_harmless(tools):
    run(tools, "cancel_grooming", {"booking_id": "BK_9001"})
    assert run(tools, "cancel_grooming", {"booking_id": "BK_9001"})["idempotent_replay"] is True


# Task 6 test: Check that a booking from another account cannot be accessed.
def test_other_account_unreachable(tools):
    assert run(tools, "cancel_grooming", {"booking_id": "BK_9002"})["status"] == "ERROR"
    assert run(tools, "check_slots", {"preferred_date": "2026-11-20", "pet_name": "Coco"})["status"] == "ERROR"
    assert tools.preview("book_grooming", {"pet_name": "Coco", "slot_id": "SLOT_01", "service_type": "Bath & Nail Trim"}, "FAM_101", "MEM_A", "2026-11-15")["status"] == "ERROR"


def test_check_slots_rejects_bad_dates(tools):
    assert run(tools, "check_slots", {"preferred_date": "2026-11-10"})["status"] == "RULE_REFUSED"
    monday = run(tools, "check_slots", {"preferred_date": "2026-11-23"})
    assert monday["status"] == "RULE_REFUSED" and "closed on Mondays" in monday["message"]


def test_check_slots_hides_held_slots(tools):
    slots = run(tools, "check_slots", {"preferred_date": "2026-11-20", "pet_name": "Bruno", "service_type": "Full Groom"})["available_slots"]
    assert {s["slot_id"] for s in slots} == {"SLOT_01", "SLOT_03"}


# Task 3(d) test: Check that a storage exception is surfaced as an error.
def test_storage_failure_reported(tools, monkeypatch):
    import src.tools as t
    def boom(*a, **k): raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(t, "get_connection", boom)
    res = run(tools, "get_pet_and_bookings", {})
    assert res["status"] == "ERROR" and "Nothing was changed" in res["message"]


def test_pet_rule_before_taken_slot(tools):
    pv = tools.preview("book_grooming", {"pet_name": "Milo", "slot_id": "SLOT_02", "service_type": "Bath & Nail Trim"}, "FAM_101", "MEM_A", "2026-11-15")
    assert pv["status"] == "RULE_REFUSED" and "vaccination expired" in pv["message"]
