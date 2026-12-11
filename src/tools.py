import datetime as dt
import hashlib
import sqlite3
import uuid
from typing import Any, Dict, Optional, Tuple
from src.db import DB_PATH, get_connection

MUTATING_TOOLS = {"book_grooming", "reschedule_grooming", "cancel_grooming"}
SERVICE_PRICES = {"Express Nail Trim": 400, "Bath & Nail Trim": 900, "De-shedding": 1300, "Full Groom": 1800}
CLOSED_WEEKDAYS = {0}  # Monday


def date_problem(date_str: Optional[str], session_date: Optional[str]) -> Optional[str]:
    """Refusal message for a past, invalid or closed date, else None."""
    if not date_str:
        return None
    try:
        d = dt.date.fromisoformat(date_str)
    except ValueError:
        return f"'{date_str}' is not a valid date (use YYYY-MM-DD)."
    if session_date and date_str < session_date:
        return f"{date_str} is earlier than today's session date ({session_date}), so it cannot be booked or searched."
    if d.weekday() in CLOSED_WEEKDAYS:
        return f"PawCare Grooming Centre is closed on Mondays, so {date_str} is not available."
    return None


# Task 6 Own Improvement: Automated Breed/Weight Grooming Duration & Coat Advisor
# Task 6 - Own improvement: derive slot duration from size/service and suggest coat-specific add-ons.
def recommend_grooming_requirements(size_category: str, coat_type: str, service_type: str) -> Dict[str, Any]:
    # Task 6: Large pets or longer services require two hours; other combinations normally require one hour.
    required_mins = 120 if (size_category == "Large" or service_type in {"Full Groom", "De-shedding"}) else 60
    if service_type == "Express Nail Trim" and size_category != "Large":
        required_mins = 60

    # Task 6: Choose coat-specific add-ons independently of the duration rule.
    recommended_addon = "None"
    if coat_type == "Double-Coat":
        recommended_addon = "Undercoat De-shedding Brush-out"
    elif coat_type == "Long-Silky":
        recommended_addon = "Anti-Matting Conditioning Rinse"

    return {
        "required_duration_mins": required_mins,
        "recommended_addon": recommended_addon,
    }


class GroomingTools:
    def __init__(self, db_path: str = DB_PATH, simulate_db_error: bool = False):
        self.db_path = db_path
        self.simulate_db_error = simulate_db_error

    # Task 3(a,d) - Dispatch supported tools and return explicit database errors instead of claiming success.
    def execute(
        self,
        tool_name: str,
        args: Dict[str, Any],
        account_id: str,
        member_id: str,
        session_id: str,
        session_date: str,
    ) -> Dict[str, Any]:
        if self.simulate_db_error:
            return {
                "status": "ERROR",
                "error_code": "DB_TIMEOUT",
                "message": "Database connection timed out while accessing PawCare scheduling service.",
            }

        dispatch = {
            "check_slots": self.check_slots,
            "get_pet_and_bookings": self.get_pet_and_bookings,
            "book_grooming": self.book_grooming,
            "reschedule_grooming": self.reschedule_grooming,
            "cancel_grooming": self.cancel_grooming,
        }
        fn = dispatch.get(tool_name)
        if not fn:
            return {"status": "ERROR", "message": f"Unknown tool: {tool_name}"}

        try:
            return fn(
                args=args,
                account_id=account_id,
                member_id=member_id,
                session_id=session_id,
                session_date=session_date,
            )
        except sqlite3.Error as exc:  # report storage errors, never hide them
            return {"status": "ERROR", "error_code": "DB_ERROR", "message": f"The scheduling database reported an error ({type(exc).__name__}). Nothing was changed."}

    # Task 3(a) - Validate proposed changes without writing to the database before confirmation.
    def preview(
        self,
        tool_name: str,
        args: Dict[str, Any],
        account_id: str,
        member_id: str,
        session_date: str,
    ) -> Dict[str, Any]:
        """Dry run of a changing tool: runs the rule checks, writes nothing. PREVIEW means it is safe to ask for confirmation."""
        if self.simulate_db_error:
            return {"status": "ERROR", "error_code": "DB_TIMEOUT", "message": "Database connection timed out while accessing PawCare scheduling service."}
        prep = {"book_grooming": self._prepare_book, "reschedule_grooming": self._prepare_reschedule, "cancel_grooming": self._prepare_cancel}.get(tool_name)
        if prep is None:
            return {"status": "ERROR", "message": f"'{tool_name}' is not a changing tool."}
        conn = get_connection(self.db_path)
        try:
            err, ctx = prep(conn, args, account_id, member_id, session_date)
        except sqlite3.Error as exc:
            return {"status": "ERROR", "error_code": "DB_ERROR", "message": f"The scheduling database reported an error ({type(exc).__name__}). Nothing was changed."}
        finally:
            conn.close()
        if err:
            return err
        return {"status": "PREVIEW", "message": ctx["summary"], "args": ctx["args"]}

    # ---- shared checks (used by preview and execution) ----
    @staticmethod
    def _slot_is_free(conn, slot_id: str) -> bool:
        row = conn.execute("SELECT is_booked FROM grooming_slots WHERE slot_id = ?", (slot_id,)).fetchone()
        taken = conn.execute("SELECT 1 FROM bookings WHERE slot_id = ? AND status = 'CONFIRMED'", (slot_id,)).fetchone()
        return bool(row) and row["is_booked"] == 0 and not taken

    # Task 3(a) - Check booking inputs and business rules before a booking can proceed.
    def _prepare_book(self, conn, args, account_id, member_id, session_date) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        pet_name, slot_id = args.get("pet_name", ""), args.get("slot_id", "")
        service_type = args.get("service_type", "Bath & Nail Trim")
        pet = conn.execute("SELECT * FROM pets WHERE account_id = ? AND LOWER(name) = LOWER(?)", (account_id, pet_name)).fetchone()
        if not pet:
            return {"status": "ERROR", "message": f"Pet '{pet_name}' does not belong to account {account_id}."}, {}
        if service_type not in SERVICE_PRICES:
            return {"status": "ERROR", "message": f"Unknown service '{service_type}'. Choose one of: {', '.join(SERVICE_PRICES)}."}, {}
        slot = conn.execute("SELECT * FROM grooming_slots WHERE slot_id = ?", (slot_id,)).fetchone()
        if not slot:
            return {"status": "SLOT_UNAVAILABLE", "message": f"Slot {slot_id} does not exist."}, {}
        problem = date_problem(slot["slot_date"], session_date)
        if problem:
            return {"status": "RULE_REFUSED", "message": f"Cannot book slot {slot_id}: {problem}"}, {}
        # Task 3(a): Compare vaccination validity with the appointment date, not merely the current date.
        if pet["vaccination_valid_until"] < slot["slot_date"]:      # pet rule before slot availability
            return {"status": "RULE_REFUSED", "message": (
                f"Cannot book grooming for {pet['name']}: vaccination expired on {pet['vaccination_valid_until']} "
                f"(appointment date: {slot['slot_date']}). Please update vaccination records first.")}, {}
        if not self._slot_is_free(conn, slot_id):
            return {"status": "SLOT_UNAVAILABLE", "message": f"Slot {slot_id} is unavailable or already booked."}, {}
        advice = recommend_grooming_requirements(pet["size_category"], pet["coat_type"], service_type)
        if slot["duration_mins"] < advice["required_duration_mins"]:
            return {"status": "RULE_REFUSED", "message": (
                f"Slot {slot_id} is only {slot['duration_mins']} mins, but {pet['name']} ({pet['size_category']}) "
                f"requires at least {advice['required_duration_mins']} mins for {service_type}.")}, {}
        # Task 6: Preserve an explicitly supplied add-on; otherwise use the coat advisor recommendation.
        addon = args.get("addon_notes") or advice["recommended_addon"]
        summary = (f"Book {service_type} for {pet['name']} on {slot['slot_date']} at {slot['start_time']} with {slot['groomer_name']} "
                   f"(slot {slot_id}, {slot['duration_mins']} mins). Price: Rs {SERVICE_PRICES[service_type]:,}. Add-on: {addon}.")
        normalized = {"pet_name": pet["name"], "slot_id": slot_id, "service_type": service_type, "addon_notes": addon}
        return None, {"pet": pet, "slot": slot, "advice": advice, "addon": addon, "summary": summary, "args": normalized}

    # Tasks 3(a) and 6 - Restrict booking changes to the owning account and individual member.
    def _owned_booking(self, conn, booking_id, account_id, member_id):
        return conn.execute(
            """SELECT b.*, p.name AS pet_name, p.size_category, p.coat_type, s.slot_date, s.start_time, s.groomer_name
               FROM bookings b JOIN pets p ON b.pet_id = p.pet_id JOIN grooming_slots s ON b.slot_id = s.slot_id
               WHERE b.booking_id = ? AND b.account_id = ? AND b.booked_by_member_id = ?""",
            (booking_id, account_id, member_id),
        ).fetchone()

    def _prepare_cancel(self, conn, args, account_id, member_id, session_date):
        booking_id = args.get("booking_id", "")
        b = self._owned_booking(conn, booking_id, account_id, member_id)
        if not b:
            return {"status": "ERROR", "message": f"Booking {booking_id} does not exist or belongs to another member/account."}, {}
        if b["status"] == "CANCELLED":
            return {"status": "RULE_REFUSED", "message": f"Booking {booking_id} is already cancelled."}, {}
        if b["slot_date"] < session_date:
            return {"status": "RULE_REFUSED", "message": f"Booking {booking_id} was for {b['slot_date']}, which has already passed, so it cannot be cancelled."}, {}
        summary = f"Cancel booking {booking_id} ({b['pet_name']}, {b['service_type']} on {b['slot_date']} at {b['start_time']})."
        return None, {"booking": b, "summary": summary, "args": {"booking_id": booking_id}}

    def _prepare_reschedule(self, conn, args, account_id, member_id, session_date):
        booking_id, new_slot_id = args.get("booking_id", ""), args.get("slot_id", "")
        b = self._owned_booking(conn, booking_id, account_id, member_id)
        if not b:
            return {"status": "ERROR", "message": f"Booking {booking_id} not found under your member profile ({member_id})."}, {}
        if b["status"] != "CONFIRMED":
            return {"status": "RULE_REFUSED", "message": f"Booking {booking_id} is {b['status'].lower()} and cannot be rescheduled. Please make a new booking instead."}, {}
        if b["slot_id"] == new_slot_id:
            return {"status": "RULE_REFUSED", "message": f"Booking {booking_id} is already in slot {new_slot_id}."}, {}
        new = conn.execute("SELECT * FROM grooming_slots WHERE slot_id = ?", (new_slot_id,)).fetchone()
        if not new or not self._slot_is_free(conn, new_slot_id):
            return {"status": "SLOT_UNAVAILABLE", "message": f"Target slot {new_slot_id} is unavailable."}, {}
        problem = date_problem(new["slot_date"], session_date)
        if problem:
            return {"status": "RULE_REFUSED", "message": f"Cannot move to slot {new_slot_id}: {problem}"}, {}
        advice = recommend_grooming_requirements(b["size_category"], b["coat_type"], b["service_type"])
        if new["duration_mins"] < advice["required_duration_mins"]:
            return {"status": "RULE_REFUSED", "message": (
                f"Slot {new_slot_id} is only {new['duration_mins']} mins, but {b['pet_name']} needs at least {advice['required_duration_mins']} mins for {b['service_type']}.")}, {}
        summary = (f"Move booking {booking_id} ({b['pet_name']}, {b['service_type']}) from {b['slot_date']} {b['start_time']} "
                   f"to {new['slot_date']} at {new['start_time']} with {new['groomer_name']} (slot {new_slot_id}).")
        return None, {"booking": b, "new": new, "summary": summary, "args": {"booking_id": booking_id, "slot_id": new_slot_id}}

    def check_slots(self, args: Dict[str, Any], account_id: str, session_date: Optional[str] = None, **_: Any) -> Dict[str, Any]:
        slot_date = args.get("preferred_date")
        pet_name = args.get("pet_name")
        service_type = args.get("service_type", "Bath & Nail Trim")

        problem = date_problem(slot_date, session_date)
        if problem:
            return {"status": "RULE_REFUSED", "message": problem, "available_slots": []}

        conn = get_connection(self.db_path)
        cur = conn.cursor()

        min_duration = 60
        advisor_note = ""
        if pet_name:
            cur.execute(
                "SELECT * FROM pets WHERE account_id = ? AND LOWER(name) = LOWER(?)",
                (account_id, pet_name),
            )
            pet = cur.fetchone()
            if not pet:
                conn.close()
                return {"status": "ERROR", "message": f"Pet '{pet_name}' does not belong to account {account_id}.", "available_slots": []}
            advice = recommend_grooming_requirements(pet["size_category"], pet["coat_type"], service_type)
            min_duration = advice["required_duration_mins"]
            advisor_note = (
                f"{pet['name']} ({pet['size_category']}, {pet['coat_type']}) requires a "
                f"{min_duration}-min slot; suggested add-on: {advice['recommended_addon']}."
            )

        # open = flag clear and no confirmed booking; never past dates
        base = """
                SELECT slot_id, slot_date, start_time, duration_mins, groomer_name
                FROM grooming_slots
                WHERE is_booked = 0 AND duration_mins >= ?
                  AND slot_id NOT IN (SELECT slot_id FROM bookings WHERE status = 'CONFIRMED')
                """
        if slot_date:
            cur.execute(base + " AND slot_date = ? ORDER BY start_time ASC", (min_duration, slot_date))
        else:
            cur.execute(base + " AND slot_date >= ? ORDER BY slot_date ASC, start_time ASC LIMIT 12", (min_duration, session_date or "0000-00-00"))

        slots = [dict(r) for r in cur.fetchall()]
        conn.close()

        if not slots:
            return {
                "status": "NO_SLOTS",
                "message": f"No open slots matching >= {min_duration} mins found for date={slot_date or 'any'}.",
                "advisor_note": advisor_note,
                "available_slots": [],
            }

        return {
            "status": "SUCCESS",
            "message": f"Found {len(slots)} eligible open slot(s).",
            "advisor_note": advisor_note,
            "available_slots": slots,
        }

    # Task 6 - Pets are shared within the household; booking history is filtered by member.
    def get_pet_and_bookings(self, args: Dict[str, Any], account_id: str, member_id: str, **_: Any) -> Dict[str, Any]:
        """
        Variant V28 enforcement:
        - Pets are shared across the family account.
        - Bookings returned to a member show only bookings created by that member (private booking history).
        """
        conn = get_connection(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT * FROM pets WHERE account_id = ?", (account_id,))
        pets = [dict(r) for r in cur.fetchall()]

        cur.execute(
            """
            SELECT b.booking_id, p.name AS pet_name, b.service_type, b.addon_notes, b.status,
                   s.slot_id, s.slot_date, s.start_time, s.groomer_name
            FROM bookings b
            JOIN pets p ON b.pet_id = p.pet_id
            JOIN grooming_slots s ON b.slot_id = s.slot_id
            WHERE b.account_id = ? AND b.booked_by_member_id = ?
            ORDER BY s.slot_date ASC
            """,
            (account_id, member_id),
        )
        my_bookings = [dict(r) for r in cur.fetchall()]
        conn.close()

        return {
            "status": "SUCCESS",
            "message": f"Retrieved {len(pets)} shared pet(s) and {len(my_bookings)} personal booking(s).",
            "shared_pets": pets,
            "member_bookings": my_bookings,
        }

    def book_grooming(
        self,
        args: Dict[str, Any],
        account_id: str,
        member_id: str,
        session_id: str,
        session_date: str,
        **_: Any,
    ) -> Dict[str, Any]:
        conn = get_connection(self.db_path)
        try:
            err, ctx = self._prepare_book(conn, args, account_id, member_id, session_date)
            # Task 3(a) - Use an idempotency key to recognise replayed booking requests.
            # One key per confirmed request, so a repeated Yes cannot book twice.
            request_id = args.get("request_id") or session_id
            raw_idem = f"{account_id}:{member_id}:{args.get('pet_name', '').lower()}:{args.get('slot_id', '')}:{args.get('service_type', '')}:{request_id}"
            idem_key = hashlib.sha256(raw_idem.encode("utf-8")).hexdigest()[:24]
            # Task 3(a): Look up the request hash before returning validation errors so a replay can return the existing booking.
            dup = conn.execute("SELECT booking_id, status FROM bookings WHERE idempotency_key = ?", (idem_key,)).fetchone()
            if dup:
                state = "confirmed" if dup["status"] == "CONFIRMED" else dup["status"].lower()
                return {
                    "status": "SUCCESS" if dup["status"] == "CONFIRMED" else "ALREADY_PROCESSED",
                    "idempotent_replay": True,
                    "booking_id": dup["booking_id"],
                    "message": f"This request was already processed: booking {dup['booking_id']} is {state} (no duplicate created).",
                }
            if err:
                return err

            pet, slot = ctx["pet"], ctx["slot"]
            booking_id = f"BK_{uuid.uuid4().hex[:6].upper()}"
            cur = conn.cursor()
            # Task 3(a): Conditional update prevents claiming a slot that became occupied after validation.
            cur.execute("UPDATE grooming_slots SET is_booked = 1 WHERE slot_id = ? AND is_booked = 0", (slot["slot_id"],))
            if cur.rowcount != 1:  # slot taken in the meantime
                conn.rollback()
                return {"status": "SLOT_UNAVAILABLE", "message": f"Slot {slot['slot_id']} was just taken. Nothing was booked."}
            cur.execute(
                """
                INSERT INTO bookings (booking_id, idempotency_key, account_id, booked_by_member_id, pet_id, slot_id, service_type, addon_notes, status, created_date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'CONFIRMED', ?)
                """,
                (booking_id, idem_key, account_id, member_id, pet["pet_id"], slot["slot_id"], ctx["args"]["service_type"], ctx["addon"], session_date),
            )
            # Task 3(a): Commit the slot reservation and booking insertion together before reporting success.
            conn.commit()
            return {
                "status": "SUCCESS",
                "booking_id": booking_id,
                "message": (
                    f"Confirmed booking {booking_id} for {pet['name']} ({ctx['args']['service_type']}) on "
                    f"{slot['slot_date']} at {slot['start_time']} with {slot['groomer_name']}. Add-on: {ctx['addon']}."
                ),
            }
        finally:
            conn.close()

    def reschedule_grooming(
        self, args: Dict[str, Any], account_id: str, member_id: str, session_date: str = "", **_: Any
    ) -> Dict[str, Any]:
        conn = get_connection(self.db_path)
        try:
            err, ctx = self._prepare_reschedule(conn, args, account_id, member_id, session_date or "0000-00-00")
            if err:
                return err
            b, new = ctx["booking"], ctx["new"]
            cur = conn.cursor()
            cur.execute("UPDATE grooming_slots SET is_booked = 1 WHERE slot_id = ? AND is_booked = 0", (new["slot_id"],))
            if cur.rowcount != 1:
                conn.rollback()
                return {"status": "SLOT_UNAVAILABLE", "message": f"Target slot {new['slot_id']} was just taken. Nothing was changed."}
            cur.execute("UPDATE grooming_slots SET is_booked = 0 WHERE slot_id = ?", (b["slot_id"],))
            cur.execute("UPDATE bookings SET slot_id = ? WHERE booking_id = ?", (new["slot_id"], b["booking_id"]))
            conn.commit()
            return {
                "status": "SUCCESS",
                "booking_id": b["booking_id"],
                "message": f"Rescheduled booking {b['booking_id']} to {new['slot_date']} at {new['start_time']} ({new['slot_id']}).",
            }
        finally:
            conn.close()

    def cancel_grooming(
        self, args: Dict[str, Any], account_id: str, member_id: str, session_date: str = "", **_: Any
    ) -> Dict[str, Any]:
        booking_id = args.get("booking_id", "")
        conn = get_connection(self.db_path)
        try:
            b = self._owned_booking(conn, booking_id, account_id, member_id)
            if b and b["status"] == "CANCELLED":  # repeat is harmless
                return {"status": "SUCCESS", "idempotent_replay": True, "message": f"Booking {booking_id} is already cancelled."}
            err, ctx = self._prepare_cancel(conn, args, account_id, member_id, session_date or "0000-00-00")
            if err:
                return err
            conn.execute("UPDATE bookings SET status = 'CANCELLED' WHERE booking_id = ?", (booking_id,))
            conn.execute("UPDATE grooming_slots SET is_booked = 0 WHERE slot_id = ?", (ctx["booking"]["slot_id"],))
            conn.commit()
            return {
                "status": "SUCCESS",
                "booking_id": booking_id,
                "message": f"Booking {booking_id} has been cancelled and slot {ctx['booking']['slot_id']} released.",
            }
        finally:
            conn.close()
