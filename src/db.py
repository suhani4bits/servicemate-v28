import datetime as dt
import os
import sqlite3

DB_PATH = os.path.join("data", "servicemate.db")


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str = DB_PATH, reset: bool = False) -> None:
    if reset and os.path.exists(db_path):
        os.remove(db_path)

    conn = get_connection(db_path)
    cur = conn.cursor()

    # Task 6: Household records and pets use account IDs, while bookings also record the individual member.
    # The schema stores shared/private memory scope; retrieval queries enforce the visibility filter.
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS family_accounts (
            account_id TEXT PRIMARY KEY,
            family_name TEXT NOT NULL,
            shared_address TEXT NOT NULL,
            membership_plan TEXT NOT NULL,
            remaining_credits INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS family_members (
            member_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            display_name TEXT NOT NULL,
            role TEXT NOT NULL,
            FOREIGN KEY (account_id) REFERENCES family_accounts(account_id)
        );

        CREATE TABLE IF NOT EXISTS pets (
            pet_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            name TEXT NOT NULL,
            breed TEXT NOT NULL,
            size_category TEXT NOT NULL,
            weight_kg REAL NOT NULL,
            coat_type TEXT NOT NULL,
            vaccination_valid_until TEXT NOT NULL,
            allergies TEXT DEFAULT 'None',
            FOREIGN KEY (account_id) REFERENCES family_accounts(account_id)
        );

        CREATE TABLE IF NOT EXISTS grooming_slots (
            slot_id TEXT PRIMARY KEY,
            slot_date TEXT NOT NULL,
            start_time TEXT NOT NULL,
            duration_mins INTEGER NOT NULL,
            groomer_name TEXT NOT NULL,
            is_booked INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS bookings (
            booking_id TEXT PRIMARY KEY,
            idempotency_key TEXT UNIQUE NOT NULL,
            account_id TEXT NOT NULL,
            booked_by_member_id TEXT NOT NULL,
            pet_id TEXT NOT NULL,
            slot_id TEXT NOT NULL,
            service_type TEXT NOT NULL,
            addon_notes TEXT DEFAULT '',
            status TEXT NOT NULL DEFAULT 'CONFIRMED',
            created_date TEXT NOT NULL,
            FOREIGN KEY (account_id) REFERENCES family_accounts(account_id),
            FOREIGN KEY (booked_by_member_id) REFERENCES family_members(member_id),
            FOREIGN KEY (pet_id) REFERENCES pets(pet_id),
            FOREIGN KEY (slot_id) REFERENCES grooming_slots(slot_id)
        );

        CREATE TABLE IF NOT EXISTS ltm_facts (
            fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
            account_id TEXT NOT NULL,
            member_id TEXT,
            scope TEXT NOT NULL CHECK(scope IN ('shared', 'private')),
            category TEXT NOT NULL,
            fact_key TEXT NOT NULL,
            fact_value TEXT NOT NULL,
            updated_date TEXT NOT NULL,
            UNIQUE(account_id, member_id, scope, fact_key)
        );

        CREATE TABLE IF NOT EXISTS conversation_sessions (
            session_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            member_id TEXT NOT NULL,
            session_date TEXT NOT NULL,
            state_json TEXT NOT NULL,
            history_json TEXT NOT NULL,
            summary_text TEXT DEFAULT ''
        );
        """
    )

    cur.execute("SELECT COUNT(*) FROM family_accounts")
    if cur.fetchone()[0] == 0:
        cur.executemany(
            "INSERT INTO family_accounts VALUES (?, ?, ?, ?, ?)",
            [
                ("FAM_101", "Sharma Household", "42 Lotus Enclave, Malviya Nagar", "PawPlus Family (4 Baths/Mo)", 3),
                ("FAM_202", "Verma Household", "18 Green Park Avenue", "Standard Pay-As-You-Go", 0),
            ],
        )

        cur.executemany(
            "INSERT INTO family_members VALUES (?, ?, ?, ?)",
            [
                ("MEM_A", "FAM_101", "Riya", "Primary"),
                ("MEM_B", "FAM_101", "Aarav", "Spouse"),
                ("MEM_C", "FAM_202", "Kabir", "Primary"),
            ],
        )

        cur.executemany(
            "INSERT INTO pets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("PET_01", "FAM_101", "Bruno", "Golden Retriever", "Large", 31.5, "Double-Coat", "2027-03-15", "Oatmeal shampoo only"),
                ("PET_02", "FAM_101", "Milo", "Beagle", "Medium", 12.0, "Short-Coat", "2026-10-01", "None"),
                ("PET_03", "FAM_202", "Coco", "Shih Tzu", "Small", 6.2, "Long-Silky", "2027-05-20", "None"),
            ],
        )

        cur.executemany(
            "INSERT INTO grooming_slots VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("SLOT_01", "2026-11-20", "10:00", 120, "Ananya", 0),
                ("SLOT_02", "2026-11-20", "10:30", 60, "Vikram", 1),   # held by BK_9002
                ("SLOT_03", "2026-11-20", "14:00", 120, "Ananya", 0),
                ("SLOT_04", "2026-11-21", "11:00", 60, "Vikram", 1),
                ("SLOT_05", "2026-11-21", "15:00", 120, "Ananya", 0),
                ("SLOT_06", "2026-11-22", "10:00", 120, "Ananya", 0),
            ],
        )

        # Generated slots for other dates (no Mondays); the fixed test dates are skipped.
        d = dt.date(2026, 11, 15)
        fixed_days = {"2026-11-20", "2026-11-21", "2026-11-22"}
        generated = []
        while d <= dt.date(2026, 12, 31):
            if d.weekday() != 0 and d.isoformat() not in fixed_days:
                for start, mins, groomer in [("10:00", 120, "Ananya"), ("12:30", 60, "Vikram"), ("14:00", 120, "Ananya"), ("16:00", 60, "Vikram")]:
                    generated.append((f"SLOT_{d:%Y%m%d}_{start.replace(':', '')}", d.isoformat(), start, mins, groomer, 0))
            d += dt.timedelta(days=1)
        cur.executemany("INSERT INTO grooming_slots VALUES (?, ?, ?, ?, ?, ?)", generated)
        cur.executemany(
            "INSERT INTO bookings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("BK_9001", "seed_hash_9001", "FAM_101", "MEM_A", "PET_01", "SLOT_04", "Full Groom", "Blue bandana", "CONFIRMED", "2026-11-14"),
                ("BK_9002", "seed_hash_9002", "FAM_202", "MEM_C", "PET_03", "SLOT_02", "Bath & Nail Trim", "", "CONFIRMED", "2026-11-14"),
            ],
        )

        cur.executemany(
            "INSERT INTO ltm_facts (account_id, member_id, scope, category, fact_key, fact_value, updated_date) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("FAM_101", None, "shared", "account", "home_address", "42 Lotus Enclave, Malviya Nagar", "2026-11-01"),
                ("FAM_101", None, "shared", "account", "membership_plan", "PawPlus Family (4 Baths/Mo)", "2026-11-01"),
                ("FAM_101", "MEM_A", "private", "preference", "reminder_channel", "WhatsApp 2 hours before", "2026-11-05"),
                ("FAM_101", "MEM_B", "private", "preference", "preferred_groomer", "Vikram", "2026-11-06"),
            ],
        )

    conn.commit()
    conn.close()


if __name__ == "__main__":
    init_db(reset=True)
    print("Database initialized successfully at", DB_PATH)