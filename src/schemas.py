from typing import List, Literal, Optional
from pydantic import BaseModel, Field


# Task 3(a): Optional fields allow incomplete requests to be represented before required arguments are checked.
class ToolArgs(BaseModel):
    pet_name: Optional[str] = None
    service_type: Optional[str] = None
    preferred_date: Optional[str] = None
    slot_id: Optional[str] = None
    booking_id: Optional[str] = None
    addon_notes: Optional[str] = None


# Task 3(a): The structured output restricts tool names to the supported operations; execution still requires code-level checks.
class AgentTurnOutput(BaseModel):
    thought: str = Field(..., description="Step-by-step reasoning about user intent, memory, and next action.")
    route: Literal["faq_static", "single_lookup", "react_agent", "out_of_scope"]
    intent: Literal[
        "faq",
        "check_slots",
        "view_bookings",
        "book_grooming",
        "reschedule_grooming",
        "cancel_grooming",
        "memory_query",
        "memory_update",
        "memory_forget",
        "confirm_action",
        "deny_action",
        "clarify_missing",
        "out_of_scope",
    ]
    pet_name: Optional[str] = None
    service_type: Optional[Literal["Full Groom", "Bath & Nail Trim", "De-shedding", "Express Nail Trim"]] = None
    preferred_date: Optional[str] = Field(None, description="YYYY-MM-DD format if provided")
    preferred_time: Optional[str] = Field(None, description="HH:MM 24h format if provided")
    slot_id: Optional[str] = None
    booking_id: Optional[str] = None
    memory_scope: Optional[Literal["shared", "private"]] = None
    memory_key: Optional[str] = Field(
        None,
        description="snake_case key. Prefer: reminder_channel, preferred_groomer, pickup_time, home_address, membership_plan, shampoo_preference, allergy_note. "
        "Reuse the same key when a preference changes so the new value replaces the old one.",
    )
    memory_value: Optional[str] = Field(None, description="The preference itself (e.g. 'morning'), never true/false.")
    missing_fields: List[str] = Field(default_factory=list)
    tool_to_call: Optional[
        Literal[
            "check_slots",
            "get_pet_and_bookings",
            "book_grooming",
            "reschedule_grooming",
            "cancel_grooming",
        ]
    ] = None
    tool_args: ToolArgs = Field(default_factory=ToolArgs)
    requires_confirmation: bool = False
    is_final_response: bool = False
    customer_reply: str = Field(
        ...,
        description="Polite, grounded message to show the customer if final or asking for clarification/confirmation.",
    )


def validate_business_rules(parsed: AgentTurnOutput, session_date: str) -> Optional[str]:
    """
    Stage 2 code-level guardrail (Task 2c).
    Returns None if valid, or a specific error message fed back to the LLM for recovery.
    """
    if parsed.preferred_date and parsed.preferred_date < session_date:
        return f"Business rule error: preferred_date ({parsed.preferred_date}) cannot be earlier than current session_date ({session_date})."

    # The confirmation gate is enforced in ServiceMateAgent, not by a model flag.

    if parsed.route == "out_of_scope" and parsed.tool_to_call is not None:
        return "Policy error: out_of_scope requests must never invoke domain tools."

    return None