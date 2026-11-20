"""E-commerce Order Finite State Machine Workflow.

Models order lifecycle transitions with strict state guards, event validation,
and immutable transition audit logging.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto


class OrderState(Enum):
    """Lifecycle states of an e-commerce order."""

    CREATED = auto()
    PAYMENT_PENDING = auto()
    PAID = auto()
    SHIPPED = auto()
    DELIVERED = auto()
    CANCELLED = auto()
    REFUNDED = auto()


class OrderEvent(Enum):
    """Allowed transition events in the order workflow."""

    SUBMIT_FOR_PAYMENT = auto()
    CONFIRM_PAYMENT = auto()
    SHIP_ORDER = auto()
    DELIVER_ORDER = auto()
    CANCEL_ORDER = auto()
    REFUND_ORDER = auto()


@dataclass(frozen=True)
class TransitionRecord:
    """Audit log entry capturing state transition details."""

    from_state: OrderState
    event: OrderEvent
    to_state: OrderState
    reason: str


class OrderWorkflowEngine:
    """Finite State Machine enforcing valid order lifecycle transitions."""

    # Valid transitions mapping: (CurrentState, Event) -> NextState
    TRANSITIONS: dict[tuple[OrderState, OrderEvent], OrderState] = {
        (OrderState.CREATED, OrderEvent.SUBMIT_FOR_PAYMENT): OrderState.PAYMENT_PENDING,
        (OrderState.CREATED, OrderEvent.CANCEL_ORDER): OrderState.CANCELLED,
        (OrderState.PAYMENT_PENDING, OrderEvent.CONFIRM_PAYMENT): OrderState.PAID,
        (OrderState.PAYMENT_PENDING, OrderEvent.CANCEL_ORDER): OrderState.CANCELLED,
        (OrderState.PAID, OrderEvent.SHIP_ORDER): OrderState.SHIPPED,
        (OrderState.PAID, OrderEvent.REFUND_ORDER): OrderState.REFUNDED,
        (OrderState.SHIPPED, OrderEvent.DELIVER_ORDER): OrderState.DELIVERED,
        (OrderState.DELIVERED, OrderEvent.REFUND_ORDER): OrderState.REFUNDED,
    }

    def __init__(self, order_id: str) -> None:
        self.order_id: str = order_id
        self.current_state: OrderState = OrderState.CREATED
        self.history: list[TransitionRecord] = []

    def transition(self, event: OrderEvent, reason: str = "") -> bool:
        """Attempt to transition order to next state based on incoming event."""
        key = (self.current_state, event)
        if key not in self.TRANSITIONS:
            return False

        next_state = self.TRANSITIONS[key]
        record = TransitionRecord(
            from_state=self.current_state,
            event=event,
            to_state=next_state,
            reason=reason,
        )
        self.history.append(record)
        self.current_state = next_state
        return True

    def is_terminal(self) -> bool:
        """Check if current order state is final and cannot transition further."""
        return self.current_state in (OrderState.CANCELLED, OrderState.REFUNDED, OrderState.DELIVERED)


def execute_workflow_test() -> tuple[list[str], bool, bool]:
    """Execute order workflow test exercising valid paths and rejected transitions."""
    engine = OrderWorkflowEngine(order_id="ORD-90210")

    # Step 1: Submit for payment
    assert engine.transition(OrderEvent.SUBMIT_FOR_PAYMENT, "Customer clicked checkout")
    assert engine.current_state == OrderState.PAYMENT_PENDING

    # Step 2: Cannot ship while unpaid
    assert not engine.transition(OrderEvent.SHIP_ORDER, "Illegal premature shipping attempt")

    # Step 3: Confirm payment
    assert engine.transition(OrderEvent.CONFIRM_PAYMENT, "Payment gateway callback success")
    assert engine.current_state == OrderState.PAID

    # Step 4: Ship
    assert engine.transition(OrderEvent.SHIP_ORDER, "Warehouse handed to carrier")
    assert engine.current_state == OrderState.SHIPPED

    # Step 5: Deliver
    assert engine.transition(OrderEvent.DELIVER_ORDER, "Package signed by customer")
    assert engine.current_state == OrderState.DELIVERED

    # Terminal state check
    is_done = engine.is_terminal()
    history_states = [f"{rec.from_state.name}->{rec.to_state.name}" for rec in engine.history]

    return history_states, is_done, True


if __name__ == "__main__":
    records, terminal, valid = execute_workflow_test()
    print(f"STATE_FLOW:{';'.join(records)};TERMINAL:{terminal}")

# [END_LOGIC_BLOCK]
