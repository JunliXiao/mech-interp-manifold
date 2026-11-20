"""Synchronous In-Memory Event Bus Pattern.

Provides decoupled pub/sub event distribution with typed events,
priority handling, and deterministic delivery tracking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class Event:
    """Base event model carrying event topic and immutable payload."""

    topic: str
    payload: str
    sequence_id: int


@dataclass(frozen=True)
class DeliveryReport:
    """Execution receipt summarizing dispatched event counts."""

    topic: str
    delivered_count: int
    success: bool


class EventBus:
    """Synchronous in-memory event distribution bus."""

    def __init__(self) -> None:
        self.subscribers: dict[str, list[tuple[int, Callable[[Event], None]]]] = {}
        self.published_events: list[Event] = []
        self._next_sub_id: int = 1

    def subscribe(self, topic: str, handler: Callable[[Event], None]) -> int:
        """Register an event handler for a topic. Returns a subscription ID."""
        if not topic:
            raise ValueError("Topic cannot be empty")
        sub_id = self._next_sub_id
        self._next_sub_id += 1

        if topic not in self.subscribers:
            self.subscribers[topic] = []
        self.subscribers[topic].append((sub_id, handler))
        return sub_id

    def unsubscribe(self, topic: str, subscription_id: int) -> bool:
        """Remove a subscription by ID. Returns True if removed."""
        if topic not in self.subscribers:
            return False
        original_len = len(self.subscribers[topic])
        self.subscribers[topic] = [
            (sid, h) for (sid, h) in self.subscribers[topic] if sid != subscription_id
        ]
        return len(self.subscribers[topic]) < original_len

    def publish(self, topic: str, payload: str) -> DeliveryReport:
        """Synchronously deliver an event to all registered topic listeners."""
        seq_id = len(self.published_events) + 1
        event = Event(topic=topic, payload=payload, sequence_id=seq_id)
        self.published_events.append(event)

        delivered = 0
        handlers = self.subscribers.get(topic, [])
        for _, handler in handlers:
            handler(event)
            delivered += 1

        return DeliveryReport(topic=topic, delivered_count=delivered, success=True)


def execute_event_bus_test() -> tuple[list[str], int]:
    """Test subscription, dispatching, and unsubscription lifecycle."""
    bus = EventBus()
    received_logs: list[str] = []

    def audit_logger(evt: Event) -> None:
        received_logs.append(f"AUDIT:{evt.topic}:{evt.payload}")

    def metrics_collector(evt: Event) -> None:
        received_logs.append(f"METRIC:{evt.topic}:{evt.payload}")

    # Register listeners
    sub_id1 = bus.subscribe("user.created", audit_logger)
    sub_id2 = bus.subscribe("user.created", metrics_collector)
    bus.subscribe("order.placed", audit_logger)

    # Publish events
    r1 = bus.publish("user.created", "Alice")
    assert r1.delivered_count == 2, f"Expected 2 deliveries, got {r1.delivered_count}"

    # Unsubscribe one listener and publish again
    bus.unsubscribe("user.created", sub_id2)
    r2 = bus.publish("user.created", "Bob")
    assert r2.delivered_count == 1, f"Expected 1 delivery, got {r2.delivered_count}"

    # Publish on another topic
    r3 = bus.publish("order.placed", "ORD-101")
    assert r3.delivered_count == 1

    expected_logs = [
        "AUDIT:user.created:Alice",
        "METRIC:user.created:Alice",
        "AUDIT:user.created:Bob",
        "AUDIT:order.placed:ORD-101",
    ]
    assert received_logs == expected_logs, f"Unexpected logs: {received_logs}"
    return received_logs, len(bus.published_events)


if __name__ == "__main__":
    logs, event_count = execute_event_bus_test()
    print(f"DELIVERED_EVENTS:{event_count};LOGS:{';'.join(logs)}")

# [END_LOGIC_BLOCK]
