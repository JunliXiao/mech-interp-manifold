import java.util.ArrayList;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;

/**
 * Synchronous In-Memory Event Bus Pattern.
 * Implements decoupled publish-subscribe message routing with deterministic execution.
 */
class observer_event_bus {

    public static class Event {
        private final String topic;
        private final String payload;
        private final int sequenceId;

        public Event(String topic, String payload, int sequenceId) {
            this.topic = topic;
            this.payload = payload;
            this.sequenceId = sequenceId;
        }

        public String getTopic() { return topic; }
        public String getPayload() { return payload; }
        public int getSequenceId() { return sequenceId; }
    }

    public interface EventHandler {
        void handle(Event event);
    }

    public static class Subscription {
        final int id;
        final EventHandler handler;

        public Subscription(int id, EventHandler handler) {
            this.id = id;
            this.handler = handler;
        }
    }

    public static class EventBusEngine {
        private final Map<String, List<Subscription>> subscribers = new HashMap<>();
        private final List<Event> publishedEvents = new ArrayList<>();
        private int nextSubId = 1;

        public int subscribe(String topic, EventHandler handler) {
            if (topic == null || topic.isEmpty()) {
                throw new IllegalArgumentException("Topic cannot be empty");
            }
            int subId = nextSubId++;
            if (!subscribers.containsKey(topic)) {
                subscribers.put(topic, new ArrayList<Subscription>());
            }
            subscribers.get(topic).add(new Subscription(subId, handler));
            return subId;
        }

        public boolean unsubscribe(String topic, int subscriptionId) {
            if (!subscribers.containsKey(topic)) {
                return false;
            }
            List<Subscription> list = subscribers.get(topic);
            Iterator<Subscription> it = list.iterator();
            while (it.hasNext()) {
                if (it.next().id == subscriptionId) {
                    it.remove();
                    return true;
                }
            }
            return false;
        }

        public int publish(String topic, String payload) {
            int seq = publishedEvents.size() + 1;
            Event event = new Event(topic, payload, seq);
            publishedEvents.add(event);

            int delivered = 0;
            if (subscribers.containsKey(topic)) {
                List<Subscription> handlers = subscribers.get(topic);
                for (int i = 0; i < handlers.size(); i++) {
                    handlers.get(i).handler.handle(event);
                    delivered++;
                }
            }
            return delivered;
        }

        public int getPublishedCount() {
            return publishedEvents.size();
        }
    }

    public static void main(String[] args) {
        EventBusEngine bus = new EventBusEngine();
        final List<String> logs = new ArrayList<>();

        EventHandler audit = new EventHandler() {
            @Override
            public void handle(Event event) {
                logs.add("AUDIT:" + event.getTopic() + ":" + event.getPayload());
            }
        };

        EventHandler metric = new EventHandler() {
            @Override
            public void handle(Event event) {
                logs.add("METRIC:" + event.getTopic() + ":" + event.getPayload());
            }
        };

        int sub1 = bus.subscribe("user.created", audit);
        int sub2 = bus.subscribe("user.created", metric);
        bus.subscribe("order.placed", audit);

        int d1 = bus.publish("user.created", "Alice");
        if (d1 != 2) throw new IllegalStateException("Expected 2 deliveries");

        bus.unsubscribe("user.created", sub2);
        int d2 = bus.publish("user.created", "Bob");
        if (d2 != 1) throw new IllegalStateException("Expected 1 delivery");

        int d3 = bus.publish("order.placed", "ORD-101");
        if (d3 != 1) throw new IllegalStateException("Expected 1 delivery");

        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < logs.size(); i++) {
            if (i > 0) sb.append(";");
            sb.append(logs.get(i));
        }
        System.out.println("DELIVERED_EVENTS:" + bus.getPublishedCount() + ";LOGS:" + sb.toString());
    }
}
// [END_LOGIC_BLOCK]
