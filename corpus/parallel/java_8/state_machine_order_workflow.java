import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * E-commerce Order Finite State Machine Workflow.
 * Manages order lifecycle transitions with strict guard rules and audit logging.
 */
class state_machine_order_workflow {

    public enum OrderState {
        CREATED,
        PAYMENT_PENDING,
        PAID,
        SHIPPED,
        DELIVERED,
        CANCELLED,
        REFUNDED
    }

    public enum OrderEvent {
        SUBMIT_FOR_PAYMENT,
        CONFIRM_PAYMENT,
        SHIP_ORDER,
        DELIVER_ORDER,
        CANCEL_ORDER,
        REFUND_ORDER
    }

    public static class TransitionRecord {
        private final OrderState fromState;
        private final OrderEvent event;
        private final OrderState toState;
        private final String reason;

        public TransitionRecord(OrderState fromState, OrderEvent event, OrderState toState, String reason) {
            this.fromState = fromState;
            this.event = event;
            this.toState = toState;
            this.reason = reason;
        }

        public OrderState getFromState() { return fromState; }
        public OrderEvent getEvent() { return event; }
        public OrderState getToState() { return toState; }
        public String getReason() { return reason; }
    }

    public static class OrderWorkflowEngine {
        private final String orderId;
        private OrderState currentState;
        private final List<TransitionRecord> history;
        private static final Map<String, OrderState> TRANSITIONS = new HashMap<>();

        static {
            TRANSITIONS.put("CREATED:SUBMIT_FOR_PAYMENT", OrderState.PAYMENT_PENDING);
            TRANSITIONS.put("CREATED:CANCEL_ORDER", OrderState.CANCELLED);
            TRANSITIONS.put("PAYMENT_PENDING:CONFIRM_PAYMENT", OrderState.PAID);
            TRANSITIONS.put("PAYMENT_PENDING:CANCEL_ORDER", OrderState.CANCELLED);
            TRANSITIONS.put("PAID:SHIP_ORDER", OrderState.SHIPPED);
            TRANSITIONS.put("PAID:REFUND_ORDER", OrderState.REFUNDED);
            TRANSITIONS.put("SHIPPED:DELIVER_ORDER", OrderState.DELIVERED);
            TRANSITIONS.put("DELIVERED:REFUND_ORDER", OrderState.REFUNDED);
        }

        public OrderWorkflowEngine(String orderId) {
            this.orderId = orderId;
            this.currentState = OrderState.CREATED;
            this.history = new ArrayList<>();
        }

        public boolean transition(OrderEvent event, String reason) {
            String key = currentState.name() + ":" + event.name();
            if (!TRANSITIONS.containsKey(key)) {
                return false;
            }
            OrderState nextState = TRANSITIONS.get(key);
            history.add(new TransitionRecord(currentState, event, nextState, reason));
            currentState = nextState;
            return true;
        }

        public OrderState getCurrentState() {
            return currentState;
        }

        public boolean isTerminal() {
            return currentState == OrderState.CANCELLED ||
                   currentState == OrderState.REFUNDED ||
                   currentState == OrderState.DELIVERED;
        }

        public List<TransitionRecord> getHistory() {
            return history;
        }
    }

    public static void main(String[] args) {
        OrderWorkflowEngine engine = new OrderWorkflowEngine("ORD-90210");
        if (!engine.transition(OrderEvent.SUBMIT_FOR_PAYMENT, "Customer checkout")) {
            throw new IllegalStateException("Failed to submit for payment");
        }
        if (engine.transition(OrderEvent.SHIP_ORDER, "Premature shipping")) {
            throw new IllegalStateException("Should not ship unpaid order");
        }
        if (!engine.transition(OrderEvent.CONFIRM_PAYMENT, "Payment confirmed")) {
            throw new IllegalStateException("Failed to confirm payment");
        }
        if (!engine.transition(OrderEvent.SHIP_ORDER, "Shipped by warehouse")) {
            throw new IllegalStateException("Failed to ship order");
        }
        if (!engine.transition(OrderEvent.DELIVER_ORDER, "Delivered to customer")) {
            throw new IllegalStateException("Failed to deliver order");
        }

        List<TransitionRecord> history = engine.getHistory();
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < history.size(); i++) {
            if (i > 0) sb.append(";");
            sb.append(history.get(i).getFromState().name()).append("->").append(history.get(i).getToState().name());
        }
        System.out.println("STATE_FLOW:" + sb.toString() + ";TERMINAL:" + engine.isTerminal());
    }
}
// [END_LOGIC_BLOCK]
