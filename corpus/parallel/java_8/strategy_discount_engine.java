import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Multi-tier Discount Calculation Engine using Strategy Pattern.
 * Implements composable discount rules with spend thresholds, VIP tier bonuses, and caps.
 */
class strategy_discount_engine {

    public static class OrderContext {
        private final String orderId;
        private final double totalAmount;
        private final String customerTier;
        private final int itemCount;

        public OrderContext(String orderId, double totalAmount, String customerTier, int itemCount) {
            this.orderId = orderId;
            this.totalAmount = totalAmount;
            this.customerTier = customerTier;
            this.itemCount = itemCount;
        }

        public String getOrderId() { return orderId; }
        public double getTotalAmount() { return totalAmount; }
        public String getCustomerTier() { return customerTier; }
        public int getItemCount() { return itemCount; }
    }

    public static class DiscountOutcome {
        private final double amount;
        private final String description;

        public DiscountOutcome(double amount, String description) {
            this.amount = amount;
            this.description = description;
        }

        public double getAmount() { return amount; }
        public String getDescription() { return description; }
    }

    public interface DiscountStrategy {
        DiscountOutcome evaluate(OrderContext order);
    }

    public static class ThresholdDiscountStrategy implements DiscountStrategy {
        private final double threshold;
        private final double discountValue;

        public ThresholdDiscountStrategy(double threshold, double discountValue) {
            this.threshold = threshold;
            this.discountValue = discountValue;
        }

        @Override
        public DiscountOutcome evaluate(OrderContext order) {
            if (order.getTotalAmount() >= threshold) {
                return new DiscountOutcome(discountValue, "Threshold(" + threshold + "->" + discountValue + ")");
            }
            return new DiscountOutcome(0.0, "");
        }
    }

    public static class PercentageDiscountStrategy implements DiscountStrategy {
        private final double percentage;
        private final double maxDiscount;

        public PercentageDiscountStrategy(double percentage, double maxDiscount) {
            this.percentage = percentage;
            this.maxDiscount = maxDiscount;
        }

        @Override
        public DiscountOutcome evaluate(OrderContext order) {
            double raw = order.getTotalAmount() * percentage;
            double applied = Math.min(raw, maxDiscount);
            return new DiscountOutcome(applied, "Percentage(" + (int)(percentage * 100) + "%)");
        }
    }

    public static class VipTierDiscountStrategy implements DiscountStrategy {
        private final Map<String, Double> tierRates = new HashMap<>();

        public VipTierDiscountStrategy() {
            tierRates.put("STANDARD", 0.0);
            tierRates.put("GOLD", 0.05);
            tierRates.put("PLATINUM", 0.10);
        }

        @Override
        public DiscountOutcome evaluate(OrderContext order) {
            Double rate = tierRates.get(order.getCustomerTier());
            if (rate != null && rate > 0.0) {
                return new DiscountOutcome(order.getTotalAmount() * rate, "VIP(" + order.getCustomerTier() + ")");
            }
            return new DiscountOutcome(0.0, "");
        }
    }

    public static class CompositeEngine {
        private final List<DiscountStrategy> strategies;
        private final double overallCapRatio;

        public CompositeEngine(List<DiscountStrategy> strategies, double overallCapRatio) {
            this.strategies = strategies;
            this.overallCapRatio = overallCapRatio;
        }

        public double[] calculate(OrderContext order) {
            double totalDiscount = 0.0;
            for (DiscountStrategy strat : strategies) {
                DiscountOutcome outcome = strat.evaluate(order);
                if (outcome.getAmount() > 0.0) {
                    totalDiscount += outcome.getAmount();
                }
            }
            double maxAllowed = order.getTotalAmount() * overallCapRatio;
            double effectiveDiscount = Math.min(totalDiscount, maxAllowed);
            double finalPayable = order.getTotalAmount() - effectiveDiscount;
            return new double[]{effectiveDiscount, finalPayable};
        }
    }

    public static void main(String[] args) {
        List<DiscountStrategy> strats = Arrays.asList(
            new ThresholdDiscountStrategy(100.0, 15.0),
            new PercentageDiscountStrategy(0.10, 30.0),
            new VipTierDiscountStrategy()
        );
        CompositeEngine engine = new CompositeEngine(strats, 0.5);
        OrderContext order = new OrderContext("ORD-5544", 200.0, "PLATINUM", 4);

        double[] results = engine.calculate(order);
        double discount = results[0];
        double finalPay = results[1];

        if (Math.abs(discount - 55.0) > 1e-4 || Math.abs(finalPay - 145.0) > 1e-4) {
            throw new IllegalStateException("Discount calculation mismatch: " + discount + ", " + finalPay);
        }

        System.out.println(String.format("DISCOUNT:%.2f;FINAL_PAY:%.2f", discount, finalPay));
    }
}
// [END_LOGIC_BLOCK]
