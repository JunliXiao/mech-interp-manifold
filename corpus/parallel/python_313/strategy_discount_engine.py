"""Multi-tier Discount Calculation Engine using Strategy Pattern.

Applies composable discount rules with thresholds, customer tier bonuses,
and maximum deduction caps.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class OrderContext:
    """Context object carrying order attributes for discount evaluation."""

    order_id: str
    total_amount: float
    customer_tier: str  # "STANDARD", "GOLD", "PLATINUM"
    item_count: int


@dataclass(frozen=True)
class DiscountBreakdown:
    """Outcome detailing applied discount amount and final payable sum."""

    original_amount: float
    discount_amount: float
    final_amount: float
    applied_rules: list[str]


class DiscountStrategy(ABC):
    """Abstract Strategy defining the discount calculation contract."""

    @abstractmethod
    def evaluate(self, order: OrderContext) -> tuple[float, str]:
        """Compute applicable discount and strategy identifier."""
        pass


class ThresholdFixedDiscountStrategy(DiscountStrategy):
    """Grants a fixed deduction when minimum spend threshold is satisfied."""

    def __init__(self, threshold: float, discount_value: float) -> None:
        self.threshold: float = threshold
        self.discount_value: float = discount_value

    def evaluate(self, order: OrderContext) -> tuple[float, str]:
        if order.total_amount >= self.threshold:
            return self.discount_value, f"Threshold({self.threshold}->{self.discount_value})"
        return 0.0, ""


class PercentageDiscountStrategy(DiscountStrategy):
    """Grants a percentage discount on the entire order amount."""

    def __init__(self, percentage: float, max_discount: float) -> None:
        self.percentage: float = percentage
        self.max_discount: float = max_discount

    def evaluate(self, order: OrderContext) -> tuple[float, str]:
        raw_discount = order.total_amount * self.percentage
        applied = min(raw_discount, self.max_discount)
        return applied, f"Percentage({int(self.percentage * 100)}% capped at {self.max_discount})"


class VipTierDiscountStrategy(DiscountStrategy):
    """Grants loyalty deductions tailored to customer VIP tier."""

    TIER_RATES: dict[str, float] = {
        "STANDARD": 0.0,
        "GOLD": 0.05,
        "PLATINUM": 0.10,
    }

    def evaluate(self, order: OrderContext) -> tuple[float, str]:
        rate = self.TIER_RATES.get(order.customer_tier, 0.0)
        if rate > 0.0:
            return order.total_amount * rate, f"VIP({order.customer_tier}:{int(rate * 100)}%)"
        return 0.0, ""


class CompositeDiscountEngine:
    """Combines multiple strategies and applies the best savings under overall cap."""

    def __init__(self, strategies: list[DiscountStrategy], overall_cap_ratio: float = 0.5) -> None:
        self.strategies: list[DiscountStrategy] = list(strategies)
        self.overall_cap_ratio: float = overall_cap_ratio

    def calculate(self, order: OrderContext) -> DiscountBreakdown:
        """Evaluate all strategies and accumulate total savings within cap."""
        applied_rules: list[str] = []
        total_discount: float = 0.0

        for strat in self.strategies:
            discount, desc = strat.evaluate(order)
            if discount > 0.0:
                total_discount += discount
                applied_rules.append(desc)

        # Apply maximum allowable savings ceiling
        max_allowed_discount = order.total_amount * self.overall_cap_ratio
        effective_discount = round(min(total_discount, max_allowed_discount), 2)
        final_payable = round(order.total_amount - effective_discount, 2)

        return DiscountBreakdown(
            original_amount=order.total_amount,
            discount_amount=effective_discount,
            final_amount=final_payable,
            applied_rules=applied_rules,
        )


def execute_discount_test() -> tuple[float, float]:
    """Test composite discounts on a high-tier customer order."""
    engine = CompositeDiscountEngine(
        strategies=[
            ThresholdFixedDiscountStrategy(threshold=100.0, discount_value=15.0),
            PercentageDiscountStrategy(percentage=0.10, max_discount=30.0),
            VipTierDiscountStrategy(),
        ],
        overall_cap_ratio=0.5,
    )

    order = OrderContext(
        order_id="ORD-5544",
        total_amount=200.0,
        customer_tier="PLATINUM",
        item_count=4,
    )

    result = engine.calculate(order)
    # Expected:
    # Threshold: 15.0
    # Percentage (10% of 200): 20.0 (capped at 30) -> 20.0
    # VIP (Platinum 10% of 200): 20.0
    # Total sum: 55.0, cap: 50% of 200 = 100.0 -> effective discount = 55.0
    # Final payable = 145.0
    assert abs(result.discount_amount - 55.0) < 1e-4, f"Expected 55.0, got {result.discount_amount}"
    assert abs(result.final_amount - 145.0) < 1e-4, f"Expected 145.0, got {result.final_amount}"

    return result.discount_amount, result.final_amount


if __name__ == "__main__":
    discount, final_pay = execute_discount_test()
    print(f"DISCOUNT:{discount:.2f};FINAL_PAY:{final_pay:.2f}")

# [END_LOGIC_BLOCK]
