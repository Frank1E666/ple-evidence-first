"""Serial-call accounting for the Qwen pilot; no network or credentials here.

Reserve the model's full 1M prompt allowance before each call. This deliberately
over-reserves, rather than pretending a local character count is a tokenizer.
An uncertain response retains its reservation and stops the experiment. Rates
must be confirmed for the actual endpoint before this policy is used remotely.
"""

from dataclasses import dataclass
from decimal import Decimal


class BudgetStop(RuntimeError):
    pass


class UsageUnknown(RuntimeError):
    pass


@dataclass
class CallBudget:
    cap: Decimal = Decimal("2.00")
    input_rate: Decimal = Decimal("0.8")
    output_rate: Decimal = Decimal("2.7")
    prompt_ceiling: int = 1_000_000
    output_ceiling: int = 8192
    max_calls: int = 64
    spent: Decimal = Decimal("0")
    reserved: Decimal = Decimal("0")
    calls: int = 0
    unknown: bool = False

    def cost(self, inputs, outputs):
        return (inputs * self.input_rate + outputs * self.output_rate) / 1_000_000

    def admit(self):
        if self.unknown or self.reserved:
            raise UsageUnknown("An unsettled request must not be retried")
        reserve = self.cost(self.prompt_ceiling, self.output_ceiling)
        if self.calls >= self.max_calls or self.spent + reserve > self.cap:
            raise BudgetStop("Insufficient budget for the next worst-case request")
        self.reserved = reserve
        self.calls += 1
        return reserve

    def settle(self, inputs, outputs):
        if not self.reserved:
            raise RuntimeError("No request to settle")
        if (type(inputs) is not int or type(outputs) is not int
                or not 0 <= inputs <= self.prompt_ceiling
                or not 0 <= outputs <= self.output_ceiling):
            self.mark_unknown()
            raise UsageUnknown("Missing or out-of-contract provider usage")
        self.spent += self.cost(inputs, outputs)
        self.reserved = Decimal("0")

    def mark_unknown(self):
        self.unknown = True

    def record(self):
        return {"calls": self.calls, "settled_cny": str(self.spent),
                "unsettled_reserved_cny": str(self.reserved),
                "usage_unknown": self.unknown, "cap_cny": str(self.cap)}
