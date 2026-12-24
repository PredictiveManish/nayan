"""nayan.routing -- which model answers this request, and why.

The policy is the user's, expressed as explicit rules. There is no model
deciding which model to use: an opaque selector is the thing this feature
exists to replace.

Resolution order, first match wins:

1. **explicit**  the request named a registered alias
2. **rule**      a task name matched an enabled rule, highest priority first
3. **default**   the policy's default model
4. otherwise the request fails with a reason, not a guess

The result always carries the rule that matched, so a developer can see exactly
why a model was chosen.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Rule:
    task: str  # "coding", "summarise", ... matched case-insensitively
    model: str  # registry alias
    priority: int = 100  # lower number wins
    enabled: bool = True
    note: str = ""


@dataclass
class Decision:
    model: str  # registry alias chosen
    reason: str  # "explicit" | "rule" | "default"
    rule: dict[str, Any] | None = None
    task: str | None = None
    requested: str | None = None
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Policy:
    rules: list[Rule] = field(default_factory=list)
    default: str = ""
    fallback: str = ""  # tried once when the chosen model fails

    # -- editing ------------------------------------------------------------
    def add_rule(self, rule: Rule) -> Rule:
        self.rules.append(rule)
        self.rules.sort(key=lambda r: r.priority)
        return rule

    def remove_rule(self, task: str) -> bool:
        before = len(self.rules)
        self.rules = [r for r in self.rules if r.task.lower() != task.lower()]
        return len(self.rules) != before

    def to_dict(self) -> dict[str, Any]:
        return {
            "rules": [asdict(r) for r in self.rules],
            "default": self.default,
            "fallback": self.fallback,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Policy":
        rules = [Rule(**r) for r in d.get("rules", []) if isinstance(r, dict)]
        return cls(rules=rules, default=d.get("default", ""), fallback=d.get("fallback", ""))

    # -- resolution ---------------------------------------------------------
    def resolve(
        self,
        requested: str | None,
        task: str | None,
        known: list[str],
    ) -> Decision | None:
        """Pick an alias. Returns None when nothing can be chosen."""
        if requested and requested in known:
            return Decision(
                model=requested,
                reason="explicit",
                requested=requested,
                explanation=f"the request named {requested!r}, which is registered",
            )

        if task:
            for r in sorted(self.rules, key=lambda x: x.priority):
                if r.enabled and r.task.lower() == task.lower() and r.model in known:
                    return Decision(
                        model=r.model,
                        reason="rule",
                        task=task,
                        rule=asdict(r),
                        requested=requested,
                        explanation=f"task {task!r} matched a rule pointing at {r.model!r} "
                        f"(priority {r.priority})",
                    )

        if self.default and self.default in known:
            why = "no task matched" if task else "no task was given"
            return Decision(
                model=self.default,
                reason="default",
                task=task,
                requested=requested,
                explanation=f"{why}, so the default {self.default!r} was used",
            )

        return None

    def fallback_for(self, chosen: str, known: list[str]) -> str | None:
        """The single model to try once if `chosen` fails. Never the same one."""
        if self.fallback and self.fallback in known and self.fallback != chosen:
            return self.fallback
        return None
