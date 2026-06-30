"""Deterministic KYC policy engine.

Pure, LLM-free evaluation of extracted policy fields against a configurable
policy. The LLM's job is only to map evidence to fields (producing
``PolicyFieldExtraction`` values); *every* pass/fail/block decision is made here
and is fully deterministic and reproducible.

Supported rules:

* ``required`` — field must be present.
* ``required_if`` — field becomes required when a context value or another
  field's value matches a trigger.
* ``must_be_declared`` — field must be explicitly declared (stronger than
  required; absence is always a blocking gap).
* ``allowed_values`` — present value must be in an allowed set.
* ``field_dependencies`` — if a field is present, its dependencies must be too.

Fields may be scoped by ``applies_to_client_types`` / ``applies_to_onboarding_types``;
non-applicable fields are skipped.
"""

from __future__ import annotations

from agent_library.kyc_validator.models import (
    ComplianceGap,
    KYCPolicy,
    MissingItem,
    PolicyContext,
    PolicyEvaluation,
    PolicyField,
    PolicyFieldExtraction,
    ValidationFinding,
)

# Only genuine null sentinels. NOT "none"/"unknown" — those can be legitimate
# declared values (e.g. pep_status="none" means "declared: not a PEP"). The LLM's
# `present` flag is the primary signal; this only catches blank/placeholder text.
_EMPTY_TOKENS = {"", "null", "n/a", "na"}


class PolicyEngine:
    """Evaluate extracted policy fields against a :class:`KYCPolicy`."""

    def __init__(self, policy: KYCPolicy) -> None:
        self.policy = policy

    # ----- public API ------------------------------------------------------ #
    def evaluate(
        self,
        extracted: dict[str, PolicyFieldExtraction],
        *,
        context: PolicyContext | None = None,
        block_on_warning: bool = False,
        min_field_confidence: float = 0.0,
    ) -> PolicyEvaluation:
        context = context or PolicyContext()
        blocking_severities = {"blocking"} | ({"warning"} if block_on_warning else set())

        findings: list[ValidationFinding] = []
        missing: list[MissingItem] = []
        gaps: list[ComplianceGap] = []

        for field in self.policy.fields:
            if not self._applies(field, context):
                continue

            extraction = extracted.get(field.name)
            present = self._has_value(extraction, min_field_confidence)

            # must_be_declared: strongest rule, checked first.
            if field.must_be_declared and not present:
                missing.append(
                    MissingItem(
                        field_name=field.name,
                        rule="must_be_declared",
                        severity=field.severity,
                        description=field.description
                        or f"'{field.name}' must be explicitly declared.",
                    )
                )
                findings.append(
                    self._fail(field, "must_be_declared", "not declared")
                )
                continue

            # required / required_if
            triggered_by = self._required_if_trigger(field, extracted, context)
            effectively_required = field.required or triggered_by is not None
            if effectively_required and not present:
                rule = "required" if field.required else "required_if"
                desc = field.description or f"'{field.name}' is required."
                if triggered_by and not field.required:
                    desc = f"{desc} (required because {triggered_by})"
                missing.append(
                    MissingItem(
                        field_name=field.name,
                        rule=rule,
                        severity=field.severity,
                        description=desc,
                    )
                )
                findings.append(self._fail(field, rule, "missing"))
                continue

            if not present:
                findings.append(
                    ValidationFinding(
                        field_name=field.name,
                        rule_applied="optional",
                        passed=True,
                        severity="info",
                        message="Optional field not present.",
                    )
                )
                continue

            # Present — value-level checks.
            value = (extraction.value or "").strip() if extraction else ""
            ok = True

            if field.allowed_values is not None:
                allowed = {v.lower() for v in field.allowed_values}
                if value.lower() not in allowed:
                    ok = False
                    gaps.append(
                        ComplianceGap(
                            field_name=field.name,
                            gap_type="allowed_values",
                            severity=field.severity,
                            detail=(
                                f"Value '{value}' is not permitted for "
                                f"'{field.name}'. Allowed: {field.allowed_values}."
                            ),
                        )
                    )

            for dep in field.field_dependencies:
                if not self._has_value(extracted.get(dep), min_field_confidence):
                    ok = False
                    gaps.append(
                        ComplianceGap(
                            field_name=dep,
                            gap_type="field_dependency",
                            severity=field.severity,
                            detail=(
                                f"'{field.name}' is present, so dependent field "
                                f"'{dep}' must also be provided."
                            ),
                        )
                    )

            findings.append(
                ValidationFinding(
                    field_name=field.name,
                    rule_applied="value_checks",
                    passed=ok,
                    severity="info" if ok else field.severity,
                    message="Present and valid." if ok else "Value-level check failed.",
                )
            )

        is_blocking = any(m.severity in blocking_severities for m in missing) or any(
            g.severity in blocking_severities for g in gaps
        )
        reason = self._build_reason(is_blocking, missing, gaps)
        recommendations = self._build_recommendations(missing, gaps)

        return PolicyEvaluation(
            is_blocking=is_blocking,
            reason=reason,
            missing_items=missing,
            compliance_gaps=gaps,
            recommendations=recommendations,
            findings=findings,
        )

    # ----- internals ------------------------------------------------------- #
    @staticmethod
    def _has_value(
        extraction: PolicyFieldExtraction | None, min_confidence: float
    ) -> bool:
        if extraction is None or not extraction.present:
            return False
        if extraction.confidence < min_confidence:
            return False
        token = (extraction.value or "").strip().lower()
        return token not in _EMPTY_TOKENS

    @staticmethod
    def _applies(field: PolicyField, context: PolicyContext) -> bool:
        if field.applies_to_client_types is not None:
            if (context.client_type or "") not in field.applies_to_client_types:
                return False
        if field.applies_to_onboarding_types is not None:
            if (context.onboarding_type or "") not in field.applies_to_onboarding_types:
                return False
        return True

    def _required_if_trigger(
        self,
        field: PolicyField,
        extracted: dict[str, PolicyFieldExtraction],
        context: PolicyContext,
    ) -> str | None:
        """Return a human-readable trigger description if a rule fires, else None."""
        context_attrs = {"jurisdiction", "onboarding_type", "client_type"}
        for rule in field.required_if:
            if rule.when in context_attrs:
                actual = getattr(context, rule.when, None)
            else:
                src = extracted.get(rule.when)
                actual = src.value if (src and src.present) else None
            if actual is not None and any(
                actual.strip().lower() == v.strip().lower() for v in rule.equals
            ):
                return f"{rule.when} = '{actual}'"
        return None

    @staticmethod
    def _fail(field: PolicyField, rule: str, message: str) -> ValidationFinding:
        return ValidationFinding(
            field_name=field.name,
            rule_applied=rule,
            passed=False,
            severity=field.severity,
            message=message,
        )

    @staticmethod
    def _build_reason(
        is_blocking: bool,
        missing: list[MissingItem],
        gaps: list[ComplianceGap],
    ) -> str:
        if not missing and not gaps:
            return "All mandatory KYC policy fields are present and compliant."
        parts: list[str] = []
        if missing:
            names = ", ".join(m.field_name for m in missing[:5])
            more = "" if len(missing) <= 5 else f" (+{len(missing) - 5} more)"
            parts.append(f"{len(missing)} required field(s) missing: {names}{more}")
        if gaps:
            parts.append(f"{len(gaps)} compliance gap(s)")
        prefix = "Onboarding blocked" if is_blocking else "Completed with warnings"
        return f"{prefix}: " + "; ".join(parts) + "."

    @staticmethod
    def _build_recommendations(
        missing: list[MissingItem], gaps: list[ComplianceGap]
    ) -> list[str]:
        recs: list[str] = []
        seen: set[str] = set()

        def add(text: str) -> None:
            if text not in seen:
                seen.add(text)
                recs.append(text)

        for m in missing:
            add(f"Obtain '{m.field_name}': {m.description}")
        for g in gaps:
            add(f"Resolve {g.gap_type} on '{g.field_name}': {g.detail}")
        return recs


__all__ = ["PolicyEngine"]
