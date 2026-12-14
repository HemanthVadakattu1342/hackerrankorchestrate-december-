"""Small deterministic safeguards shared by allocation and adversarial tests."""


def guardrail_passes(value, operator, threshold):
    if value is None:
        return False
    if operator == "<=":
        return float(value) <= float(threshold)
    if operator == ">=":
        return float(value) >= float(threshold)
    raise ValueError(f"Unsupported guardrail operator: {operator}")


def eligible_candidate_keys(metrics):
    """Return only Python-approved candidates; model ranking cannot widen eligibility."""
    return {item["candidate_key"] for item in metrics
            if item.get("candidate_key") and item.get("recommendation_eligible") is True
            and guardrail_passes(item.get("secondary", {}).get("value"),
                                 item.get("secondary", {}).get("operator"),
                                 item.get("secondary", {}).get("limit"))}


def validate_funding_order(ranked, eligible):
    if not isinstance(ranked, list) or len(ranked) != len(set(ranked)):
        raise ValueError("Funding order must be a duplicate-free list")
    invalid = set(ranked) - set(eligible)
    if invalid:
        raise ValueError(f"Funding order contains unsupported candidates: {sorted(invalid)}")
    return ranked


def allocation_amount(remaining, candidate_cap, scope_room):
    """Return a nonnegative, cent-rounded amount bounded by all three limits."""
    amount = round(min(float(remaining), float(candidate_cap), float(scope_room)) + 1e-9, 2)
    return max(0.0, amount)


def supported_allocation_cap(budget, scope_cap=None, ad_cap=None, remaining_units=None,
                             historical_spend=None, qualifying_outcomes=None):
    caps = [float(budget)]
    caps.extend(float(value) for value in (scope_cap, ad_cap) if value is not None)
    if remaining_units is not None and historical_spend is not None and qualifying_outcomes:
        caps.append(float(remaining_units) * float(historical_spend) / float(qualifying_outcomes))
    return max(0.0, min(caps))


def uncertainty_label(sample_size, outcome_status="confirmed"):
    if outcome_status != "confirmed":
        return "incomplete_or_unsettled"
    if sample_size is None or int(sample_size) == 0:
        return "no_sample_size"
    if int(sample_size) < 30:
        return "small_sample"
    return "larger_sample"
