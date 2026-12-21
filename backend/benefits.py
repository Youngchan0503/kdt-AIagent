"""Unified PDF-rule benefit settlement, ranking, and missed-benefit simulation engine."""
from collections import defaultdict
from datetime import date

from backend.config import DEMO_DAY, REPORT_MONTH

DEMO_DATE = date.fromisoformat(f"{REPORT_MONTH}-{DEMO_DAY:02d}")


def edition(filename):
    """Legacy hook retained for compatibility; all cards now use the unified PDF pipeline."""
    return ""


def compact(text):
    return "".join(text.upper().split())


def settle(card, transactions, as_of=DEMO_DATE):
    """Replay one billing month in approval order using each card's extracted PDF rules. Never mutate inputs."""
    from backend import rules as _rules

    rows = sorted(transactions, key=lambda t: t["timestamp"])
    total = sum(t["amount"] for t in rows)
    history = defaultdict(int)
    ledger = []
    rules_obj = card.get("rules") or {}
    ratio = float(rules_obj.get("point_to_won_ratio") or 1.0)
    card_unit = str(rules_obj.get("reward_unit") or "원 할인")

    for tx in rows:
        m, cat, n = compact(tx["merchant"]), tx["category"], tx["amount"]
        out = _rules.evaluate_generic_card(card, m, cat, n, history, card.get("prior"))
        if out["bucket"]:
            history[out["bucket"]] += out["used"]
            if out["bucket"] != "_total":
                history["_total"] += out["used"]
        reward = int(out["reward"])
        value = int(round(reward * ratio))
        ledger.append(
            {
                **tx,
                **out,
                "discount": value,
                "is_performance_counted": out["counted"],
                "reward_unit": card_unit,
            }
        )

    counted = sum(t["amount"] for t in ledger if t["counted"])
    benefit = sum(t["discount"] for t in ledger)
    return {
        **card,
        "transactions": ledger,
        "total_spent": total,
        "counted_total": counted,
        "current_spending": counted,
        "used_discount": benefit,
        "limit_used": benefit,
        "max_discount": int(card.get("max_discount") or 0),
        "bonus_points": 0,
        "reward_unit": card_unit,
        "main_benefits": card.get("main_benefits") or [],
    }


def benefit_group(card) -> str:
    """Classify a card into 'point' (포인트/머니 적립) or 'discount' (할인/캐시백)."""
    btype = str((card.get("rules") or {}).get("benefit_type") or "할인")
    return "point" if btype == "적립" else "discount"


def rank(cards, merchant, category, amount, timestamp, preference="auto"):
    """Baseline rule-based ranking (used to build initial card states and offline fallback)."""
    day = date.fromisoformat(timestamp[:10])
    options = []
    for card in cards:
        probe = dict(
            id=None,
            card_id=card["id"],
            timestamp=timestamp,
            merchant=merchant,
            category=category,
            amount=amount,
        )
        after = settle(card, [*card["transactions"], probe], day)
        tx = next(t for t in after["transactions"] if t["id"] is None)
        gap = max(0, card["target_spending"] - card["current_spending"])
        remaining = max(0, after["target_spending"] - after["current_spending"])
        options.append(
            {
                **tx,
                "card": card,
                "gap": gap,
                "conditional": False,
                "benefit_group": benefit_group(card),
                "remaining": remaining,
                "bonus": 0,
            }
        )

    def _sort_key(e):
        has_benefit = e["discount"] > 0
        matches_pref = (preference in ("discount", "point")) and (e["benefit_group"] == preference)
        return (
            1 if (has_benefit and matches_pref) else 0,
            1 if has_benefit else 0,
            e["discount"],
            1 if e["counted"] else 0,
            1 if matches_pref else 0,
            e["gap"],
        )

    return sorted(options, key=_sort_key, reverse=True)


def missed_cases(cards):
    """Estimate feasible gains. Keep each accepted switch in the simulated wallet."""
    wallet = {c["id"]: c for c in cards}
    cases = []
    original = sorted((t for c in cards for t in c["transactions"]), key=lambda t: t["timestamp"])
    for tx in original:
        src = wallet[tx["card_id"]]
        remaining = [t for t in src["transactions"] if t["id"] != tx["id"]]
        without = settle(src, remaining)
        lost = src["used_discount"] - without["used_discount"]
        best_gain = 0
        best = None
        for other in wallet.values():
            if other["id"] == src["id"]:
                continue
            moved = {**tx, "card_id": other["id"]}
            updated = settle(other, [*other["transactions"], moved])
            gain = updated["used_discount"] - other["used_discount"] - lost
            if gain > best_gain:
                best_gain, best = gain, updated
        if best_gain and best is not None:
            wallet[src["id"]] = without
            wallet[best["id"]] = best
            cases.append(
                dict(
                    tx_id=tx["id"],
                    date=tx["timestamp"][:10],
                    merchant=tx["merchant"],
                    amount=tx["amount"],
                    used_card=src["name"],
                    better_card=best["name"],
                    missed_amount=best_gain,
                )
            )
    return sorted(cases, key=lambda c: -c["missed_amount"])
