#!/usr/bin/env python3
"""
Structural validators for h6_results.json, h7_results.json and h8_results.json, deliberately blind to substantive
interpretation, like validate_h1_schema.py to validate_h5_schema.py: every expected key exists, every value has the right type
and range, and each decision rule's verdict is consistent with its own inputs. On failure each check names the field and the
rule it broke; it never prints a value.
"""
from typing import Any, Dict, List, Tuple


def _chk(label: str, cond: bool, issues: List[str]) -> None:
    if not cond:
        issues.append(label)


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _rate(x) -> bool:
    return _num(x) and 0.0 <= x <= 1.0


def _net(x) -> bool:
    return _num(x) and -1.0 <= x <= 1.0


def validate_h6_results_schema(r: Dict[str, Any]) -> Tuple[bool, List[str]]:
    issues: List[str] = []
    for k in ("hypothesis", "group_sizes", "conditions", "decision_rule", "descriptive_tiers", "general_fragility"):
        _chk(f"missing key {k}", k in r, issues)
    if issues:
        return False, issues
    _chk("hypothesis is not H6", r["hypothesis"] == "H6", issues)
    gs = r["group_sizes"]
    _chk("group sizes do not add up", gs.get("stable", 0) + gs.get("boundary", 0) <= gs.get("all", -1), issues)
    for cid, e in r["conditions"].items():
        for g in ("all", "stable", "boundary"):
            x = e.get(g, {})
            if x.get("n"):
                _chk(f"{cid}.{g}: drift is not a rate", _rate(x.get("drift")), issues)
                _chk(f"{cid}.{g}: net out of range", _net(x.get("net")), issues)
    d = r["decision_rule"]
    _chk("decision rule status invalid", d.get("status") in ("assessed", "not_assessable"), issues)
    _chk("decision rule is not Tier 2", d.get("tier") == 2, issues)
    _chk("M applied to the H6 gap", d.get("materiality_applied_to_gap") is False, issues)
    _chk("n_eligible disagrees with the list", d.get("n_eligible") == len(d.get("eligible_conditions", [])), issues)
    if d.get("status") == "not_assessable":
        _chk("not assessable but fires", d.get("fires") is False, issues)
    else:
        _chk("assessed with too few eligible conditions", d["n_eligible"] >= d.get("min_eligible", 8), issues)
        _chk("share out of range", _rate(d.get("share_boundary_beats_stable")), issues)
        expect = (d["share_boundary_beats_stable"] >= d.get("share_required", 0.75)) and (d.get("gap_one_sided_95_lower", -1) > 0)
        _chk("fires disagrees with its own inputs", d.get("fires") == expect, issues)
        m = d.get("multiplier", {})
        _chk("multiplier defined without a value", (m.get("value") is not None) == bool(m.get("defined")), issues)
        for c in d["eligible_conditions"]:
            _chk(f"eligible condition {c} below M", r["conditions"][c]["all"]["net"] >= d["M"] - 1e-9, issues)
    return not issues, issues


def validate_h7_results_schema(r: Dict[str, Any]) -> Tuple[bool, List[str]]:
    issues: List[str] = []
    for k in ("hypothesis", "primary_stratum", "ladder", "by_stratum", "decision_rule", "stratum_sizes"):
        _chk(f"missing key {k}", k in r, issues)
    if issues:
        return False, issues
    _chk("primary stratum is not stable", r["primary_stratum"] == "stable", issues)
    _chk("strata missing", set(r["by_stratum"]) == {"boundary", "all"}, issues)
    shapes = {"below_floor", "erratic", "flat_start", "saturating", "growing", "no_data"}
    for name, lad in [("stable", r["ladder"])] + list(r["by_stratum"].items()):
        _chk(f"{name}: shape invalid", lad.get("shape") in shapes, issues)
        _chk(f"{name}: size disagrees", r["stratum_sizes"].get(name) == lad.get("n_customers"), issues)
        if lad.get("n_customers"):
            _chk(f"{name}: not four rungs", len(lad.get("rungs", [])) == 4, issues)
            for rg in lad.get("rungs", []):
                _chk(f"{name}.{rg.get('condition')}: drift is not a rate", _rate(rg.get("drift")), issues)
                _chk(f"{name}.{rg.get('condition')}: net out of range", _net(rg.get("net")), issues)
            for f in lad.get("falls", []):
                _chk(f"{name}: fall p out of range", _rate(f.get("p_one_sided_fall")), issues)
            peak = max(rg["net"] for rg in lad["rungs"])
            _chk(f"{name}: assessed below the floor", (lad["shape"] == "below_floor") == (peak < 0.10), issues)
            if lad["shape"] == "saturating":
                _chk(f"{name}: saturating without a rising start", lad.get("increase_1_to_3", 0) > 0, issues)
    _chk("decision rule shape disagrees with the ladder", r["decision_rule"].get("shape") == r["ladder"].get("shape"), issues)
    return not issues, issues


def validate_h8_results_schema(r: Dict[str, Any]) -> Tuple[bool, List[str]]:
    issues: List[str] = []
    for k in ("hypothesis", "primary_stratum", "pairs", "by_stratum", "raw_not_net", "decision_rule", "h8b"):
        _chk(f"missing key {k}", k in r, issues)
    if issues:
        return False, issues
    _chk("primary stratum is not stable", r["primary_stratum"] == "stable", issues)
    names = {"pair1_identity_account_status", "pair2_purchase_risk"}
    _chk("pairs missing", set(r["pairs"]) == names, issues)
    d = r["decision_rule"]
    for n in names & set(r["pairs"]):
        p = r["pairs"][n]
        if not p.get("n_customers"):
            continue
        _chk(f"{n}: p out of range", _rate(p.get("p_value")), issues)
        _chk(f"{n}: p_holm below p", _rate(p.get("p_holm")) and p["p_holm"] >= p["p_value"] - 1e-9, issues)
        _chk(f"{n}: interval inverted", p["ci95"][0] <= p["ci95"][1], issues)
        v = d["pairs"].get(n, {})
        expect = (p["p_holm"] < d["alpha"] and p["excess"] > 0) and p["excess"] >= d["M"]
        _chk(f"{n}: fires disagrees with its own inputs", v.get("fires") == expect, issues)
    nc = d["pairs"].get("pair1_identity_account_status", {}).get("fires", False)
    _chk("negative-control flag disagrees", d.get("negative_control_fired") == nc, issues)
    _chk("strata missing", set(r["by_stratum"]) == {"boundary", "all"}, issues)
    return not issues, issues
