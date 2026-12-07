"""Transparent rule-based interpretation of hypothesis-specific evidence."""

from .models import Assessment, HypothesisEvaluation, Investigation

HYPOTHESES = {
    "H1": ("Planet-like transiting companion",
           ("Independent sectors or facilities", "Physical transit model and dilution constraints"),
           ("Fit a limb-darkened transit across sectors.", "Obtain independent multi-band photometry.")),
    "H2": ("Eclipsing binary or blended eclipsing system",
           ("Centroid difference images", "Neighbor photometry or spectroscopy"),
           ("Inspect TESS pixel difference images and nearby sources.",
            "Obtain reconnaissance spectra and color-dependent eclipse photometry.")),
    "H3": ("Stellar variability explains the signal",
           ("Activity indicators and persistence across sectors",),
           ("Compare periodograms across sectors and obtain activity-sensitive spectra.",)),
    "H4": ("Instrumental or correlated noise contributes to, or explains, the signal",
           ("Spacecraft event and detector correlation", "Pixel or comparison-star photometry"),
           ("Cross-match residuals with spacecraft operations and nearby stars.",
            "Repeat the fit with other reductions and cadence selections.")),
    "H5": ("Incorrect orbital period or harmonic",
           ("Long-baseline ephemeris and independent event times",),
           ("Test the ephemeris on additional TESS sectors and ground-based transits.",)),
}


def evaluate(investigations: tuple[Investigation, ...]) -> tuple[
    Assessment, tuple[HypothesisEvaluation, ...], tuple[str, ...]
]:
    """Apply explicit evidence gates without score weights or probability claims."""
    by_tool = {result.identifier: result for result in investigations}
    evaluations = []
    for key, (title, missing, follow_up) in HYPOTHESES.items():
        relevant = [r for r in investigations if r.hypothesis == key]
        supporting = tuple(r.identifier for r in relevant if r.status == "supports")
        # Agreement between consecutive primaries only constrains the alternating-depth case.
        contradictory = tuple(r.identifier for r in relevant
                              if r.status == "contradicts" and r.identifier != "odd_even")
        unresolved = tuple(f"{r.identifier}: {r.status}" for r in relevant
                           if r.status in ("insufficient_data", "error", "inconclusive"))
        if any(r.identifier == "odd_even" and r.status == "contradicts" for r in relevant):
            unresolved += ("Comparable primary depths leave unequal primary and secondary eclipses "
                           "at the selected period possible.",)
        evaluations.append(HypothesisEvaluation(
            hypothesis=key, title=title, supporting_evidence=supporting,
            contradictory_evidence=contradictory, missing_evidence=(*missing, *unresolved),
            limitations=("Single-sector aperture photometry cannot identify the source of the dips.",
                         *dict.fromkeys(note for r in relevant for note in r.limitations)),
            follow_up=follow_up,
        ))

    def is_status(tool: str, status: str) -> bool:
        return tool in by_tool and by_tool[tool].status == status

    repeatable = is_status("transit_consistency", "supports")
    alternate_parity = is_status("odd_even", "supports")
    comparable_secondary = is_status("secondary_eclipse", "supports")
    harmonic_issue = is_status("harmonics", "supports")
    robust = is_status("robustness", "contradicts")
    parity_clean = is_status("odd_even", "contradicts")
    secondary_screen = is_status("secondary_eclipse", "inconclusive") and (
        by_tool["secondary_eclipse"].measurements.get("planet_screen") is True)
    flat_bottom = repeatable and (
        by_tool["transit_consistency"].measurements.get("shape_profile") == "flat_bottom")
    pointed = repeatable and by_tool["transit_consistency"].measurements.get("shape_profile") == "pointed"
    if (alternate_parity and (comparable_secondary or harmonic_issue)
            or comparable_secondary and pointed):
        assessment, reasons = "suspected_false_positive", (
            "A substantial repeatable secondary, resolved primary alternation or a harmonic residual "
            "has corroborating eclipse evidence.",
        )
    elif (flat_bottom and robust and parity_clean and secondary_screen and is_status("harmonics", "contradicts")
          and (is_status("stellar_variability", "inconclusive") or is_status("stellar_variability", "contradicts"))):
        assessment, reasons = "planet_like_candidate", (
            "Repeated covered dips had comparable local depths and survived the perturbation screen.",
            "Multiple events have a resolved flat bottom and the secondary and harmonic screens were usable.",
        )
    elif not repeatable and ("transit_consistency" not in by_tool or
            is_status("transit_consistency", "insufficient_data") or
            is_status("transit_consistency", "error")):
        assessment, reasons = "insufficient_evidence", (
            "Too few independently resolved transit events for a planet-like assessment.",
        )
    else:
        secondary = by_tool.get("secondary_eclipse")
        assessment, reasons = "inconclusive", (
            "A repeatable secondary leaves occultation and eclipsing interpretations unresolved."
            if secondary and secondary.measurements.get("repeatable_secondary")
            else "Current evidence is mixed or the required discriminating diagnostics were unavailable.",
        )
    return assessment, tuple(evaluations), reasons

