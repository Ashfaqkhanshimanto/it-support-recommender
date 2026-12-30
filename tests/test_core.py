import json
from pathlib import Path

import pytest
from core import CountRecommender, load_guides, hit_at_k


def test_baseline_ranks_vpn_article_first():
    guides = [
        {"id": "G01", "title": "VPN connection issues", "symptoms": "VPN disconnects and cannot connect", "steps": ["Restart the VPN application"]},
        {"id": "G02", "title": "Printer setup", "symptoms": "Printer is offline", "steps": ["Check the printer power"]},
    ]
    result = CountRecommender(guides).search("vpn cannot connect", top_k=2)
    assert result[0]["id"] == "G01"
    assert result[0]["score"] > 0
    assert len(result) == 1  # unrelated zero-score guide is intentionally excluded


def test_baseline_handles_empty_or_unrelated_input():
    guides = [{"id": "G01", "title": "VPN issues", "symptoms": "vpn disconnects", "steps": ["Restart VPN"]}]
    rec = CountRecommender(guides)
    assert rec.search("  ") == []
    assert rec.search("purple bananas") == []


def test_loaded_guides_have_unique_nonempty_ids():
    guides = load_guides(Path(__file__).parents[1] / "data" / "guides.json")
    assert len(guides) >= 12
    assert len({g["id"] for g in guides}) == len(guides)
    assert all(g["title"].strip() and g["steps"] for g in guides)


def test_hit_at_k():
    ranked = [{"id": "G01"}, {"id": "G02"}, {"id": "G03"}]
    assert hit_at_k(ranked, "G02", 1) == 0
    assert hit_at_k(ranked, "G02", 3) == 1
