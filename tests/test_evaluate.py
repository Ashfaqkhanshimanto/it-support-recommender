from core import CountRecommender, load_guides
from evaluate import DATASETS, evaluate, load_cases


def test_dataset_sizes_and_valid_labels():
    guides = load_guides()
    names = {g["id"] for g in guides}
    starter, fresh = (load_cases(key) for key in DATASETS)
    assert (len(starter), len(fresh)) == (34, 12)
    questions = [r["question"] for r in starter + fresh]
    assert len(set(questions)) == len(questions)
    assert all(r["expected_id"] in names for r in starter + fresh)
    result = evaluate(CountRecommender(guides), starter)
    assert round(result["hit@1"] * 34) == 32
    assert round(result["hit@3"] * 34) == 33
