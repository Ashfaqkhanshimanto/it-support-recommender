"""Export the fitted course vocabulary and guide vectors into one offline HTML file."""
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from core import CountRecommender, load_guides

guides = load_guides()
rec = CountRecommender(guides)
rows = [dict(zip(map(int, row.indices), map(int, row.data))) for row in rec.matrix]
data = dict(guides=guides, vocabulary={k: int(v) for k,v in rec.vectorizer.vocabulary_.items()}, vectors=rows,
            cases=json.loads((root / "data/test_queries.json").read_text(encoding="utf-8")))
template = (root / "tools/offline_template.html").read_text(encoding="utf-8")
(root / "OPEN_OFFLINE_BACKUP.html").write_text(
    template.replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=True).replace("</", "<\\/")), encoding="utf-8")
