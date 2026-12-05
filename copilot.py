"""Create policy-grounded retention briefs for the Part C priority list."""
from collections import Counter
from contextlib import closing
from functools import cache
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel

from features import CATEGORICAL, CUTOFF, NUMERIC, build_features
from llm_client import reset_run
from policy_qa import retrieve
from tickets import validated_reply

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"


class RetentionBrief(BaseModel):
    """Validated fields returned by the brief writer."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


@cache
def inputs():
    """Load the fixed batch inputs once, keyed by subscriber ID."""
    priority, scores, segments = [
        pd.read_csv(OUTPUT / name).set_index("subscriber_id")
        for name in ("retention_priority.csv", "test_scores.csv", "segments.csv")
    ]
    assert all(frame.index.is_unique for frame in (priority, scores, segments))
    return priority, scores, segments, joblib.load(OUTPUT / "churn_model.joblib")


def risk_band(probability):
    """Apply the two inclusive business cutoffs to the unrounded probability."""
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def expected_action(band, tenure, failed):
    """Independent policy check for the offline model's four possible actions."""
    if band != "High":
        return "No retention offer applies; keep monitoring the account."
    if failed >= 3:
        return "Offer an auto-renew setup call and a 7 day grace extension."
    if tenure >= 12:
        return "Offer a loyalty discount of 15 percent on the next three recharges."
    return "Offer a free add-on pack for 2 months."


def build_brief(subscriber_id):
    """Re-score one priority account and validate the generated brief against its facts."""
    priority, scores, segments, model = inputs()
    probability = float(priority.at[subscriber_id, "churn_probability"])
    segment = segments.at[subscriber_id, "segment_name"]
    with closing(sqlite3.connect((ROOT / "data/tataplay.db").as_uri() + "?mode=ro", uri=True)) as db:
        subscriber = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?",
                                       db, params=(subscriber_id,))
        recharges = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ?",
                                      db, params=(subscriber_id,))
        failed = db.execute("""
            SELECT COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0)
            FROM recharges WHERE subscriber_id = ? AND recharge_date BETWEEN ? AND ?
        """, (subscriber_id, "2025-10-01", CUTOFF.date().isoformat())).fetchone()[0]
    features = build_features(subscriber, recharges)
    assert int(features.iloc[0]["n_failed_6m"]) == failed
    x = features[NUMERIC + CATEGORICAL].replace({None: np.nan})
    rescored = float(model.predict_proba(x)[0, 1])
    assert round(rescored, 4) == round(probability, 4) == round(scores.at[subscriber_id, "churn_probability"], 4)
    tenure = int(subscriber.iloc[0]["tenure_months"])
    band = risk_band(probability)
    facts = dict(subscriber_id=subscriber_id, risk_band=band, tenure_months=tenure,
                 failed_recharges_6m=int(failed), segment=segment)
    hits = retrieve(f"retention offer for a {band} risk subscriber with {tenure} months tenure "
                    f"and {failed} failed recharges", k=3)
    context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    fact_lines = "\n".join(f"{key}: {value}" for key, value in facts.items())
    prompt = ChatPromptTemplate.from_messages([
        ("system", "RETENTION BRIEF. Reply with one JSON object only. Use only the policy context."),
        ("human", "FACTS:\n{facts}\n\nPOLICY CONTEXT:\n{context}"), MessagesPlaceholder("history"),
    ])

    def check(brief):
        """Route inconsistent replies through the same correction loop as schema failures."""
        if brief.subscriber_id != subscriber_id or brief.risk_band != band:
            raise OutputParserException("Subscriber ID or band disagrees with FACTS.")
        if (brief.policy_source != "retention_offers_policy.txt"
                or brief.policy_source not in {h["source"] for h in hits}
                or not (ROOT / "data/policies" / brief.policy_source).is_file()):
            raise OutputParserException("Cite the retrieved retention offers policy.")
        if brief.recommended_action != expected_action(band, tenure, failed):
            raise OutputParserException("The action conflicts with eligibility or offer precedence.")
        return brief

    parser = PydanticOutputParser(pydantic_object=RetentionBrief) | check
    brief, attempts, _ = validated_reply(prompt, parser, {"facts": fact_lines, "context": context})
    if brief is None:
        raise ValueError(f"No consistent brief for {subscriber_id} after {attempts} attempts")
    facts.update(churn_probability=probability, rescored_probability=rescored)
    return {"facts": facts, "brief": brief.model_dump()}


def main():
    """Publish the complete batch only after each brief has passed validation."""
    reset_run()
    priority, _, _, _ = inputs()
    rows = [build_brief(sid) for sid in priority.index]
    assert len(rows) == 15
    with TemporaryDirectory(dir=OUTPUT) as temp:
        path = Path(temp) / "retention_briefs.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        path.replace(OUTPUT / path.name)
    for field in ("risk_band", "recommended_action", "policy_source"):
        print(field, dict(Counter(row["brief"][field] for row in rows)))
    print("Maximum score difference:", max(abs(row["facts"]["churn_probability"] -
          row["facts"]["rescored_probability"]) for row in rows))


if __name__ == "__main__":
    main()
