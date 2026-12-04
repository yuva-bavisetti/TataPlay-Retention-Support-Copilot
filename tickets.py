"""Run the offline ticket classifier and validated extraction experiments."""
from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field, ValidationError

from llm_client import chat, demonstrations, reset_run, stats

ROOT = Path(__file__).resolve().parent
LABELS = ("billing", "signal", "plan_change", "cancellation")


class TicketRecord(BaseModel):
    """Fields the support desk accepts from an extracted ticket."""
    subscriber_id: str | None = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def read_rows(name):
    """Read raw CSV records in their original order."""
    with (ROOT / "data/raw" / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def classify(tickets, output):
    """Compare three prompts using exact label matches on readable tickets."""
    readable = [t for t in tickets if t["text"] != "..."]
    rows = [{k: t[k] for k in ("ticket_id", "true_category")} for t in readable]
    strong = ("TICKET CLASSIFIER. You are a support triage agent. Classify the ticket as "
              "billing, signal, plan_change or cancellation. Return only the label. Never create new labels.")
    examples = "\n".join(f"Ticket: {e['text']}\nLabel: {e['label']}" for e in read_rows("few_shot_examples.csv"))
    prompts = {"weak": "TICKET CLASSIFIER. Classify the ticket.", "zero_shot": strong,
               "few_shot": strong + "\n" + examples}
    for name, system in prompts.items():
        reset_run()
        prompt = ChatPromptTemplate.from_messages([("system", system), ("human", "{text}")])
        chain = prompt | chat | StrOutputParser()
        valid = correct = 0
        for row, ticket in zip(rows, readable):
            reply = chain.invoke({"text": ticket["text"]})
            valid += reply in LABELS
            correct += reply == row["true_category"]
            if name != "weak":
                row[name] = reply
            if name == "few_shot" and reply != row["true_category"]:
                print(row["ticket_id"], ticket["text"], row["true_category"], reply)
        print(name, "valid", valid, "correct", correct, f"{100*correct/len(rows):.2f}%", dict(stats))
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["ticket_id", "true_category", "zero_shot", "few_shot"])
        writer.writeheader()
        writer.writerows(rows)


def validation_demo():
    """Show coercion and the field-level errors raised for two invalid inputs."""
    for urgency, category in [("3", "billing"), (9, "billing"), (3, "refund")]:
        try:
            record = TicketRecord(urgency=urgency, category=category, wants_refund=False)
            print("Parsed urgency:", record.urgency, type(record.urgency).__name__)
        except ValidationError as error:
            for detail in error.errors():
                print(detail["loc"], detail["type"])


def validated_reply(prompt, parser, inputs):
    """Parse a reply and keep the rejected text and error in each correction turn."""
    history = []
    failures = []

    def remember_reply(value):
        """Capture the unmodified reply so the next attempt can repair it."""
        reply = chat(value)
        history.append(("assistant", reply))
        return reply

    chain = prompt | remember_reply | parser
    for attempt in range(1, 4):
        try:
            record = chain.invoke({**inputs, "history": list(history)})
            return record, attempt, failures
        except OutputParserException as error:
            failures.append(history[-1][1])
            history.append(("human", f"VALIDATION ERROR: {error}"))
    return None, attempt, failures


def failure_kind(reply, text):
    """Distinguish unreadable input, malformed JSON and field validation errors."""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        return "unreadable" if text == "..." else "invalid JSON prose"
    try:
        TicketRecord.model_validate(data)
    except ValidationError as error:
        return "invalid " + str(error.errors()[0]["loc"][0])
    return "other parser failure"


def extract(tickets, output):
    """Extract all tickets and route exhausted correction attempts to manual review."""
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract the ticket fields. {instructions}"),
        ("human", "{text}"), MessagesPlaceholder("history"),
    ]).partial(instructions=parser.get_format_instructions())
    reset_run()
    counts = Counter()
    failures = Counter()
    with output.open("w", encoding="utf-8") as file:
        for ticket in tickets:
            record, attempts, bad = validated_reply(prompt, parser, {"text": ticket["text"]})
            status = "manual_review" if record is None else "valid"
            if bad:
                failures[failure_kind(bad[0], ticket["text"])] += 1
            counts[(status, attempts)] += 1
            if record is not None:
                counts["refund"] += record.wants_refund
                counts["missing_id"] += record.subscriber_id is None
            item = {"ticket_id": ticket["ticket_id"], "status": status, "attempts": attempts,
                    "record": json.loads(record.model_dump_json()) if record is not None else None}
            file.write(json.dumps(item) + "\n")
    print("Extraction:", dict(counts), "first failures", dict(failures), dict(stats))


def main():
    """Run demonstrations and publish both completed offline evaluations."""
    demonstrations()
    validation_demo()
    tickets = read_rows("tickets.csv")
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        classification = Path(temp) / "ticket_classification.csv"
        extractions = Path(temp) / "ticket_extractions.jsonl"
        classify(tickets, classification)
        extract(tickets, extractions)
        for path in (classification, extractions):
            path.replace(output / path.name)


if __name__ == "__main__":
    main()
