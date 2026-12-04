"""Local semantic policy search and the Part D4 evaluation."""
import csv
import re
from functools import cache
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from uuid import uuid4

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

import llm_client
import mock_llm

ROOT = Path(__file__).resolve().parent
FALLBACK = "I don't have enough information to answer that."


def chunk_text(text, size=400, overlap=60):
    """Use a start only when the next chunk adds previously unseen characters."""
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size")
    return [text[i:i + size] for i in range(0, len(text) - overlap, size - overlap)]


def questions():
    """Load the supplied calibration and evaluation questions in file order."""
    with (ROOT / "data/raw/policy_eval.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


class PolicyIndex:
    """One in-memory cosine collection for a particular chunk size and overlap."""

    def __init__(self, size=400, overlap=60):
        """Embed the five source documents locally, keeping provenance per chunk."""
        self.client = chromadb.Client()
        self.collection = self.client.create_collection(
            name=f"policies-{uuid4().hex}", configuration={"hnsw": {"space": "cosine"}},
            embedding_function=SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2"),
        )
        self.policies = {}
        ids, documents, metadata = [], [], []
        for path in sorted((ROOT / "data/policies").glob("*.txt")):
            text = path.read_text(encoding="utf-8")
            self.policies[path.name] = text
            chunks = chunk_text(text, size, overlap)
            print(path.name, len(chunks))
            for number, chunk in enumerate(chunks):
                ids.append(f"{path.name}-{number}")
                documents.append(chunk)
                metadata.append({"source": path.name, "chunk": number})
        self.collection.add(ids=ids, documents=documents, metadatas=metadata)

    def retrieve(self, query, k=3):
        """Return the nearest chunks, ordered by decreasing cosine similarity."""
        result = self.collection.query(query_texts=[query], n_results=k)
        return [{"source": meta["source"], "similarity": 1 - distance, "text": text}
                for meta, distance, text in zip(result["metadatas"][0], result["distances"][0],
                                                result["documents"][0])]


@cache
def default_index():
    """Reuse the 400-character policy index for the life of the process."""
    return PolicyIndex()


def retrieve(query, k=3):
    """Search the default index, including from other project modules."""
    return default_index().retrieve(query, k)


def cutoff(rows, results):
    """Find the midpoint of the closest answerable and unanswerable scores."""
    positive, negative = [], []
    for row, hits in zip(rows, results):
        group = positive if row["expected_file"] else negative
        group.append(hits[0]["similarity"])
    print("Answerable min/max/mean:", min(positive), max(positive), mean(positive))
    print("Unanswerable scores:", negative)
    margin = min(positive) - max(negative)
    threshold = (min(positive) + max(negative)) / 2
    print("Separation and threshold:", margin, threshold)
    return threshold


@cache
def rejection_threshold():
    """Calibrate the default index once for standalone answering."""
    rows = questions()
    return cutoff(rows, [retrieve(row["question"]) for row in rows])


def grounded(question, hits, threshold):
    """Abstain before generation or send the three labelled passages."""
    if hits[0]["similarity"] < threshold:
        return FALLBACK, []
    context = "\n\n".join(f"[{hit['source']}]\n{hit['text']}" for hit in hits)
    messages = [{"role": "system", "content": "POLICY ASSISTANT. Answer using only the context below. "
                 "If the context is insufficient, say you don't have enough information to answer."},
                {"role": "user", "content": f"CONTEXT:\n{context}\nQUESTION:\n{question}"}]
    return llm_client.call_llm(messages), list(dict.fromkeys(hit["source"] for hit in hits))


def answer(question):
    """Return the grounded answer and its retrieved policy filenames."""
    return grounded(question, retrieve(question), rejection_threshold())


def words(text):
    """Extract unique non-stopwords for the keyword comparison."""
    return set(re.findall(r"[a-z]+", text.lower())) - mock_llm.STOP


def contains(text, fact):
    """Compare facts while allowing line breaks within a retrieved sentence."""
    return fact.lower() in " ".join(text.lower().split())


def evaluate(index, rows, results, threshold):
    """Measure source hits, fact coverage, grounded answers and abstentions."""
    llm_client.reset_run()
    output = []
    top1 = top3 = keyword = covered = correct = rejected = 0
    for row, hits in zip(rows, results):
        question, source, fact = row["question"], row["expected_file"], row["expected_fact"]
        before = llm_client.stats["posts"]
        reply, _ = grounded(question, hits, threshold)
        hit = source in [h["source"] for h in hits]
        if hits[0]["similarity"] < threshold:
            assert before == llm_client.stats["posts"] and reply == FALLBACK
        if source:
            top1 += hits[0]["source"] == source
            top3 += hit
            query_words = words(question)
            best = max(sorted(index.policies), key=lambda f: len(query_words & words(index.policies[f])))
            keyword += best == source
            covered += any(contains(h["text"], fact) for h in hits)
            correct += contains(reply, fact)
        else:
            rejected += reply == FALLBACK and llm_client.stats["posts"] == before
        output.append(dict(question=question, expected_file=source, top1_source=hits[0]["source"],
                           top1_similarity=hits[0]["similarity"], hit_at_3=hit, grounded_answer=reply))
    print("Chunks, top1, top3, keyword, retrieved facts, grounded facts, rejected:",
          index.collection.count(), top1, top3, keyword, covered, correct, rejected)
    return output


def main():
    """Compare both chunk sizes and export the full default-index evaluation."""
    llm_client.reset_run()
    rows = questions()
    index = default_index()
    results = [retrieve(row["question"]) for row in rows]
    threshold = cutoff(rows, results)
    output = evaluate(index, rows, results, threshold)
    llm_client.reset_run()
    for row in output:
        row["ungrounded_answer"] = llm_client.call_llm([
            {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
            {"role": "user", "content": row["question"]}])
    print("Distinct ungrounded answers:", {r["ungrounded_answer"] for r in output})
    smaller = PolicyIndex(200, 30)
    answerable = [row for row in rows if row["expected_file"]]
    evaluate(smaller, answerable, [smaller.retrieve(r["question"]) for r in answerable], threshold)
    folder = ROOT / "outputs"
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / "rag_eval.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(output[0]))
            writer.writeheader()
            writer.writerows(output)
        path.replace(folder / path.name)


if __name__ == "__main__":
    main()
