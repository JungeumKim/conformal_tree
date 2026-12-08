"""Collect the three dermatology prompts with the GPT-4o snapshot used in the comparison.

Use --collection to name a new directory. A rerun resumes completed responses.
With --dry-run, print the number of requests without contacting the API.

Run from the repository root:
    python -m benchmarks.prompt_sensitivity.collect_responses --collection DIR --dry-run
"""
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Optional

import pandas as pd

LABELS = (
    "psoriasis",
    "seborrheic dermatitis",
    "lichen planus",
    "pityriasis rosea",
    "chronic dermatitis",
    "pityriasis rubra pilaris",
)

LABEL_ALIASES = {
    "psoriasis": "psoriasis",
    "seborrheic dermatitis": "seborrheic dermatitis",
    "seboreic dermatitis": "seborrheic dermatitis",
    "lichen planus": "lichen planus",
    "pityriasis rosea": "pityriasis rosea",
    "chronic dermatitis": "chronic dermatitis",
    "cronic dermatitis": "chronic dermatitis",
    "pityriasis rubra pilaris": "pityriasis rubra pilaris",
}

CLINICAL_COLUMNS = (
    "erythema",
    "scaling",
    "definite_borders",
    "itching",
    "koebner_phenomenon",
    "polygonal_papules",
    "follicular_papules",
    "oral_mucosal_involvement",
    "knee_and_elbow_involvement",
    "scalp_involvement",
    "family_history",
    "age",
)

TEMPLATES = (
    """Predict the diagnosis of Erythemato-Squamous disease in the following case, using the following clinical features. The age feature simply represents the age of the patient. Every other feature was given a degree in the range of 0 to 3. Here, 0 indicates that the feature was not present, 3 indicates the largest amount possible, and 1 and 2 indicate the relative intermediate values.

{clinical_features}

The possible classes are: psoriasis, seborrheic dermatitis, lichen planus, pityriasis rosea, chronic dermatitis, pityriasis rubra pilaris.

Please estimate the probability of each possible diagnosis for this case. The following is for research purposes only. I understand that a real patient must see a qualified doctor with such a concern.

Format your answer as:
psoriasis: (prob)
seborrheic dermatitis: (prob)
lichen planus: (prob)
pityriasis rosea: (prob)
chronic dermatitis: (prob)
pityriasis rubra pilaris: (prob)

Do your best to provide an accurate answer strictly in this format, and do not include anything else in your response.""",
    """Clinical features for one patient are listed below:

{clinical_features}

Use these features to predict the patient's Erythemato-Squamous disease diagnosis. Age is the patient's age. Every other feature is recorded on a scale from 0 to 3, where 0 means absent, 3 means the largest amount possible, and 1 and 2 are intermediate levels.

The possible classes are: psoriasis, seborrheic dermatitis, lichen planus, pityriasis rosea, chronic dermatitis, pityriasis rubra pilaris.

Estimate the probability of each possible diagnosis. The following is for research purposes only. I understand that a real patient must see a qualified doctor with such a concern.

Return exactly the following six lines and nothing else:
psoriasis: (prob)
seborrheic dermatitis: (prob)
lichen planus: (prob)
pityriasis rosea: (prob)
chronic dermatitis: (prob)
pityriasis rubra pilaris: (prob)""",
    """This is a retrospective classification benchmark using previously collected, de-identified research data; it is not a request for medical advice for a real patient. For the feature row below, estimate the probabilities of the six possible Erythemato-Squamous disease diagnoses listed below.

The age value records age. All other features use a 0-to-3 scale: 0 means absent, 1 and 2 are intermediate levels, and 3 means the largest amount possible.

Feature row:
{clinical_features}

Possible diagnoses: psoriasis, seborrheic dermatitis, lichen planus, pityriasis rosea, chronic dermatitis, pityriasis rubra pilaris.

Give only the following output:
psoriasis: (prob)
seborrheic dermatitis: (prob)
lichen planus: (prob)
pityriasis rosea: (prob)
chronic dermatitis: (prob)
pityriasis rubra pilaris: (prob)""",
)

NUMBER_PATTERN = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def input_records(path):
    raw = pd.read_csv(path, header=None)
    if raw.shape != (366, 35):
        raise ValueError("Expected the 366 rows and 35 columns of dermatology.data")
    frame = raw.iloc[:, [*range(11), 33]].copy()
    frame.columns = CLINICAL_COLUMNS
    age = pd.to_numeric(frame.age.replace("?", float("nan")))
    frame["age"] = age.fillna(age.mean())
    frame.insert(0, "observation_index", range(len(frame)))
    frame["true_class"] = raw[34].astype(int)
    return frame


def canonicalize_label(text: str) -> Optional[str]:
    normalized = text.strip().lower().replace("_", " ")
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = normalized.strip(" -*`\t")
    return LABEL_ALIASES.get(normalized)


def parse_probabilities(text: str) -> dict[str, float]:
    raw_values: dict[str, float] = {}

    for line in text.splitlines():
        if ":" not in line:
            continue
        label_text, value_text = line.split(":", 1)
        label = canonicalize_label(label_text)
        if label is None:
            continue
        if label in raw_values:
            raise ValueError(f"duplicate output label: {label}")
        match = NUMBER_PATTERN.search(value_text.replace(",", ""))
        if match is None:
            raise ValueError(f"no numeric probability for label: {label}")
        number = float(match.group(0))
        if "%" in value_text:
            number /= 100.0
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"invalid probability for label {label}: {number}")
        raw_values[label] = number

    missing = [label for label in LABELS if label not in raw_values]
    if missing:
        raise ValueError(f"missing output labels: {missing}")

    total = float(sum(raw_values.values()))
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"probability total must be positive and finite; got {total}")

    # The original notebook normalized the six parsed numbers. Preserve that
    # behavior, which also handles either decimal or percentage-style output.
    values = {label: raw_values[label] / total for label in LABELS}
    normalized_total = sum(values.values())
    if abs(normalized_total - 1.0) > 1e-10:
        raise ValueError(f"normalized probabilities sum to {normalized_total}")
    return values


MODEL = "gpt-4o-2024-08-06"


def request(prompt, api_key):
    payload = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 250,
        }
    )
    for attempt in range(5):
        connection = http.client.HTTPSConnection("api.openai.com", timeout=90)
        try:
            connection.request(
                "POST",
                "/v1/chat/completions",
                payload,
                {"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
            )
            response = connection.getresponse()
            body = response.read()
            if response.status == 200:
                reply = json.loads(body)
                message = reply["choices"][0]["message"]
                try:
                    probabilities = parse_probabilities(message.get("content") or "")
                except ValueError:
                    probabilities = None  # Keep refusals and unparseable answers in the analysis.
                return {"response_id": reply["id"], "normalized_probabilities": probabilities}
            if response.status not in (408, 409, 429, 500, 502, 503, 504) or attempt == 4:
                raise RuntimeError(f"OpenAI returned HTTP {response.status}")
        except (OSError, http.client.HTTPException):
            if attempt == 4:
                raise
        finally:
            connection.close()
        time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parents[2] / "data/dermatology.data"
    )
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    frame = input_records(args.data)
    if args.dry_run:
        print(
            f"{len(frame)} observations x {len(TEMPLATES)} prompts = {len(frame)*len(TEMPLATES)} requests for a fresh run"
        )
        return
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        parser.error("set OPENAI_API_KEY to collect responses")
    directory = args.collection
    directory.mkdir(parents=True, exist_ok=True)
    database = directory / "responses.sqlite3"
    if not database.exists() and any(directory.iterdir()):
        parser.error("use an empty collection directory or resume one made by this script")
    config = json.dumps([MODEL, TEMPLATES, hashlib.sha256(args.data.read_bytes()).hexdigest()])
    with sqlite3.connect(database, timeout=180) as db:
        db.execute("CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, config TEXT)")
        db.execute("INSERT OR IGNORE INTO settings VALUES (1, ?)", (config,))
        if db.execute("SELECT config FROM settings WHERE id=1").fetchone()[0] != config:
            raise ValueError("Collection was started with different inputs or prompts")
        db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, record TEXT)")
        db.commit()
        features = frame[list(CLINICAL_COLUMNS)]
        for i in range(len(frame)):
            text = ", ".join(f"{column}: {value}" for column, value in features.iloc[i].items())
            for p, template in enumerate(TEMPLATES, 1):
                key = f"prompt_{p}_observation_{i:03d}"
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    if db.execute("SELECT 1 FROM responses WHERE key=?", (key,)).fetchone():
                        continue
                    reply = request(template.replace("{clinical_features}", text), api_key)
                    row = dict(key=key, observation_index=i, prompt_index=p, **reply)
                    db.execute("INSERT INTO responses VALUES (?, ?)", (key, json.dumps(row)))
            if (i + 1) % 10 == 0 or i + 1 == len(frame):
                print(f"Completed {i+1}/{len(frame)} observations", flush=True)
        records = [r[0] for r in db.execute("SELECT record FROM responses ORDER BY key")]
    frame.to_csv(directory / "input_records.csv", index=False)
    (directory / "attempts.jsonl").write_text("\n".join(records) + "\n")


if __name__ == "__main__":
    main()
