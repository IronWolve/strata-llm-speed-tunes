"""Replay the source-edit fixtures against one already-configured llama-server."""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from urllib.request import Request, urlopen


def fixtures():
    lines = [f"    accumulator_{i:02} = sum(items[{i}:]) + offset" for i in range(14)]
    source = "\n".join(["def accumulate(items, offset):", *lines, "    return accumulator_00"])
    fixed = source.replace("sum(items[7:]) + offset", "sum(items[7:]) + offset * 2")
    edit = (
        "Change only accumulator_07 to use offset * 2. Preserve every other line exactly. "
        "Return only the entire Python function, starting at def, without a code fence.\n\n"
    )
    rows = [f"    result_{i:02d} = values[{i}] + sum(values[:{i}])" for i in range(12)]
    approved = "\n".join(["def rebuild(values):", *rows, "    return result_11"])
    archive = "\n".join(f"case_{i}: input {i % 11} produced {i % 17}, verified." for i in range(420))
    return {
        "copy": (
            "Copy the Python code below verbatim. Start at the def line. Omit fences and explanation.\n\n"
            + source,
            source,
        ),
        "repeat-edit": (
            f"Here is the prior version:\n{approved}\n\nHere is the approved version:\n{approved}\n\n"
            "Output the approved Python function verbatim, starting with def, with no fences.",
            approved,
        ),
        "one-line-edit": (edit + source, fixed),
        "many-edits": (
            "Change every + offset to - offset. Preserve every other character and line. "
            "Return the whole function only, starting with def.\n\n" + source,
            source.replace("+ offset", "- offset"),
        ),
        "long-edit": ("Archived test observations follow.\n" + archive + "\n\n" + edit + source, fixed),
    }


def request_body(model, prompt):
    return dict(
        model=model,
        messages=[dict(role="user", content=prompt)],
        temperature=0,
        seed=12345,
        top_p=1.0,
        top_k=20,
        min_p=0,
        max_tokens=300,
        cache_prompt=False,
        chat_template_kwargs={"enable_thinking": False},
        stream_options={"include_usage": True},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Full chat completions URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--arm", required=True, help="Label for this engine configuration")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("LLAMA_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "arm",
            "case",
            "trial",
            "prompt_tokens",
            "output_tokens",
            "proposed",
            "accepted",
            "tokens_s",
            "wall_s",
            "passed",
            "output_sha256",
        ]
    )
    failed = False
    cases = list(fixtures().items())
    for trial in range(args.repeats):
        start = trial % len(cases)
        for name, (prompt, expected) in cases[start:] + cases[:start]:
            body = request_body(args.model, prompt)
            request = Request(args.url, json.dumps(body).encode(), headers)
            before = time.perf_counter()
            with urlopen(request, timeout=300) as stream:
                raw = stream.read()
            wall = time.perf_counter() - before
            response = json.loads(raw)
            answer = response["choices"][0]["message"]["content"]
            t = response["timings"]
            passed = answer == expected and t["cache_n"] == 0 and response["model"] == args.model
            failed |= not passed
            writer.writerow(
                [
                    args.arm,
                    name,
                    trial,
                    t["prompt_n"],
                    t["predicted_n"],
                    t.get("draft_n", 0),
                    t.get("draft_n_accepted", 0),
                    t["predicted_per_second"],
                    wall,
                    int(passed),
                    hashlib.sha256(answer.encode()).hexdigest(),
                ]
            )
            sys.stdout.flush()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
