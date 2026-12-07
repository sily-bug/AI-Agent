
from __future__ import annotations

import argparse
import json
import random

from pathlib import Path

from rag_pipeline import load_active
from vector_retriever import retrieve


def evaluate(
    cases,
    encoder,
    corpus,
    *,
    top_k=3,
):
    """根据正确证据判断检索是否命中。"""
    results = []

    for case in cases:
        hits = retrieve(
            case["question"],
            encoder,
            corpus,
            top_k=top_k,
        )

        # 必须同时匹配来源和正确证据
        found = any(
            hit.source == case["source"]
            and case["answer"] in hit.text
            for hit in hits
        )

        results.append({
            **case,
            "hit": found,
            "sources": [
                h.source for h in hits
            ],
        })

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--index-dir",
        default="outputs/rag_index",
    )
    parser.add_argument(
        "--cases",
        default="demo_data/qa_30.json",
    )
    parser.add_argument(
        "--top-k", type=int, default=3
    )
    parser.add_argument(
        "--device", default="cpu"
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k 必须大于 0")

    cases = json.loads(
        Path(args.cases).read_text(
            encoding="utf-8"
        )
    )

    if len(cases) < 30:
        parser.error(
            "评测集至少需要 30 条问答"
        )

    version, corpus = load_active(
        args.index_dir
    )

    from embedding_pipeline import (
        SentenceTransformerEncoder,
    )

    encoder = SentenceTransformerEncoder(
        model_id=corpus.model_id,
        device=args.device,
    )

    results = evaluate(
        cases,
        encoder,
        corpus,
        top_k=args.top_k,
    )

    total = len(results)
    correct = sum(
        r["hit"] for r in results
    )

    print(
        f"版本={version}，"
        f"Evidence Recall@{args.top_k}="
        f"{correct}/{total}="
        f"{correct / total:.1%}"
    )

    print(
        "随机抽查（固定 seed=42，便于复现）："
    )

    for i, result in enumerate(
        random.Random(42).sample(
            results,
            min(10, total),
        ),
        start=1,
    ):
        status = (
            "命中"
            if result["hit"]
            else "未命中"
        )

        print(
            f"{i}. {status} | "
            f"{result['question']} | "
            f"期望来源={result['source']} | "
            f"返回来源={result['sources']}"
        )

    output = Path(
        "outputs/evaluation_day06.json"
    )
    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    output.write_text(
        json.dumps(
            {
                "version": version,
                "top_k": args.top_k,
                "hits": correct,
                "total": total,
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("结果已写入：", output)


if __name__ == "__main__":
    main()
