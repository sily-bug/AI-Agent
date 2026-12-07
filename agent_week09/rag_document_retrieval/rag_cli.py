
from __future__ import annotations

import argparse

from rag_pipeline import (
    build_index,
    load_active,
    query_index,
)

from embedding_pipeline import (
    SentenceTransformerEncoder,
)


def main():
    parser = argparse.ArgumentParser(
        description="第九周 RAG 文档索引与检索"
    )

    sub = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # build 命令
    build = sub.add_parser(
        "build", help="构建并发布新索引"
    )

    build.add_argument(
        "--docs", required=True
    )
    build.add_argument(
        "--index-dir",
        default="outputs/rag_index",
    )
    build.add_argument(
        "--model",
        default=(
            "sentence-transformers/"
            "paraphrase-multilingual-MiniLM-L12-v2"
        ),
    )
    build.add_argument(
        "--device", default="cpu"
    )
    build.add_argument(
        "--strategy",
        choices=["fixed", "recursive", "section"],
        default="section",
    )
    build.add_argument(
        "--chunk-size", type=int, default=80
    )
    build.add_argument(
        "--overlap", type=int, default=10
    )
    build.add_argument(
        "--batch-size", type=int, default=8
    )
    build.add_argument(
        "--allow-partial",
        action="store_true",
    )

    # query 命令
    query = sub.add_parser(
        "query", help="查询当前知识库"
    )

    query.add_argument("question")
    query.add_argument(
        "--index-dir",
        default="outputs/rag_index",
    )
    query.add_argument(
        "--device", default="cpu"
    )
    query.add_argument(
        "--top-k", type=int, default=3
    )
    query.add_argument(
        "--min-score",
        type=float,
        default=None,
    )

    args = parser.parse_args()

    try:
        if args.command == "build":
            encoder = SentenceTransformerEncoder(
                model_id=args.model,
                device=args.device,
            )

            result = build_index(
                args.docs,
                args.index_dir,
                encoder,
                strategy=args.strategy,
                chunk_size=args.chunk_size,
                chunk_overlap=args.overlap,
                batch_size=args.batch_size,
                allow_partial=args.allow_partial,
            )

            print(
                f"已发布索引版本 {result.version}; "
                f"records={result.records}; "
                f"chunks={result.chunks}"
            )
            print(
                f"导入错误={len(result.errors)}; "
                f"警告={len(result.warnings)}"
            )

        else:
            _, corpus = load_active(
                args.index_dir
            )

            encoder = SentenceTransformerEncoder(
                model_id=corpus.model_id,
                device=args.device,
            )

            version, hits = query_index(
                args.index_dir,
                args.question,
                encoder,
                top_k=args.top_k,
                min_score=args.min_score,
            )

            print(f"索引版本: {version}")

            if not hits:
                print(
                    "没有满足当前检索条件的候选证据；"
                    "无法确认答案"
                )

            for hit in hits:
                print(
                    f"[{hit.rank}] "
                    f"score={hit.score:.4f} "
                    f"source={hit.source} "
                    f"page={hit.page} "
                    f"section={hit.section}"
                )
                print(hit.text)

    except (
        ValueError,
        RuntimeError,
        OSError,
        KeyError,
    ) as exc:
        parser.exit(
            1, f"执行失败: {exc}\n"
        )


if __name__ == "__main__":
    main()
