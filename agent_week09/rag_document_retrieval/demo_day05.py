
from embedding_pipeline import (
    SentenceTransformerEncoder,
    load_corpus,
)
from vector_retriever import retrieve


def main():
    # 1. 加载 Day 4 已保存的文档向量
    corpus = load_corpus("outputs/embeddings")

    # 2. 使用与文档索引一致的模型
    encoder = SentenceTransformerEncoder(
        model_id=corpus.model_id,
        device="cpu",
    )

    # 3. 用户问题
    question = "员工出差的车票费用怎么报销？"

    # 4. 执行向量检索
    hits = retrieve(
        question,
        encoder,
        corpus,
        top_k=3,
    )

    # 5. 输出结果
    if not hits:
        print("没有检索到符合条件的文档")
        return

    for hit in hits:
        print("=" * 50)
        print("排名:", hit.rank)
        print("相似度:", round(hit.score, 4))
        print("来源:", hit.source)
        print("页码:", hit.page)
        print("章节:", hit.section)
        print("内容:", hit.text)


if __name__ == "__main__":
    main()
