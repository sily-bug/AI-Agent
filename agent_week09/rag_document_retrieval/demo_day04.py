
from document_loader import import_directory
from document_chunker import chunk_documents
from embedding_pipeline import (
    SentenceTransformerEncoder,
    embed_chunks,
    embed_query,
    save_corpus,
    load_corpus,
)


def main():
    # 1. 加载原始文档
    report = import_directory("company_docs")

    if report.errors:
        print("存在未成功导入的文档：")
        for error in report.errors:
            print(" -", error)

    if not report.records:
        raise RuntimeError("没有成功解析的文档")

    # 2. 切分文档
    chunks = chunk_documents(
        report.records,
        strategy="section",
        chunk_size=80,
        chunk_overlap=10,
    )

    # 3. 加载本地 Embedding 模型
    encoder = SentenceTransformerEncoder(
        device="cpu",
    )

    # 4. 构建文档向量
    corpus = embed_chunks(
        chunks,
        encoder,
        batch_size=8,
    )

    print("Chunk 数量：", len(corpus.chunks))
    print("向量矩阵形状：", corpus.vectors.shape)
    print("Embedding 模型：", corpus.model_id)

    # 5. 保存并重新加载向量集合
    save_corpus(corpus, "outputs/embeddings")

    restored = load_corpus(
        "outputs/embeddings"
    )

    # 6. 将新问题转换为查询向量
    query_vector = embed_query(
        "员工出差产生的车票费用如何报销？",
        encoder,
        restored,
    )

    print("Query Vector shape:", query_vector.shape)
    print("Query Vector 前五维：", query_vector[:5])


if __name__ == "__main__":
    main()
