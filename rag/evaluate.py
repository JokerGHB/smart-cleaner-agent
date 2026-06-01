"""
RAG 质量评估脚本

按阶段分解每条查询的耗时并统计命中率，帮助量化 RAG 系统质量。

使用方法：
    python rag/evaluate.py                           # 运行全部测试
    python rag/evaluate.py --category 选购指南        # 只测试某一分类
    python rag/evaluate.py --output results.csv       # 指定输出文件

输出：
    - 控制台：逐题详细报告
    - eval_results.csv：详细结果表（可导入 Excel/表格分析）
    - eval_summary.txt：汇总统计（可存档对比版本迭代）
"""

import sys
import os
import csv
import time
import argparse

# 强制离线
os.environ["HF_HUB_OFFLINE"] = "1"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config_handler import chroma_conf, rerank_conf
from rag.vector_store import VectorStoreService
from rag.reranker import get_reranker
from rag.rag_service import _is_simple_query
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from model.factory import chat_model
from utils.path_tool import get_abs_path
from utils.prompt_handler import load_rag_prompt


def load_test_questions(file_path: str) -> list[dict]:
    """加载评测问题 CSV"""
    questions = []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["id"] = int(row["id"])
            questions.append(row)
    return questions


def get_sources_str(docs: list[Document]) -> str:
    """从检索结果中提取来源文件名，用 | 连接"""
    sources = []
    for doc in docs:
        src = os.path.basename(doc.metadata.get("source", "未知")) or "未知"
        sources.append(src)
    return " | ".join(sources)


def check_hit(docs: list[Document], expected_source: str) -> bool:
    """检查检索结果中是否包含预期的来源文件"""
    if not expected_source:
        return True  # 简单交互题不需要检索
    for doc in docs:
        src = os.path.basename(doc.metadata.get("source", "")) or ""
        if src == expected_source:
            return True
    return False


def build_context(docs: list[Document]) -> str:
    """将文档列表拼接成 RAG 提示中的 context 字段"""
    parts = []
    for i, doc in enumerate(docs, 1):
        parts.append(f"参考资料{i}. {doc.page_content} | 源数据：{doc.metadata}")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description="RAG 质量评估工具")
    parser.add_argument("--category", type=str, default=None,
                        help="只测试指定分类（如：选购指南）")
    parser.add_argument("--output", type=str, default=None,
                        help="结果 CSV 输出路径（默认 eval_results.csv）")
    parser.add_argument("--questions", type=str, default="data/eval_questions.csv",
                        help="测试问题 CSV 路径")
    args = parser.parse_args()

    # ── 配置参数 ──
    k = chroma_conf.get("k", 5)
    use_reranker = rerank_conf.get("use_reranker", True)

    # ── 加载测试问题 ──
    questions_path = get_abs_path(args.questions)
    all_questions = load_test_questions(questions_path)

    if args.category:
        all_questions = [q for q in all_questions if q["category"] == args.category]
        print(f"\n筛选分类 [{args.category}]：{len(all_questions)} 题")
    else:
        # 移除简单交互题（不计入统计）
        all_questions = [q for q in all_questions if q["category"] != "简单交互"]
        print(f"\n（已排除 简单交互 类，不纳入 Hit Rate 统计）")

    print(f"\n{'='*60}")
    print(f"  RAG 质量评估 — 共 {len(all_questions)} 道测试题")
    print(f"{'='*60}")
    print(f"  检索参数: k={k}, Reranker={'启用' if use_reranker else '禁用'}")
    print(f"  Reranker top_k: {rerank_conf.get('rerank_top_k', 3)}")
    print(f"{'='*60}\n")

    # ── 初始化服务（单例） ──
    vector_service = VectorStoreService()
    vector_store = vector_service.vector_store  # Chroma 实例
    prompt_text = load_rag_prompt()
    prompt_template = PromptTemplate.from_template(prompt_text)
    # 复制一条不带 streaming 的 chain 用于评测（不影响主应用）
    chain = prompt_template | chat_model | StrOutputParser()

    # ── 逐题评测 ──
    results = []

    for q in all_questions:
        qid = q["id"]
        category = q["category"]
        question = q["question"]
        expected_source = q["expected_source"]
        notes = q["notes"]
        is_simple = _is_simple_query(question)

        print(f"[{qid:02d}] [{category}] {question}")
        t_start = time.time()

        # ═══ 阶段 1：向量检索 ═══
        t0 = time.time()
        try:
            raw = vector_store.similarity_search_with_relevance_scores(
                question, k=k
            )
            if raw and isinstance(raw[0], tuple):
                retrieved_docs = [d for d, _ in raw]
                relevance_scores = [round(s, 4) for _, s in raw]
            else:
                retrieved_docs = raw
                relevance_scores = []
        except Exception as e:
            print(f"       [ERR] 检索异常: {e}")
            continue
        t_retrieval = time.time() - t0

        if not retrieved_docs:
            print(f"       [WARN] 未检索到任何文档")
            continue

        # 命中检查
        hit = check_hit(retrieved_docs, expected_source)
        retrieved_sources = get_sources_str(retrieved_docs)

        # 打印命中 + 文档详情
        hit_mark = "[HIT]" if hit else "[MISS]"
        print(f"       检索 {t_retrieval:.2f}s  "
              f"{hit_mark} hit={expected_source}  "
              f"来源: [{retrieved_sources}]")
        for i, doc in enumerate(retrieved_docs):
            score = relevance_scores[i] if i < len(relevance_scores) else None
            src = os.path.basename(doc.metadata.get("source", "未知"))
            score_str = f" score={score}" if score is not None else ""
            print(f"         └ #{i+1} [{src}]{score_str}  {doc.page_content[:60].replace(chr(10), ' ')}...")

        # ═══ 阶段 2：Reranker ═══
        t_reranker = 0.0
        if use_reranker and not is_simple and len(retrieved_docs) > 1:
            t1 = time.time()
            try:
                reranker = get_reranker()
                final_docs = reranker.rerank(question, retrieved_docs)
                t_reranker = time.time() - t1
                print(f"       Reranker {t_reranker:.2f}s  "
                      f"排序: {get_sources_str(final_docs)}")
            except Exception as e:
                print(f"       [WARN] Reranker 异常: {e}")
                final_docs = retrieved_docs
        else:
            final_docs = retrieved_docs
            if use_reranker and is_simple:
                print(f"       Reranker 跳过 (简单查询)")
            elif not use_reranker:
                pass  # 不打印，保持简洁

        # ═══ 阶段 3：LLM 生成 ═══
        t2 = time.time()
        context = build_context(final_docs)
        try:
            answer = chain.invoke({"input": question, "context": context})
        except Exception as e:
            answer = f"[生成异常] {e}"
        t_generation = time.time() - t2
        t_total = time.time() - t_start

        # 回答预览
        answer_one_line = answer.replace("\n", " ").strip()
        preview = (answer_one_line[:120] + "...") if len(answer_one_line) > 120 else answer_one_line
        print(f"       生成 {t_generation:.2f}s  {preview}")
        print(f"       [TOTAL] 总耗时 {t_total:.2f}s")
        print()

        # 记录结果
        results.append({
            "id": qid,
            "category": category,
            "question": question,
            "expected_source": expected_source,
            "notes": notes,
            "retrieved_sources": retrieved_sources,
            "hit": "是" if hit else "否",
            "answer": answer,
            "retrieval_time": round(t_retrieval, 3),
            "reranker_time": round(t_reranker, 3),
            "generation_time": round(t_generation, 3),
            "total_time": round(t_total, 3),
        })

    # ═══ 汇总输出 ═══
    total = len(results)
    if total == 0:
        print("没有有效结果，退出。")
        return

    hits = sum(1 for r in results if r["hit"] == "是")
    hit_rate = hits / total * 100
    avg_total = sum(r["total_time"] for r in results) / total
    avg_retrieval = sum(r["retrieval_time"] for r in results) / total
    avg_reranker = sum(r["reranker_time"] for r in results) / total
    avg_generation = sum(r["generation_time"] for r in results) / total

    print(f"\n{'='*60}")
    print(f"  评测汇总")
    print(f"{'='*60}")
    print(f"  总题数:            {total}")
    print(f"  Hit Rate:          {hits}/{total}  ({hit_rate:.1f}%)")
    print(f"  平均总耗时:        {avg_total:.2f}s")
    print(f"  平均检索耗时:      {avg_retrieval:.2f}s")
    print(f"  平均 Reranker:     {avg_reranker:.2f}s")
    print(f"  平均生成耗时:      {avg_generation:.2f}s")

    # 按分类统计
    categories = sorted(set(r["category"] for r in results))
    print(f"\n  各分类命中率:")
    for cat in categories:
        cat_r = [r for r in results if r["category"] == cat]
        cat_hits = sum(1 for r in cat_r if r["hit"] == "是")
        cat_avg = sum(r["total_time"] for r in cat_r) / len(cat_r)
        print(f"    [{cat}]  {cat_hits}/{len(cat_r)}  "
              f"({cat_hits/len(cat_r)*100:.0f}%)  "
              f"平均 {cat_avg:.2f}s")

    # 未命中列表
    misses = [r for r in results if r["hit"] == "否"]
    if misses:
        print(f"\n  [MISS] 未命中 ({len(misses)} 题):")
        for r in misses:
            print(f"    [{r['id']:02d}] {r['question']}")
            print(f"          期望: {r['expected_source']}  "
                  f"实际: [{r['retrieved_sources']}]")

    print(f"{'='*60}\n")

    # ── 保存详细结果 CSV ──
    output_path = args.output or get_abs_path("eval_results.csv")
    fieldnames = [
        "id", "category", "question", "expected_source", "notes",
        "retrieved_sources", "hit", "answer",
        "retrieval_time", "reranker_time", "generation_time", "total_time",
    ]
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"详细结果已保存: {output_path}")

    # ── 保存汇总 TXT ──
    summary_path = get_abs_path("eval_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"RAG 评估汇总 ({time.strftime('%Y-%m-%d %H:%M')})\n")
        f.write(f"参数: k={k}, Reranker={'启用' if use_reranker else '禁用'}, "
                f"top_k={rerank_conf.get('rerank_top_k', 3)}\n")
        f.write(f"{'='*50}\n")
        f.write(f"总题数:        {total}\n")
        f.write(f"Hit Rate:      {hit_rate:.1f}%  ({hits}/{total})\n")
        f.write(f"平均总耗时:    {avg_total:.2f}s\n")
        f.write(f"平均检索耗时:  {avg_retrieval:.2f}s\n")
        f.write(f"平均 Reranker: {avg_reranker:.2f}s\n")
        f.write(f"平均生成耗时:  {avg_generation:.2f}s\n")
        f.write(f"{'='*50}\n")
        for cat in categories:
            cat_r = [r for r in results if r["category"] == cat]
            cat_hits = sum(1 for r in cat_r if r["hit"] == "是")
            f.write(f"[{cat}]  Hit: {cat_hits}/{len(cat_r)}\n")
    print(f"汇总统计已保存: {summary_path}")
    print()


if __name__ == "__main__":
    main()
