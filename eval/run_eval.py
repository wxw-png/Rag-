"""Day 5 — RAGAS 评估主脚本

跑法:
    python -m eval.run_eval                 # baseline(用 chain.py 里的 TOP_K=3)
    python -m eval.run_eval --top-k 5       # 优化实验:top_k=5 重跑对比

流程:
    1. 对每条评估问题跑 RAG, 拿 answer + contexts
    2. 可回答问题(17 条)→ 走 RAGAS 四指标
    3. 库外问题(4 条)  → 单独算拒答率(是否正确答"无法回答")
    4. 结果存 eval/results/ 下的 json, 供对比

设计说明:
    - 库外和可回答分开评估(见 eval_dataset.py 类型标注)
      RAGAS 的 context_recall/faithfulness 针对"有答案"设计,
      库外题 ground_truth 是"无法回答", 混进去会失真
    - LLM 裁判用 DeepSeek(和主系统同一个, 省得再配), embedding 用本地 bge-m3
"""
import os
import sys
import json
import argparse
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

from eval.eval_dataset import EVAL_SAMPLES


def build_ragas_llm_and_emb():
    """构建 RAGAS 用的 LLM 裁判 + embedding(包一层 wrapper)"""
    from langchain_openai import ChatOpenAI
    from langchain_ollama import OllamaEmbeddings
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    llm = ChatOpenAI(
        api_key=os.getenv("API_KEY"),
        base_url=os.getenv("BASE_URL"),
        model=os.getenv("MODEL"),
        temperature=0,   # 评估要可复现, 温度设 0
    )
    emb = OllamaEmbeddings(
        model=os.getenv("EMBED_MODEL", "bge-m3"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )
    return LangchainLLMWrapper(llm), LangchainEmbeddingsWrapper(emb)


def is_refusal(answer: str) -> bool:
    """判断系统是否'拒答'(答了'无法回答'一类)"""
    keywords = ["无法回答", "没有相关", "未找到", "无法找到", "抱歉", "不知道", "没有提到", "未提及"]
    return any(k in answer for k in keywords)


def run_rag_on_samples(top_k: int):
    """对所有评估问题跑 RAG, 拿 answer + contexts

    返回 (answerable_data, refusal_records)
    """
    # 动态覆盖 TOP_K:优化实验时改检索数量
    import backend.rag.chain as chain_mod
    chain_mod.TOP_K = top_k
    # 清缓存的链, 确保用新 TOP_K 重建
    chain_mod._chain = None
    from backend.rag.chain import chat

    answerable = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    refusal_records = []  # 库外题: [(q, answer, 是否正确拒答)]

    for i, (q, gt, typ) in enumerate(EVAL_SAMPLES, 1):
        print(f"  [{i}/{len(EVAL_SAMPLES)}] ({typ}) {q[:30]}...", flush=True)
        result = chat(q)
        answer = result["answer"]
        contexts = [s["content"] for s in result["sources"]]

        if typ == "库外":
            # 库外题:期望系统拒答
            correct = is_refusal(answer)
            refusal_records.append({"question": q, "answer": answer, "correct_refusal": correct})
        else:
            answerable["question"].append(q)
            answerable["answer"].append(answer)
            answerable["contexts"].append(contexts)
            answerable["ground_truth"].append(gt)

    return answerable, refusal_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=3, help="检索 top_k(默认 3=baseline)")
    parser.add_argument("--tag", type=str, default="", help="结果文件标签, 如 baseline / topk5")
    args = parser.parse_args()

    tag = args.tag or f"topk{args.top_k}"
    print(f"=== RAGAS 评估开始 (top_k={args.top_k}, tag={tag}) ===\n")

    # 1. 跑 RAG
    print("[1/3] 对评估集跑 RAG...")
    answerable, refusal_records = run_rag_on_samples(args.top_k)

    # 2. 库外题拒答率
    n_refusal = len(refusal_records)
    n_correct = sum(r["correct_refusal"] for r in refusal_records)
    refusal_rate = n_correct / n_refusal if n_refusal else 0.0
    print(f"\n[2/3] 库外题拒答率: {n_correct}/{n_refusal} = {refusal_rate:.1%}")

    # 3. 可回答题走 RAGAS
    print(f"\n[3/3] 对 {len(answerable['question'])} 条可回答题跑 RAGAS 四指标(调 LLM, 需 1-2 分钟)...")
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

    # DeepSeek 只支持 n=1, 而 answer_relevancy 默认 strictness=3(生成3个候选问题→n=3→报错)
    # 降到 1 让它兼容 DeepSeek。代价:relevancy 分数噪声略大, 但可用
    answer_relevancy.strictness = 1

    ragas_llm, ragas_emb = build_ragas_llm_and_emb()
    dataset = Dataset.from_dict(answerable)
    ragas_result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=ragas_llm,
        embeddings=ragas_emb,
    )

    # 4. 汇总 + 存盘
    scores = {k: float(v) for k, v in ragas_result._repr_dict.items()} \
        if hasattr(ragas_result, "_repr_dict") else dict(ragas_result)
    summary = {
        "tag": tag,
        "top_k": args.top_k,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "n_answerable": len(answerable["question"]),
        "ragas_scores": scores,
        "refusal_rate": refusal_rate,
        "refusal_detail": refusal_records,
    }

    os.makedirs("eval/results", exist_ok=True)
    out_path = f"eval/results/{tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n=== 评估完成, 结果存入 {out_path} ===")
    print(f"RAGAS 四指标:")
    for k, v in scores.items():
        print(f"  {k:22} {v:.4f}")
    print(f"库外拒答率:              {refusal_rate:.1%}")


if __name__ == "__main__":
    main()
