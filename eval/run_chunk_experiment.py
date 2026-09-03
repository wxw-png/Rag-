"""Day 5 — chunk_size 对比实验

对比 chunk_size=300(baseline) vs chunk_size=100(细粒度)对检索质量的影响。

流程:
    1. 记录当前库状态
    2. 清库 → 用指定 chunk_size 重新入库 → 跑评估
    3. 跑完恢复成 baseline(chunk_size=300)重新入库

⚠️ 会临时清空并重建向量库, 跑完自动恢复到 chunk_size=300 状态。

跑法:
    python -m eval.run_chunk_experiment
"""
import os
import sys
from dotenv import load_dotenv
load_dotenv()

DOCS_DIR = os.getenv("DOCS_PATH", "./data/docs")


def reindex_with_chunk_size(chunk_size: int, overlap: int):
    """用指定 chunk_size 清库重建"""
    import backend.rag.loader as loader
    from backend.rag.vectorstore import add_documents, clear, count

    # 覆盖 loader 的分块参数
    loader.CHUNK_SIZE = chunk_size
    loader.CHUNK_OVERLAP = overlap

    clear()  # 清空现有库
    total = 0
    for fname in os.listdir(DOCS_DIR):
        fpath = os.path.join(DOCS_DIR, fname)
        if not os.path.isfile(fpath):
            continue
        chunks = loader.load_and_split(fpath)
        total += add_documents(chunks)
    print(f"    chunk_size={chunk_size} 入库完成, 共 {count()} 个 chunk")
    return count()


def run_eval_current(tag: str, top_k: int = 3):
    """对当前库状态跑评估(复用 run_eval 的逻辑)"""
    import subprocess
    # 用子进程跑, 避免 chain 模块状态污染
    r = subprocess.run(
        [sys.executable, "-m", "eval.run_eval", "--top-k", str(top_k), "--tag", tag],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    print(r.stdout[-400:] if r.stdout else "")
    if r.returncode != 0:
        print("  [ERR]", r.stderr[-300:])


def main():
    print("=== chunk_size 对比实验 ===\n")

    # 实验组: chunk_size=100(细粒度)
    print("[实验组] chunk_size=100(细粒度)")
    n_small = reindex_with_chunk_size(100, 20)
    run_eval_current("chunk100", top_k=3)

    # 恢复 baseline: chunk_size=300
    print("\n[恢复] chunk_size=300(baseline 状态)")
    reindex_with_chunk_size(300, 50)
    print("    已恢复到 baseline 状态")

    print("\n=== 实验完成, 结果在 eval/results/chunk100.json ===")
    print("对比 baseline.json(chunk_size=300) 看差异")


if __name__ == "__main__":
    main()
