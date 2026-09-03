"""快速入库脚本(临时, Day 2 测完可删, 或保留作开发期工具)

用法:
    python quick_ingest.py            # 重置 + 入库 data/docs/ 下所有支持的文件
    python quick_ingest.py --append   # 不清空, 追加入库

支持: .pdf / .docx / .md / .txt
"""
import sys
from pathlib import Path

from backend.rag.loader import load_and_split
from backend.rag.vectorstore import add_documents, count, clear


SUPPORTED = {".pdf", ".docx", ".md", ".txt"}


def main():
    append_mode = "--append" in sys.argv

    if not append_mode:
        before = count()
        clear()
        print(f"清空知识库: {before} → {count()} chunks\n")
    else:
        print(f"追加模式, 当前 {count()} chunks\n")

    docs_dir = Path("data/docs")
    if not docs_dir.exists():
        print(f"❌ 目录不存在: {docs_dir.resolve()}")
        sys.exit(1)

    files = [f for f in docs_dir.iterdir() if f.suffix.lower() in SUPPORTED]
    if not files:
        print(f"❌ {docs_dir} 下没有可入库的文件(支持: {SUPPORTED})")
        sys.exit(1)

    total = 0
    for f in sorted(files):
        try:
            chunks = load_and_split(str(f))
            added = add_documents(chunks)
            total += added
            print(f"  ✅ {f.name}: {added} chunks")
        except Exception as e:
            print(f"  ❌ {f.name}: {e}")

    print(f"\n入库完成, 总数: {count()} chunks (本次新增 {total})")


if __name__ == "__main__":
    main()
