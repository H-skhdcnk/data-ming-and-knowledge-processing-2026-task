"""实验一核心代码：Word2Vec 词向量训练与相似度分析。

单文件实现，包含课程要求的全部环节：
    01  prepare  准备训练数据（本地 CSV 抽样，或从 Amazon Polarity train 分片下载）
    02  train    同一份数据分别训练 window=2 与 window=5，导出近邻、词对、
                 PCA / t-SNE 投影，以及交给实验二的词表与 Embedding
    03  query    用训练好的向量查询近邻，并解释未登录词

依赖：gensim、numpy、matplotlib、scikit-learn（见 requirements.txt）。

    python main.py prepare --train-csv raw.csv --output data/train_sample.csv
    python main.py train --train-csv data/train_sample.csv --output-dir outputs/run1
    python main.py query --vectors outputs/run1/window_5/vectors.kv good phone
"""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
import hashlib
import html
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
import time
import unicodedata
import urllib.parse
import urllib.request


# ---------------------------------------------------------------- 预处理契约
PREPROCESSING = {
    "version": 1, "language": "English", "unicode": "NFKC",
    "lowercase": True, "html_unescape": True, "remove_html_tags": True,
    "token_pattern": r"[a-z]+(?:'[a-z]+)?|[0-9]+", "remove_stopwords": False,
    "combine": "title + space + text",
}

# 近邻查询词与词对固定，便于两组同学横向对照。
QUERIES = ["good", "bad", "great", "phone", "battery", "screen", "price", "quality", "easy", "poor"]
PAIRS = [("good", "great"), ("good", "bad"), ("phone", "battery"), ("expensive", "cheap"), ("screen", "battery")]

# 固定参数：保证 window=2 与 window=5 只差窗口这一个变量。
FIXED_PARAMETERS = {"workers": 1, "shrink_windows": False, "alpha": 0.025,
                    "min_alpha": 0.0001, "negative": 5, "hs": 0, "sample": 1e-3}

DATASET = "fancyzhx/amazon_polarity"
API = "https://datasets-server.huggingface.co/rows"


# ---------------------------------------------------------------- 基础工具
def tokenize(text):
    """按课程约定切词：NFKC、去 HTML、转小写，保留字母与数字。"""
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    return re.findall(PREPROCESSING["token_pattern"], re.sub(r"<[^>]*>", " ", text).lower())


@dataclass(frozen=True)
class Review:
    label: int  # Amazon CSV：1=负面，2=正面；实验二映射为 0/1。
    title: str
    text: str

    def tokens(self):
        return tokenize(self.title + " " + self.text)

    def key(self):
        """按模型可见文本去重，与情感标签无关。"""
        return hashlib.sha256(" ".join(self.tokens()).encode()).digest()


def read_reviews(path):
    """读取无表头或 label/title/text 表头的 Amazon CSV。"""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        first = True
        for row in reader:
            if not row or not any(field.strip() for field in row):
                continue
            fields = [field.strip().lower() for field in row]
            if first and fields in (["label", "title", "text"],
                                    ["polarity", "title", "text"],
                                    ["label", "title", "content"]):
                first = False
                continue
            first = False
            if len(row) != 3 or row[0].strip() not in {"1", "2"}:
                raise ValueError(f"{path}: 第 {reader.line_num} 行应为 label(1/2),title,text")
            review = Review(int(row[0]), row[1].strip(), row[2].strip())
            if not review.tokens():
                raise ValueError(f"{path}: 第 {reader.line_num} 行没有有效英文内容")
            yield review


def write_reviews(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["label", "title", "text"])
        writer.writerows((row.label, row.title, row.text) for row in rows)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_table(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def exclusion_keys(paths):
    return {row.key() for path in paths for row in read_reviews(path)}


def require_training_file(path):
    if Path(path).stem.lower() in {"dev", "test", "valid", "validation"}:
        raise ValueError("不能用开发集/测试集训练；请提供训练 CSV")


# ---------------------------------------------------------------- 01 数据准备
def get_batch(offset, length=100):
    query = urllib.parse.urlencode({"dataset": DATASET, "config": "amazon_polarity",
                                   "split": "train", "offset": offset, "length": length})
    for attempt in range(3):
        try:
            request = urllib.request.Request(API + "?" + query, headers={"User-Agent": "course-lab1/1.0"})
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def cached_batch(offset, length, cache_dir):
    if cache_dir is None:
        return get_batch(offset, length)
    path = Path(cache_dir) / f"train-{offset}-{length}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    result = get_batch(offset, length)
    if "num_rows_total" not in result or "rows" not in result:
        raise ValueError("数据集服务返回了非预期结构")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    write_json(temporary, result)
    temporary.replace(path)
    return result


def download_sample(size, seed, excluded, cache_dir=None):
    """只取 train 分片的随机批次，去重并排除开发/测试文本。"""
    first = cached_batch(0, 1, cache_dir)
    total = int(first["num_rows_total"])
    if total < size:
        raise ValueError("请求数量超过 train 分片规模")
    rng = random.Random(seed)
    selected, keys, offsets = [], set(), []
    for _ in range(max(20, size // 100 * 5 + 10)):
        offset = rng.randrange(max(1, total - 99))
        result = cached_batch(offset, 100, cache_dir)
        if result.get("num_rows_total") != total:
            raise ValueError("下载期间数据集发生变化，请换一个新的输出路径重试")
        offsets.append(offset)
        for item in result["rows"]:
            if item.get("truncated_cells"):
                raise ValueError("数据集返回了被截断的文本，请改用本地 CSV 方式")
            row = item["row"]
            if row["label"] not in (0, 1):
                raise ValueError("镜像的标签编码非预期")
            review = Review(row["label"] + 1, row["title"] or "", row["content"] or "")
            key = review.key()
            if not review.tokens() or key in excluded or key in keys:
                continue
            keys.add(key)
            selected.append(review)
            if len(selected) == size:
                return selected, {"dataset": DATASET, "split": "train", "offsets": offsets,
                                  "sampling": "随机训练批次；已去重", "source_rows": total}
        print(f"已取得 {len(selected)}/{size} 条训练数据", flush=True)
    raise ValueError("唯一且可用的训练数据不足，请改用本地训练 CSV")


def local_sample(path, size, seed, excluded):
    """遍历本地训练 CSV，去重与排除后做蓄水池抽样。"""
    require_training_file(path)
    rng, selected, seen = random.Random(seed), [], set()
    eligible = 0
    for row in read_reviews(path):
        key = row.key()
        if key in excluded or key in seen:
            continue
        seen.add(key)
        eligible += 1
        if len(selected) < size:
            selected.append(row)
        else:
            index = rng.randrange(eligible)
            if index < size:
                selected[index] = row
    if len(selected) < size:
        raise ValueError(f"仅有 {len(selected)} 条唯一可用数据，少于请求的 {size}")
    return selected, {"source_name": Path(path).name, "source_sha256": sha256(path),
                      "eligible_rows": eligible, "sampling": "去重与排除后蓄水池抽样"}


def prepare(args):
    if args.size < 1:
        raise ValueError("--size 必须为正整数")
    if args.output.exists() or args.output.with_suffix(".manifest.json").exists():
        raise ValueError("输出已存在；请换新路径以保留已固定的数据集")
    excluded = exclusion_keys(args.exclude_csv)
    if args.download:
        rows, info = download_sample(args.size, args.seed, excluded, args.cache_dir)
    else:
        rows, info = local_sample(args.train_csv, args.size, args.seed, excluded)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_reviews(args.output, rows)
    info.update({"seed": args.seed, "rows": len(rows),
                 "labels": dict(Counter(row.label for row in rows)),
                 "csv_sha256": sha256(args.output),
                 "label_encoding": {"1": "negative", "2": "positive"},
                 "excluded": [{"name": path.name, "sha256": sha256(path)} for path in args.exclude_csv]})
    write_json(args.output.with_suffix(".manifest.json"), info)
    print(f"已保存 {len(rows)} 条到 {args.output}；标签分布 {info['labels']}")


# ---------------------------------------------------------------- 02 训练与导出
def export_handoff(model, folder, seed):
    """导出实验二要用的词表与 Embedding：PAD 行全零、UNK 行共享随机初值。"""
    import numpy as np
    words = ["<PAD>", "<UNK>"] + model.wv.index_to_key
    matrix = np.zeros((len(words), model.vector_size), dtype=np.float32)
    matrix[1] = np.random.default_rng(seed).normal(0, 0.05, model.vector_size)
    matrix[2:] = model.wv.vectors
    np.save(folder / "embedding.npy", matrix, allow_pickle=False)
    write_json(folder / "vocab.json", {
        "pad_id": 0, "unk_id": 1, "id_to_token": words,
        "token_to_id": {word: index for index, word in enumerate(words)},
        "vector_size": model.vector_size,
    })
    write_json(folder / "preprocessing.json", PREPROCESSING)


def project_vectors(model, words, method, seed, folder):
    """把词向量降到二维画图；两个窗口各自拟合，坐标轴不可直接比较。"""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vectors = model.wv[words]
    if method == "pca":
        from sklearn.decomposition import PCA
        xy = PCA(n_components=2, svd_solver="full").fit_transform(vectors)
    else:
        from sklearn.manifold import TSNE
        xy = TSNE(n_components=2, perplexity=min(30, max(1, (len(words) - 1) / 3)),
                  random_state=seed, init="pca", learning_rate="auto").fit_transform(vectors)
    write_table(folder / "projection.csv", ["word", "x", "y"],
                [{"word": word, "x": float(point[0]), "y": float(point[1])}
                 for word, point in zip(words, xy)])
    figure, axis = plt.subplots(figsize=(10, 7), constrained_layout=True)
    axis.scatter(xy[:, 0], xy[:, 1], s=20, alpha=0.65, color="#285887")
    for word, (x, y) in zip(words[:30], xy[:30]):
        axis.annotate(word, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=8)
    axis.set_title(f"{method.upper()} | window={model.window} | {len(words)} words (30 labelled)")
    axis.set_xlabel("Projection axis 1")
    axis.set_ylabel("Projection axis 2")
    axis.text(0, -0.1, "Exploratory projection; axes of separately fitted models are not aligned.",
              transform=axis.transAxes, fontsize=9)
    figure.savefig(folder / f"{method}.png", dpi=160)
    plt.close(figure)


def train(args):
    import gensim
    import numpy as np
    from gensim.models import Word2Vec

    require_training_file(args.train_csv)
    rows = list(read_reviews(args.train_csv))
    if not rows:
        raise ValueError("训练 CSV 为空")
    keys = [row.key() for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("训练文本存在重复，请先运行 prepare")
    excluded = exclusion_keys(args.exclude_csv)
    overlap = len(set(keys) & excluded)
    if overlap:
        raise ValueError(f"{overlap} 条训练文本同时出现在开发/测试文件中")

    corpus = [row.tokens() for row in rows]
    counts = Counter(word for sentence in corpus for word in sentence)
    words = sorted((word for word in counts if counts[word] >= args.min_count),
                   key=lambda word: (-counts[word], word))[:args.plot_words]
    if len(words) < 3:
        raise ValueError("保留词不足 3 个，请增加数据或降低 --min-count")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("输出目录非空；请换一个新的运行目录")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(filename=args.output_dir / "training.log", level=logging.INFO,
                        format="%(asctime)s %(message)s", force=True)
    queries = ([word.strip().lower() for word in args.query_file.read_text().splitlines() if word.strip()]
               if args.query_file else QUERIES)

    write_json(args.output_dir / "run_manifest.json", {
        "status": "running", "training_name": args.train_csv.name,
        "training_sha256": sha256(args.train_csv),
        "rows": len(rows), "labels": dict(Counter(row.label for row in rows)),
        "token_count": sum(map(len, corpus)), "preprocessing": PREPROCESSING,
        "config": {key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items()
                   if key not in {"exclude_csv", "func"}},
        "exclusion_files": [{"name": path.name, "sha256": sha256(path)} for path in args.exclude_csv],
        "overlap_count": overlap, "python": platform.python_version(),
        "gensim": gensim.__version__, "numpy": np.__version__,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "packages": {package: importlib.metadata.version(package)
                     for package in ["gensim", "numpy", "scipy", "matplotlib", "scikit-learn"]},
        "fixed_parameters": FIXED_PARAMETERS,
        "label_encoding": {"1": "negative", "2": "positive"},
        "handoff": "window_5/embedding.npy + vocab.json + preprocessing.json",
    })

    results, pairs, neighbors = [], [], []
    for window in (2, 5):
        folder = args.output_dir / f"window_{window}"
        folder.mkdir()
        start = time.perf_counter()
        model = Word2Vec(vector_size=args.vector_size, window=window, min_count=args.min_count,
                         sg=int(args.algorithm == "skipgram"), seed=args.seed, **FIXED_PARAMETERS)
        model.build_vocab(corpus)
        model.train(corpus, total_examples=model.corpus_count, epochs=args.epochs, compute_loss=True)
        seconds = time.perf_counter() - start
        model.save(str(folder / "word2vec.model"))
        model.wv.save(str(folder / "vectors.kv"))
        export_handoff(model, folder, args.seed)
        project_vectors(model, words, args.projection, args.seed, folder)

        results.append({"window": window, "algorithm": args.algorithm,
                        "vector_size": args.vector_size, "epochs": args.epochs,
                        "vocab_size": len(model.wv), "rows": len(rows),
                        "train_seconds": round(seconds, 4),
                        "training_loss": model.get_latest_training_loss()})
        for left, right in PAIRS:
            present = left in model.wv and right in model.wv
            pairs.append({"window": window, "word1": left, "word2": right,
                          "similarity": float(model.wv.similarity(left, right)) if present else "",
                          "status": "ok" if present else "oov"})
        for word in queries:
            if word not in model.wv:
                neighbors.append({"window": window, "query": word, "rank": "",
                                  "neighbor": "", "similarity": "", "status": "oov"})
                continue
            for rank, (near, score) in enumerate(model.wv.most_similar(word, topn=5), 1):
                neighbors.append({"window": window, "query": word, "rank": rank,
                                  "neighbor": near, "similarity": float(score), "status": "ok"})
        print(f"window={window}: {len(model.wv)} 个词，训练 {seconds:.2f}s", flush=True)

    write_table(args.output_dir / "comparison.csv", list(results[0]), results)
    write_table(args.output_dir / "word_pairs.csv", list(pairs[0]), pairs)
    write_table(args.output_dir / "neighbors.csv",
                ["window", "query", "rank", "neighbor", "similarity", "status"], neighbors)
    manifest_path = args.output_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["status"] = "complete"
    write_json(manifest_path, manifest)
    print(f"完成。结果与实验二的交接文件在 {args.output_dir}")


# ---------------------------------------------------------------- 03 查询模型
def query(args):
    from gensim.models import KeyedVectors
    vectors = KeyedVectors.load(args.vectors)
    for text in args.words:
        tokens = tokenize(text)
        if len(tokens) != 1 or tokens[0] not in vectors:
            print(f"{text}: 未登录或不是单个词；该 Word2Vec 模型没有它的向量。")
            continue
        print(text, vectors.most_similar(tokens[0], topn=5))


# ---------------------------------------------------------------- 命令行
def build_parser():
    parser = argparse.ArgumentParser(description="实验一：词向量表示与相似度分析")
    commands = parser.add_subparsers(dest="command", required=True)

    prep = commands.add_parser("prepare", help="准备训练数据")
    source = prep.add_mutually_exclusive_group(required=True)
    source.add_argument("--train-csv", type=Path)
    source.add_argument("--download", action="store_true", help="只下载 Amazon Polarity 的 train 分片")
    prep.add_argument("--output", type=Path, default=Path("data/train_sample.csv"))
    prep.add_argument("--size", type=int, default=5000)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--cache-dir", type=Path, default=Path("data/download_cache"))
    prep.add_argument("--exclude-csv", type=Path, nargs="*", default=[])
    prep.set_defaults(func=prepare)

    run = commands.add_parser("train", help="训练 window=2 与 window=5 并导出")
    run.add_argument("--train-csv", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, default=Path("outputs/run1"))
    run.add_argument("--algorithm", choices=["cbow", "skipgram"], default="cbow")
    run.add_argument("--vector-size", type=int, default=128)
    run.add_argument("--epochs", type=int, default=10)
    run.add_argument("--min-count", type=int, default=2)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--plot-words", type=int, default=200)
    run.add_argument("--projection", choices=["pca", "tsne"], default="pca")
    run.add_argument("--query-file", type=Path)
    run.add_argument("--exclude-csv", type=Path, nargs="*", default=[])
    run.set_defaults(func=train)

    ask = commands.add_parser("query", help="查询训练好的向量")
    ask.add_argument("--vectors", required=True, help="window_2/ 或 window_5/vectors.kv")
    ask.add_argument("words", nargs="+")
    ask.set_defaults(func=query)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "train" and (args.vector_size < 2 or args.epochs < 1
                                    or args.min_count < 1 or args.plot_words < 3
                                    or not 0 <= args.seed <= 2 ** 32 - 1):
        parser.error("维度、轮数、min-count、plot-words 或 seed 取值非法")
    # gensim 的初始化还依赖进程级字符串哈希，需要按 seed 重启一次子进程。
    if args.command == "train" and os.environ.get("PYTHONHASHSEED") != str(args.seed):
        env = dict(os.environ, PYTHONHASHSEED=str(args.seed))
        return subprocess.call([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], env=env)
    try:
        args.func(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"实验一运行失败：{error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
