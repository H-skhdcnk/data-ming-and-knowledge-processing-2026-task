"""实验二核心代码：基于 TextCNN 的情感分类（A 组 vs B 组）。

同一个 TextCNN、同一份训练数据，只改变词嵌入初始化：
    A_random   随机初始化
    B_word2vec 用实验一 window=5 的 Word2Vec 向量初始化

依赖：torch、numpy、matplotlib（见 requirements.txt）；词表与向量来自实验一。

    python main.py train `
        --train-csv  ../exp01-word2vec/data/train_sample.csv `
        --dev-csv    ../../2025-spring/exp02-sentiment-classificationn/dataset/dev.csv `
        --test-csv   ../../2025-spring/exp02-sentiment-classificationn/dataset/test.csv `
        --handoff    ../exp01-word2vec/outputs/formal/window_5 `
        --output-dir outputs/my-run

    python main.py predict --output-dir outputs/my-run "The screen is clear but battery life is terrible."
"""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import html
import json
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------- 预处理契约
# 必须与实验一完全一致，实验二用它核对词表确实来自同一次预处理。
PREPROCESSING = {
    "version": 1, "language": "English", "unicode": "NFKC",
    "lowercase": True, "html_unescape": True, "remove_html_tags": True,
    "token_pattern": r"[a-z]+(?:'[a-z]+)?|[0-9]+", "remove_stopwords": False,
    "combine": "title + space + text",
}

MAX_LENGTH = 100      # 统一截断/补齐到 100 个词位
BATCH_SIZE = 64
KERNELS = (3, 4, 5)   # 三个卷积窗口
LABELS = ("negative", "positive")


# ---------------------------------------------------------------- 数据读取
def tokenize(text):
    text = unicodedata.normalize("NFKC", html.unescape(text)).replace("’", "'")
    return re.findall(PREPROCESSING["token_pattern"], re.sub(r"<[^>]*>", " ", text).lower())


@dataclass(frozen=True)
class Review:
    label: int  # Amazon CSV：1=负面，2=正面，训练时映射为 0/1
    title: str
    text: str

    def tokens(self):
        return tokenize(self.title + " " + self.text)

    def key(self):
        return hashlib.sha256(" ".join(self.tokens()).encode()).digest()


def read_reviews(path):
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


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_table(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def require_training_file(path):
    if Path(path).stem.lower() in {"dev", "test", "valid", "validation"}:
        raise ValueError("不能用开发集/测试集训练；请提供训练 CSV")


# ---------------------------------------------------------------- 模型
class TextCNN(nn.Module):
    """窗口 3/4/5 各 100 个滤波器；池化前屏蔽越过有效词长的窗口。"""

    def __init__(self, vocab_size, embedding_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        self.convolutions = nn.ModuleList(
            nn.Conv2d(1, 100, (width, embedding_size)) for width in KERNELS
        )
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(300, 2))

    def forward(self, token_ids):
        embedded = self.embedding(token_ids).unsqueeze(1)
        lengths = token_ids.ne(0).sum(dim=1)
        features = []
        for width, conv in zip(KERNELS, self.convolutions):
            activated = conv(embedded).squeeze(-1).relu()
            valid_starts = (lengths - width + 1).clamp_min(1)
            valid = torch.arange(activated.size(-1), device=token_ids.device) < valid_starts[:, None]
            pooled = activated.masked_fill(~valid[:, None, :], 0).amax(dim=-1)
            features.append(pooled)
        return self.classifier(torch.cat(features, dim=1))


# ---------------------------------------------------------------- 交接数据
def load_handoff(folder, train_file):
    """读取实验一导出的词表与 Embedding，并核对它确实来自这份训练数据。"""
    folder = Path(folder)
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    preprocessing = json.loads((folder / "preprocessing.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder.parent / "run_manifest.json").read_text(encoding="utf-8"))
    if preprocessing != PREPROCESSING or manifest["training_sha256"] != sha256(train_file):
        raise ValueError("词表与向量必须来自实验一、且用同一份训练 CSV 训练")
    ids = vocab["token_to_id"]
    tokens = vocab["id_to_token"]
    if (vocab["pad_id"], vocab["unk_id"]) != (0, 1) or ids != {token: index for index, token in enumerate(tokens)}:
        raise ValueError("实验一词表映射不符合约定")
    matrix = np.load(folder / "embedding.npy", allow_pickle=False)
    if (matrix.shape != (len(tokens), vocab["vector_size"])
            or not np.isfinite(matrix).all() or matrix[0].any()):
        raise ValueError("实验一导出的 Embedding 矩阵不合法")
    return vocab, torch.tensor(matrix, dtype=torch.float32)


def encode(tokens, vocab):
    """截断/补齐到 MAX_LENGTH，未登录词用 UNK(1)，补齐用 PAD(0)。"""
    ids = [vocab["token_to_id"].get(token, 1) for token in tokens[:MAX_LENGTH]]
    return ids + [0] * (MAX_LENGTH - len(ids))


def load_splits(train_file, dev_file, test_file):
    require_training_file(train_file)
    train, dev, test = (list(read_reviews(path)) for path in (train_file, dev_file, test_file))
    keys = lambda rows: {row.key() for row in rows}
    train_keys, test_keys = keys(train), keys(test)
    if train_keys & (keys(dev) | test_keys):
        raise ValueError("训练集与开发/测试集重叠；请在实验一中排除这两个文件")
    # 原始 dev 与 test 可能共享评论；保留完整测试集，从开发集中剔除。
    clean_dev = [row for row in dev if row.key() not in test_keys]
    for name, rows in (("train", train), ("dev", clean_dev), ("test", test)):
        if {row.label for row in rows} != {1, 2}:
            raise ValueError(f"{name} 必须同时包含 Amazon 标签 1 和 2")
    return train, clean_dev, test, len(dev) - len(clean_dev)


def dataset(rows, vocab):
    ids = torch.tensor([encode(row.tokens(), vocab) for row in rows], dtype=torch.long)
    labels = torch.tensor([row.label - 1 for row in rows], dtype=torch.long)
    return TensorDataset(ids, labels)


# ---------------------------------------------------------------- 评测
def metrics(target, prediction):
    """混淆矩阵行是真实类别、列是预测类别，顺序为负面、正面。"""
    matrix = torch.bincount(target * 2 + prediction, minlength=4).reshape(2, 2)
    true_positive = matrix.diag()
    totals = matrix.sum(0) + matrix.sum(1)
    f1 = 2 * true_positive / totals.clamp_min(1)
    return {"accuracy": float(true_positive.sum() / matrix.sum()),
            "macro_f1": float(f1.mean()), "confusion_matrix": matrix.tolist()}


@torch.inference_mode()
def evaluate(model, loader, loss_fn):
    model.eval()
    total = 0.0
    predictions, targets = [], []
    for x, y in loader:
        logits = model(x)
        total += loss_fn(logits, y).item() * y.size(0)
        predictions.append(logits.argmax(dim=1))
        targets.append(y)
    target, prediction = torch.cat(targets), torch.cat(predictions)
    return {**metrics(target, prediction), "loss": total / len(target)}, prediction.tolist()


def train_model(name, data, initial, vocab, epochs, seed):
    """训练一组模型：按开发集 Macro-F1 选最佳轮次，再在测试集上评估。"""
    train, dev, test = data
    # 两组共享随机种子与训练顺序，只差初始化。
    torch.manual_seed(seed)
    model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
    if initial is not None:
        with torch.no_grad():
            # PAD 行保持全零，UNK 行共享同一随机初值。
            model.embedding.weight[2:].copy_(initial[2:])
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    dev_loader = DataLoader(dev, batch_size=BATCH_SIZE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_score, best_epoch, best_state = -1.0, 0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * y.size(0)
        score, _ = evaluate(model, dev_loader, loss_fn)
        history.append({"model": name, "epoch": epoch, "train_loss": loss_sum / len(train),
                        "dev_loss": score["loss"], "dev_macro_f1": score["macro_f1"]})
        print(f"{name} epoch {epoch}: dev macro-F1 {score['macro_f1']:.4f}", flush=True)
        if score["macro_f1"] > best_score:
            best_score, best_epoch = score["macro_f1"], epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    score, predictions = evaluate(model, DataLoader(test, batch_size=BATCH_SIZE), loss_fn)
    return model, {"best_dev_epoch": best_epoch, **score}, predictions, history


def plot_history(history, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name in ("A_random", "B_word2vec"):
        rows = [row for row in history if row["model"] == name]
        for axis, key, label in zip(axes, ("train_loss", "dev_macro_f1"), ("Train loss", "Dev Macro-F1")):
            axis.plot([row["epoch"] for row in rows], [row[key] for row in rows], marker="o", label=name)
            axis.set(xlabel="Epoch", ylabel=label)
            axis.legend()
    figure.savefig(output, dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------- 两个命令
def run(args):
    train, dev, test, removed = load_splits(args.train_csv, args.dev_csv, args.test_csv)
    vocab, embedding = load_handoff(args.handoff, args.train_csv)
    data = tuple(dataset(rows, vocab) for rows in (train, dev, test))
    args.output_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "counts": {"train": len(train), "dev": len(dev), "test": len(test),
                   "dev_removed_test_overlap": removed},
        "label_order": list(LABELS), "seed": args.seed, "epochs": args.epochs,
        "input_sha256": {name: sha256(path) for name, path in
                         (("train", args.train_csv), ("dev", args.dev_csv), ("test", args.test_csv),
                          ("embedding", Path(args.handoff) / "embedding.npy"))},
        "models": {},
    }
    history, predictions = [], {}
    for name, initial in (("A_random", None), ("B_word2vec", embedding)):
        model, report["models"][name], predictions[name], series = train_model(
            name, data, initial, vocab, args.epochs, args.seed
        )
        torch.save(model.state_dict(), args.output_dir / f"{name}.pt")
        history.extend(series)

    errors = []
    for review, a_prediction, b_prediction in zip(test, predictions["A_random"], predictions["B_word2vec"]):
        gold = review.label - 1
        if a_prediction == b_prediction == gold:
            continue
        tokens = review.tokens()[:MAX_LENGTH]
        errors.append({"gold": LABELS[gold], "A": LABELS[a_prediction], "B": LABELS[b_prediction],
                       "title": review.title, "text": review.text,
                       "oov_count": sum(token not in vocab["token_to_id"] for token in tokens)})

    write_json(args.output_dir / "metrics.json", report)
    write_json(args.output_dir / "vocab.json", vocab)
    write_table(args.output_dir / "history.csv",
                ["model", "epoch", "train_loss", "dev_loss", "dev_macro_f1"], history)
    write_table(args.output_dir / "errors.csv",
                ["gold", "A", "B", "title", "text", "oov_count"], errors)
    plot_history(history, args.output_dir / "curves.png")
    print(json.dumps(report, ensure_ascii=False, indent=2))


@torch.inference_mode()
def predict(args):
    vocab = json.loads((args.output_dir / "vocab.json").read_text(encoding="utf-8"))
    tokens = tokenize(args.text)
    if not tokens:
        raise ValueError("请输入至少含一个英文词的评论")
    x = torch.tensor([encode(tokens, vocab)], dtype=torch.long)
    for name in ("A_random", "B_word2vec"):
        model = TextCNN(len(vocab["id_to_token"]), vocab["vector_size"])
        model.load_state_dict(torch.load(args.output_dir / f"{name}.pt", map_location="cpu", weights_only=True))
        probabilities = model.eval()(x).softmax(dim=-1)[0]
        print(name, LABELS[int(probabilities.argmax())],
              {label: round(float(value), 4) for label, value in zip(LABELS, probabilities)})


# ---------------------------------------------------------------- 命令行
def build_parser():
    parser = argparse.ArgumentParser(description="实验二：基于 TextCNN 的情感分类")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="训练 A/B 两组并评估")
    for name in ("train-csv", "dev-csv", "test-csv", "handoff", "output-dir"):
        train.add_argument(f"--{name}", required=True, type=Path)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--epochs", type=int, default=5)
    train.set_defaults(func=run)

    inference = commands.add_parser("predict", help="用训练好的模型预测一条评论")
    inference.add_argument("--output-dir", type=Path, required=True)
    inference.add_argument("text")
    inference.set_defaults(func=predict)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "train" and args.epochs < 1:
        parser.error("--epochs 至少为 1")
    try:
        args.func(args)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"实验二运行失败：{error}\n")


if __name__ == "__main__":
    main()
