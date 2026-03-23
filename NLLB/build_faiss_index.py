"""
Build FAISS index from docs.txt using sentence-transformers embeddings.
Processes in batches to avoid OOM.
"""
import argparse
import numpy as np
import faiss
import yaml
from transformers import AutoTokenizer, AutoModel
import torch


def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def embed_batch(texts, tokenizer, model, device):
    inputs = tokenizer(
        texts, padding=True, truncation=True,
        max_length=512, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    emb = outputs.last_hidden_state.mean(dim=1)
    return emb.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Build FAISS index")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ecfg = cfg["embeddings"]

    docs_path = ecfg["docs_path"]
    index_path = ecfg["faiss_index_path"]
    model_name = ecfg["model_name"]
    device = ecfg.get("device", "cpu")

    docs = open(docs_path, encoding="utf-8").read().splitlines()
    docs = [d for d in docs if d.strip()]
    print(f"Loaded {len(docs)} docs")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    all_vectors = []
    for i in range(0, len(docs), args.batch_size):
        batch = docs[i : i + args.batch_size]
        vecs = embed_batch(batch, tokenizer, model, device)
        all_vectors.append(vecs)
        print(f"  Embedded {min(i + args.batch_size, len(docs))}/{len(docs)}")

    vectors = np.vstack(all_vectors).astype("float32")
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, index_path)
    print(f"Saved FAISS index ({vectors.shape[0]} vectors) to {index_path}")


if __name__ == "__main__":
    main()
