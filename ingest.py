import time; start = time.time()
import hashlib, json, uuid
from pathlib import Path
import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance, PointStruct, SparseVector, SparseVectorParams, Modifier,
    Filter, FieldCondition, MatchValue, PointIdsList, PayloadSchemaType,
)

DOCS_DIR = Path("docs")
MANIFEST = Path("manifest_hybrid.json")   # {file name: hash} for PDFs that finished completely
COLLECTION = "docs_hybrid"                # dense + BM25 vectors
BATCH = 128                               # chunks embedded and saved per checkpoint

model = SentenceTransformer("BAAI/bge-small-en-v1.5")          # dense, meaning-based
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")   # sparse, keyword-based
client = QdrantClient(host="localhost", port=6333)
if not client.collection_exists(COLLECTION):
    client.create_collection(
        COLLECTION,
        vectors_config={"dense": VectorParams(size=384, distance=Distance.COSINE)},
        # IDF modifier: rare words count more than common ones (needed for BM25)
        sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)},
    )
try:   # index on "source" keeps per-PDF lookups fast; harmless if it already exists
    client.create_payload_index(COLLECTION, field_name="source",
                                field_schema=PayloadSchemaType.KEYWORD)
except Exception:
    pass

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)


def load_manifest():
    if MANIFEST.exists():
        try:
            return json.loads(MANIFEST.read_text())
        except json.JSONDecodeError:
            print("manifest unreadable, starting a fresh one (stored chunks are still checked)")
    return {}


def save_manifest(done):
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(done))
    tmp.replace(MANIFEST)   # atomic: a shutdown mid-write cannot leave a half-written file


def file_hash(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def parse(path):
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc):
            text = page.get_text().strip()
            if text:
                yield i + 1, text


def is_noisy(text):
    """True for chunks that are mostly chart labels, numbers or tiny lines."""
    if len(text.split()) < 25:
        return True
    alpha = sum(c.isalpha() or c.isspace() for c in text) / len(text)
    lines = [l for l in text.split("\n") if l.strip()]
    short = sum(len(l.split()) <= 3 for l in lines) / max(len(lines), 1)
    return alpha < 0.75 or short > 0.6


def chunk_id(source, page, text):
    """Same text on the same page of the same file always gets the same ID."""
    digest = hashlib.md5(text.encode()).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}|{page}|{digest}"))


def stored_ids(source):
    """IDs of the chunks already saved in Qdrant for this PDF."""
    flt = Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))])
    ids, offset = set(), None
    while True:
        pts, offset = client.scroll(COLLECTION, scroll_filter=flt, limit=1000, offset=offset,
                                    with_payload=False, with_vectors=False)
        ids.update(str(p.id) for p in pts)
        if offset is None:
            return ids


done = load_manifest()
pdfs = sorted(DOCS_DIR.glob("*.pdf"))
print("Found", len(pdfs), "PDFs")

for n, pdf in enumerate(pdfs, 1):
    tag = f"[{n}/{len(pdfs)}] {pdf.name}"
    h = file_hash(pdf)

    if done.get(pdf.name) == h:
        print(f"{tag}: already ingested")
        continue
    if pdf.name not in done:   # a new file name: is it a copy of a PDF we already have?
        twin = next((name for name, old in done.items() if old == h), None)
        if twin:
            print(f"{tag}: same content as {twin}, skipped")
            continue

    try:
        chunks = {}   # chunk id -> (text, metadata); identical chunks on one page collapse
        for page_no, text in parse(pdf):
            for chunk in splitter.split_text(text):
                if is_noisy(chunk):
                    continue
                chunks[chunk_id(pdf.name, page_no, chunk)] = (
                    chunk, {"source": pdf.name, "page": page_no})
        if not chunks:
            print(f"{tag}: no text (scanned?)")
            continue

        have = stored_ids(pdf.name)
        new_ids = [i for i in chunks if i not in have]
        stale = list(have - set(chunks))   # stored chunks that are no longer in the PDF
        kept = len(chunks) - len(new_ids)
        if pdf.name in done:
            print(f"{tag}: changed, {len(new_ids)} new chunks, {kept} unchanged, {len(stale)} removed")
        elif kept:
            print(f"{tag}: resuming, {kept} of {len(chunks)} chunks already stored")

        for j in range(0, len(new_ids), BATCH):   # each saved batch is a checkpoint
            batch = new_ids[j : j + BATCH]
            texts = [chunks[i][0] for i in batch]
            vectors = model.encode(texts, batch_size=64, normalize_embeddings=True)
            sparse = list(sparse_model.embed(texts))   # documents use embed(), queries use query_embed()
            client.upsert(COLLECTION, points=[
                PointStruct(
                    id=i,
                    vector={
                        "dense": v.tolist(),
                        "sparse": SparseVector(indices=s.indices.tolist(), values=s.values.tolist()),
                    },
                    payload={**chunks[i][1], "text": chunks[i][0]},
                )
                for i, v, s in zip(batch, vectors, sparse)
            ])

        if stale:
            client.delete(COLLECTION, points_selector=PointIdsList(points=stale))

        done[pdf.name] = h   # recorded only after every chunk is saved
        save_manifest(done)
        print(f"{tag}: done, {len(new_ids)} chunks added")
    except Exception as e:
        print(f"{tag}: FAILED, {e}")

print("Total minutes:", (time.time() - start) / 60)