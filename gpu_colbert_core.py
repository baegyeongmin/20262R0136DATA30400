"""Independent frozen ColBERTv2 contextual-token core. No downloads/data loaders.

Native head128 queries/head180 documents; all128 query slots score (MASK too).
CLI self-test uses fabricated text/arrays and a tiny random BERT, never assets.
"""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
from pathlib import Path
import string
import sys
import tempfile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODEL = "colbert-ir/colbertv2.0"
REVISION = "c1e84128e85ef755c096a95bdb06b47793b13acf"
DOC_LEN, QUERY_LEN, VIEWS, DIM = 180, 128, 5, 128
PINS = {"transformers": "4.57.3", "huggingface-hub": "0.36.2", "tokenizers": "0.22.2", "safetensors": "0.8.0"}
ASSETS = {
    "config.json": {"size": 743, "sha256": "cbdcc01dc7772fd0e5e1d85d5de695faf8c4935ae3c7ea3fdb6c24397b284f3c"},
    "artifact.metadata": {"size": 1633, "sha256": "0ddc5a54234cff6d13bc9411250a5479d9d96f3ffbace76d8a1884144377e434"},
    "tokenizer.json": {"size": 466081, "sha256": "5fd1c882abbd30517dced455a2c9768945ec726b96727927e4959348d9de550b"},
    "tokenizer_config.json": {"size": 405, "sha256": "a16a31c8d474339d7a46afe7eb8583b24f8b74806af6e25294506523f9d0acfb"},
    "special_tokens_map.json": {"size": 112, "sha256": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3"},
    "vocab.txt": {"size": 231508, "sha256": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"},
    "model.safetensors": {"size": 438349816, "sha256": "3f58890b1dfdfec066ef12ba431fa9d56992da9e30a53489242c4156e37e9017"}}
HEADER_SHA = "c7f68167dc247196abc8918fd711b66f0a3484005cf988bb41dbdbd7794f90cd"
PUNCTUATION_IDS = tuple([*range(999, 1014), *range(1024, 1037), *range(1063, 1067)])
SPECIAL = {"pad": 0, "unk": 100, "cls": 101, "sep": 102, "mask": 103, "query": 1, "document": 2}
POLICY = {"version": 1, "query_length": QUERY_LEN, "document_length": DOC_LEN, "views": VIEWS, "dimension": DIM,
    "truncation": "native_head", "query_mask_augmentation": True, "attend_to_mask_tokens": False,
    "query_scoring_slots": QUERY_LEN, "view_aggregation": "mean_nonempty", "token_aggregation": "mean_fixed128_maxsim",
    "document_punctuation_mask": True, "old_score_inputs": False}

class Error(Exception):
    def __init__(self, code=7): self.code = code
def require(value, code=7):
    if not value: raise Error(code)
def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""): h.update(b)
    return h.hexdigest()

def verify_assets(snapshot, weights=False):
    root = Path(snapshot)
    for name, proof in ASSETS.items():
        if name == "model.safetensors" and not weights: continue
        path = root / name
        require(path.is_file() and path.stat().st_size == proof["size"] and sha(path) == proof["sha256"])
    require(all(importlib.metadata.version(n) == v for n, v in PINS.items()))
    return root

def tokenizer_provenance(snapshot):
    verify_assets(snapshot)
    return {"model": MODEL, "revision": REVISION, "assets": {k: v for k, v in ASSETS.items() if k != "model.safetensors"},
        "policy": POLICY.copy(), "special_ids": SPECIAL.copy(), "punctuation_ids": list(PUNCTUATION_IDS), "pins": PINS.copy()}

def _tokenizer_contract(tokenizer):
    require(tokenizer.padding_side == tokenizer.truncation_side == "right")
    require([tokenizer.pad_token_id, tokenizer.unk_token_id, tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.mask_token_id] == [0, 100, 101, 102, 103])
    require(tokenizer.convert_tokens_to_ids("[unused0]") == 1 and tokenizer.convert_tokens_to_ids("[unused1]") == 2)
    require(tokenizer.do_lower_case is True)

def load_tokenizer(snapshot):
    verify_assets(snapshot)
    from transformers import BertTokenizerFast
    tokenizer = BertTokenizerFast.from_pretrained(str(snapshot), local_files_only=True)
    _tokenizer_contract(tokenizer)
    require(tuple(sorted({tokenizer.encode(s, add_special_tokens=False)[0] for s in string.punctuation})) == PUNCTUATION_IDS)
    return tokenizer

def _native(tokenizer, texts, length, marker, query):
    _tokenizer_contract(tokenizer)
    packed = tokenizer(texts, padding="max_length", truncation=True, max_length=length-1,
        return_attention_mask=True, return_token_type_ids=False, verbose=False)
    ids = np.asarray(packed["input_ids"], dtype=np.int32)
    mask = np.asarray(packed["attention_mask"], dtype=np.uint8)
    require(ids.shape == mask.shape == (len(texts), length-1))
    ids = np.concatenate([ids[:, :1], np.full((len(texts), 1), marker, np.int32), ids[:, 1:]], 1)
    mask = np.concatenate([mask[:, :1], np.ones((len(texts), 1), np.uint8), mask[:, 1:]], 1)
    if query: ids[ids == SPECIAL["pad"]] = SPECIAL["mask"]
    return {"input_ids": ids, "attention_mask": mask}

def tokenize_queries(tokenizer, records, max_length=QUERY_LEN):
    require(max_length == QUERY_LEN and isinstance(records, list) and len(records) > 0, 2)
    texts, valid = [], []
    for row in records:
        require(isinstance(row, dict) and isinstance(row.get("reviews"), list) and len(row["reviews"]) == VIEWS, 2)
        values = [r.get("text") if isinstance(r, dict) else None for r in row["reviews"]]
        require(all(isinstance(t, str) for t in values), 2)
        present = [bool(t.strip()) for t in values]; require(any(present), 6)
        texts.extend(values); valid.append(present)
    out = _native(tokenizer, texts, QUERY_LEN, SPECIAL["query"], True)
    out = {k: v.reshape(len(records), VIEWS, QUERY_LEN) for k, v in out.items()}
    out["view_valid"] = np.asarray(valid, np.uint8)
    return out

def tokenize_documents(tokenizer, texts, max_length=DOC_LEN):
    require(max_length == DOC_LEN and isinstance(texts, list) and len(texts) > 0 and all(isinstance(t, str) for t in texts), 2)
    out = _native(tokenizer, texts, DOC_LEN, SPECIAL["document"], False)
    skipped = {tokenizer.encode(s, add_special_tokens=False)[0] for s in string.punctuation}
    out["document_mask"] = ((out["input_ids"] != 0) & ~np.isin(out["input_ids"], list(skipped))).astype(np.uint8)
    return out

class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        from transformers import BertModel
        self.bert = BertModel(config, add_pooling_layer=True)
        self.linear = nn.Linear(config.hidden_size, DIM, bias=False)
    def forward(self, ids, attention_mask):
        hidden = self.bert(input_ids=ids, attention_mask=attention_mask, return_dict=True).last_hidden_state
        return F.normalize(self.linear(hidden).float(), p=2, dim=-1)

def _state_specs():
    specs = {"bert.embeddings." + k: (torch.float32, shape) for k, shape in {
        "word_embeddings.weight": (30522, 768), "position_embeddings.weight": (512, 768),
        "token_type_embeddings.weight": (2, 768), "LayerNorm.weight": (768,), "LayerNorm.bias": (768,)}.items()}
    specs["bert.embeddings.position_ids"] = (torch.int64, (1, 512))
    for layer in range(12):
        prefix = "bert.encoder.layer." + str(layer) + "."
        shapes = {**{f"attention.self.{n}.{k}": shape for n in ("query", "key", "value")
            for k, shape in (("weight", (768, 768)), ("bias", (768,)))},
            "attention.output.dense.weight": (768, 768), "attention.output.dense.bias": (768,),
            "attention.output.LayerNorm.weight": (768,), "attention.output.LayerNorm.bias": (768,),
            "intermediate.dense.weight": (3072, 768), "intermediate.dense.bias": (3072,),
            "output.dense.weight": (768, 3072), "output.dense.bias": (768,),
            "output.LayerNorm.weight": (768,), "output.LayerNorm.bias": (768,)}
        specs.update({prefix + k: (torch.float32, v) for k, v in shapes.items()})
    specs.update({"bert.pooler.dense.weight": (torch.float32, (768, 768)), "bert.pooler.dense.bias": (torch.float32, (768,)),
        "linear.weight": (torch.float32, (DIM, 768))})
    require(len(specs) == 201 and sum(int(np.prod(s)) for _, s in specs.values()) == 109581056)
    return specs

def _strict_state(model, state, production=True):
    state = dict(state)
    if production:
        specs = _state_specs(); require(set(state) == set(specs))
        require(all(state[k].dtype == dtype and tuple(state[k].shape) == shape for k, (dtype, shape) in specs.items()))
    position = state.pop("bert.embeddings.position_ids", None)
    require(position is not None and torch.equal(position, torch.arange(model.bert.config.max_position_embeddings).reshape(1, -1)))
    model.load_state_dict(state, strict=True)  # pooler loaded; forward never uses its pooled output

def load_encoder(snapshot, device):
    root = verify_assets(snapshot, weights=True)
    with (root / "model.safetensors").open("rb") as f:
        size = int.from_bytes(f.read(8), "little"); require(size == 23536)
        require(hashlib.sha256(f.read(size)).hexdigest() == HEADER_SHA)
    from transformers import BertConfig
    from safetensors.torch import load_file
    config = BertConfig.from_json_file(str(root / "config.json"))
    require(config.model_type == "bert" and config.hidden_size == 768 and config.num_hidden_layers == 12
        and config.num_attention_heads == 12 and config.intermediate_size == 3072 and config.vocab_size == 30522
        and config.max_position_embeddings == 512 and config.type_vocab_size == 2)
    model = Encoder(config); state = load_file(str(root / "model.safetensors"), device="cpu")
    _strict_state(model, state); del state
    model.requires_grad_(False); model.eval(); model.to(torch.device(device))
    model.identity = {"model": MODEL, "revision": REVISION, "assets": ASSETS, "policy": POLICY,
        "pins": PINS, "loaded_tensors": 201, "loaded_elements_including_position_buffer": 109581056,
        "missing_keys": 0, "unexpected_keys": 0, "attention": model.bert.config._attn_implementation}
    return model

load_model = load_encoder

@torch.inference_mode()
def encode(model, input_ids, attention_mask):
    device = next(model.parameters()).device
    ids = torch.as_tensor(input_ids, device=device); mask = torch.as_tensor(attention_mask, device=device)
    require(ids.ndim == 2 and ids.shape == mask.shape and ids.shape[1] in (QUERY_LEN, DOC_LEN), 6)
    require(ids.dtype in (torch.int32, torch.int64) and bool(((ids >= 0) & (ids < model.bert.config.vocab_size)).all()), 6)
    require(bool(((mask == 0) | (mask == 1)).all()), 6)
    model.eval()
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        vectors = model(ids.long(), mask.long())
    require(bool(torch.isfinite(vectors).all()), 6)
    return vectors.half()

def encode_queries(model, ids, attention_mask):
    shape = tuple(ids.shape); require(len(shape) == 3 and shape[1:] == (VIEWS, QUERY_LEN), 6)
    return encode(model, ids.reshape(-1, QUERY_LEN), attention_mask.reshape(-1, QUERY_LEN)).reshape(shape[0], VIEWS, QUERY_LEN, DIM)

def encode_documents(model, ids, attention_mask):
    vectors = encode(model, ids, attention_mask)
    ids = torch.as_tensor(ids, device=vectors.device)
    skipped = torch.tensor(PUNCTUATION_IDS, dtype=ids.dtype, device=ids.device)
    mask = (ids != SPECIAL["pad"]) & ~torch.isin(ids, skipped)
    vectors = vectors * mask.unsqueeze(-1)  # native zeroed PAD/punctuation vectors
    return vectors, mask

@torch.inference_mode()
def exact_scores(Q, view_valid, D, document_mask, doc_tile=256, query_tile=4):
    require(Q.ndim == D.ndim + 1 == 4 and tuple(Q.shape[1:]) == (VIEWS, QUERY_LEN, DIM)
        and tuple(D.shape[1:]) == (DOC_LEN, DIM) and Q.device == D.device and Q.dtype == D.dtype
        and Q.dtype in (torch.float16, torch.float32), 6)
    valid = torch.as_tensor(view_valid, device=Q.device)
    mask = torch.as_tensor(document_mask, device=D.device)
    require(tuple(valid.shape) == tuple(Q.shape[:2]) and tuple(mask.shape) == tuple(D.shape[:2])
        and type(doc_tile) is int and doc_tile > 0 and type(query_tile) is int and query_tile > 0, 6)
    require(bool(((valid == 0) | (valid == 1)).all()) and bool(((mask == 0) | (mask == 1)).all()), 6)
    valid, mask = valid.bool(), mask.bool(); require(bool(valid.any(1).all()), 6)
    require(bool(torch.isfinite(Q).all()), 6)
    # A single bool reduction avoids a full-catalog boolean temporary or per-tile host sync.
    finite = torch.ones((), dtype=torch.bool, device=D.device)
    for d in range(0, len(D), doc_tile): finite &= torch.isfinite(D[d:d+doc_tile]).all()
    require(bool(finite), 6)
    out = torch.empty((len(Q), len(D)), dtype=torch.float32, device=Q.device)
    for q in range(0, len(Q), query_tile):
        part = Q[q:q+query_tile]; count = len(part); present = valid[q:q+count]
        for d in range(0, len(D), doc_tile):
            docs = D[d:d+doc_tile]; width = len(docs)
            dots = part.reshape(-1, DIM) @ docs.reshape(-1, DIM).T
            dots = dots.reshape(count, VIEWS, QUERY_LEN, width, DOC_LEN)
            dots.masked_fill_(~mask[d:d+width][None, None, None, :, :], -torch.inf)
            per_view = dots.amax(-1).float().mean(2)
            per_view.masked_fill_(~present[:, :, None], 0.)
            out[q:q+count, d:d+width] = per_view.sum(1) / present.sum(1).float()[:, None]
    return out

def self_test():
    import ast
    import copy
    from types import SimpleNamespace
    from transformers import BertConfig, BertTokenizerFast
    from safetensors.torch import save_file, load_file
    torch.set_num_threads(1); torch.manual_seed(42)
    checks = 0
    def check(value):
        nonlocal checks
        require(value); checks += 1
    def fails(call):
        nonlocal checks
        try: call()
        except Exception: checks += 1
        else: raise AssertionError("missing synthetic rejection")
    evidence = Path(__file__).resolve().parent / "output/kaggle_20261123/colbert_public_metadata"
    source = evidence / "colbert_src"
    pins = {
        "colbert_modeling_tokenization_query_tokenization.py": "c765b93f0ad1386de0566edc0d349ec4cca0683f0f77a505b09c036fc025c285",
        "colbert_modeling_tokenization_doc_tokenization.py": "65df0d05ed77abe0667196d9aa4e1d4d13dbf865f23a87fa31ff367f3d6910be",
        "colbert_modeling_tokenization_utils.py": "d2d48ce274335cc8f5fa95dcb3b117d9aa832d520a7d2ec2b3128866aba6d018",
        "colbert_modeling_colbert.py": "29f54b1916a32b5682befc331f5391c5e757642cc7bc2a1842511b28bc7e378b"}
    # Exact official class/functions via AST only: no ColBERT package/native extension import.
    def public_defs(name, wanted, namespace):
        path = source / name; require(sha(path) == pins[name])
        nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in wanted]
        require({n.name for n in nodes} == set(wanted)); exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    with tempfile.TemporaryDirectory(prefix="colbert_core_synthetic_") as temporary:
        root = Path(temporary)
        vocab = ["synthetic" + str(i) for i in range(1100)]
        for i, token in ((0, "[PAD]"), (1, "[unused0]"), (2, "[unused1]"), (100, "[UNK]"),
                (101, "[CLS]"), (102, "[SEP]"), (103, "[MASK]"), (104, "hello"), (105, "world"), (106, "tail")):
            vocab[i] = token
        for index, symbol in zip(PUNCTUATION_IDS, string.punctuation): vocab[index] = symbol
        (root / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
        tokenizer = BertTokenizerFast(vocab_file=str(root / "vocab.txt"), do_lower_case=True)
        _tokenizer_contract(tokenizer); check(True)
        rows = [{"query_id": "synthetic0", "reviews": [{"text": s} for s in
            ("hello [MASK] world!", "", " ", "hello " * 200 + "tail", "world")]},
            {"reviews": [{"text": "hello world"}] * 5}]
        packed = tokenize_queries(tokenizer, rows)
        check(set(packed) == {"input_ids", "attention_mask", "view_valid"} and packed["input_ids"].dtype == np.int32
            and packed["attention_mask"].dtype == packed["view_valid"].dtype == np.uint8
            and packed["input_ids"].shape == packed["attention_mask"].shape == (2, 5, QUERY_LEN))
        check(packed["view_valid"].tolist() == [[1, 0, 0, 1, 1], [1] * 5])
        ids, attn = packed["input_ids"][0, 0], packed["attention_mask"][0, 0]
        check(ids[0] == 101 and ids[1] == 1 and 0 not in ids and ((ids == 103) & (attn == 0)).any()
            and ((ids == 103) & (attn == 1)).any())
        check(106 not in packed["input_ids"][0, 3])  # native HEAD, not head/tail
        fails(lambda: tokenize_queries(tokenizer, [{"reviews": [{"text": " "}] * 5}]))
        fails(lambda: tokenize_queries(tokenizer, rows, 32))
        docs = tokenize_documents(tokenizer, ["hello! world", "", "hello " * 220 + "tail"])
        check(set(docs) == {"input_ids", "attention_mask", "document_mask"} and docs["input_ids"].shape == (3, DOC_LEN)
            and docs["document_mask"].dtype == np.uint8)
        check(bool((docs["document_mask"][:, :2] == 1).all()) and 106 not in docs["input_ids"][-1])
        check(bool((docs["document_mask"][docs["input_ids"] == 0] == 0).all())
            and bool((docs["document_mask"][np.isin(docs["input_ids"], PUNCTUATION_IDS)] == 0).all()))
        config = SimpleNamespace(checkpoint="synthetic", query_maxlen=QUERY_LEN, doc_maxlen=DOC_LEN,
            query_token="[Q]", query_token_id="[unused0]", doc_token="[D]", doc_token_id="[unused1]", attend_to_mask_tokens=False)
        namespace = {"torch": torch, "DEVICE": torch.device("cpu"), "ColBERTConfig": object,
            "class_factory": lambda _: SimpleNamespace(raw_tokenizer_from_pretrained=lambda _: tokenizer)}
        public_defs("colbert_modeling_tokenization_utils.py", ["_insert_prefix_token"], namespace)
        public_defs("colbert_modeling_tokenization_query_tokenization.py", ["QueryTokenizer"], namespace)
        public_defs("colbert_modeling_tokenization_doc_tokenization.py", ["DocTokenizer"], namespace)
        native_q = namespace["QueryTokenizer"](config, verbose=0)
        flat = [r["text"] for row in rows for r in row["reviews"]]
        qids, qmask = native_q.tensorize(flat)
        check(np.array_equal(qids.numpy().reshape(2, 5, QUERY_LEN), packed["input_ids"]))
        check(np.array_equal(qmask.numpy().reshape(2, 5, QUERY_LEN), packed["attention_mask"]))
        dids, dmask = namespace["DocTokenizer"](config).tensorize(["hello! world", "", "hello " * 220 + "tail"])
        check(np.array_equal(dids.numpy(), docs["input_ids"]) and np.array_equal(dmask.numpy(), docs["attention_mask"]))
        # Short native doc batches use longest padding; fixed180 differs only by trailing PAD/zero mask.
        short_ids, short_mask = namespace["DocTokenizer"](config).tensorize(["hello", ""])
        ours = tokenize_documents(tokenizer, ["hello", ""])
        check(np.array_equal(short_ids.numpy(), ours["input_ids"][:, :short_ids.shape[1]])
            and np.array_equal(short_mask.numpy(), ours["attention_mask"][:, :short_ids.shape[1]])
            and not ours["attention_mask"][:, short_ids.shape[1]:].any())
        tiny = BertConfig(vocab_size=1100, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, max_position_embeddings=512, hidden_dropout_prob=.1, attention_probs_dropout_prob=.1)
        model = Encoder(tiny).eval(); state = {k: v.clone() for k, v in model.state_dict().items()}
        state["bert.embeddings.position_ids"] = torch.arange(512).reshape(1, -1)
        save_file(state, str(root / "tiny.safetensors"))
        restored = Encoder(tiny).eval(); _strict_state(restored, load_file(str(root / "tiny.safetensors")), production=False)
        check(all(torch.equal(a, restored.state_dict()[k]) for k, a in model.state_dict().items()))
        bad = dict(state); bad["linear.bias"] = torch.zeros(DIM)
        fails(lambda: _strict_state(restored, bad, production=False))
        bad = dict(state); bad["bert.embeddings.position_ids"] = torch.zeros((1, 512), dtype=torch.long)
        fails(lambda: _strict_state(restored, bad, production=False))
        bad = dict(state); bad.pop("bert.pooler.dense.weight")
        fails(lambda: _strict_state(restored, bad, production=False))
        q = encode_queries(model, packed["input_ids"], packed["attention_mask"])
        d, scoring_mask = encode_documents(model, docs["input_ids"], docs["attention_mask"])
        with torch.inference_mode():
            qh = model.bert(torch.tensor(packed["input_ids"].reshape(-1, QUERY_LEN)).long(),
                attention_mask=torch.tensor(packed["attention_mask"].reshape(-1, QUERY_LEN)).long()).last_hidden_state
            q32 = F.normalize(model.linear(qh).float(), dim=-1).reshape(2, VIEWS, QUERY_LEN, DIM)
            dh = model.bert(torch.tensor(docs["input_ids"]).long(), attention_mask=torch.tensor(docs["attention_mask"]).long()).last_hidden_state
            dm = torch.tensor(docs["document_mask"], dtype=torch.bool)
            d32 = F.normalize(model.linear(dh).float() * dm[:, :, None], dim=-1)
        check(q.dtype == d.dtype == torch.float16 and q.shape == (2, VIEWS, QUERY_LEN, DIM) and d.shape == (3, DOC_LEN, DIM))
        check(torch.equal(q, q32.half()) and torch.equal(d, d32.half()) and torch.equal(dm, scoring_mask))
        check(bool((d[~dm] == 0).all()) and torch.allclose(q.float().norm(dim=-1), torch.ones(q.shape[:-1]), atol=.001))
        before = q.clone()
        with torch.no_grad(): model.bert.pooler.dense.weight.fill_(100); model.bert.pooler.dense.bias.fill_(100)
        check(torch.equal(before, encode_queries(model, packed["input_ids"], packed["attention_mask"])))
        public_defs("colbert_modeling_colbert.py", ["colbert_score", "colbert_score_reduce"], namespace)
        native_config = SimpleNamespace(total_visible_gpus=0, interaction="colbert")
        expected = torch.empty((2, 3))
        for b in range(2):
            valid_scores = [namespace["colbert_score"](q32[b, r:r+1], d32, dm, config=native_config) / QUERY_LEN
                for r in range(VIEWS) if packed["view_valid"][b, r]]
            expected[b] = torch.stack(valid_scores).mean(0)
        actual32 = exact_scores(q32, packed["view_valid"], d32, dm, doc_tile=2, query_tile=1)
        fp32_difference = float((actual32 - expected).abs().max()); check(fp32_difference < 2e-7)
        actual16 = exact_scores(q, packed["view_valid"], d, dm, doc_tile=2, query_tile=1)
        fp16_difference = float((actual16 - expected).abs().max()); check(fp16_difference < .001)
        check(torch.equal(actual16, exact_scores(q, packed["view_valid"], d, dm, doc_tile=256, query_tile=4)))
        check(torch.equal(actual16, torch.cat([exact_scores(q, packed["view_valid"], d[:1], dm[:1]),
            exact_scores(q, packed["view_valid"], d[1:], dm[1:])], 1)))
        padding = d.clone(); padding[~dm] = 100
        check(torch.equal(actual16, exact_scores(q, packed["view_valid"], padding, dm)))
        no_doc = dm.clone(); no_doc[0] = False
        check(torch.isneginf(exact_scores(q, packed["view_valid"], d, no_doc)[:, 0]).all())
        fails(lambda: exact_scores(q, np.zeros((2, VIEWS), np.uint8), d, dm))
        fails(lambda: exact_scores(q, packed["view_valid"], d, dm, doc_tile=0))
        header_path = evidence / "files/safetensors_header.json"; check(sha(header_path) == HEADER_SHA)
        header = json.loads(header_path.read_bytes()); header.pop("__metadata__", None); specs = _state_specs()
        check(set(header) == set(specs) and all(tuple(header[k]["shape"]) == shape
            and header[k]["dtype"] == ("I64" if dtype == torch.int64 else "F32") for k, (dtype, shape) in specs.items()))
        check(POLICY["query_scoring_slots"] == 128 and model.linear.bias is None and not model.training)
    print(json.dumps({"self_test_passed": 1, "checks": checks, "max_fp32_difference": fp32_difference,
        "max_fp16_difference": fp16_difference, "network_used": 0, "provided_data_used": 0, "full_weights_loaded": 0}, sort_keys=True))

if __name__ == "__main__":
    try:
        require(sys.argv[1:] == ["self-test"], 2); self_test()
    except Exception as e:
        print(json.dumps({"error_code": getattr(e, "code", 1)})); sys.exit(getattr(e, "code", 1))
