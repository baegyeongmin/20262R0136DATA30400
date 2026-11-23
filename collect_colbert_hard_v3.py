"""Read-only, exact-version own-hard-negative ColBERT collector.

collect/watch require a raw-SHA-pinned PM run binding. watch polls every30s,
with a durable30600s total deadline across resume. Only terminal numeric JSON,
completed DEV top200 and accepted TEST top10 are downloaded. No model/catalog
bytes, raw logs or private input arrays. Never maps IDs, creates a CSV,
submits, starts a job or downloads an encoder/catalog. self-test is synthetic.
"""
from __future__ import annotations
import argparse
import ast
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import struct
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
KERNEL = "pure30101/data304-colbert-hard2-20261123"
STATIC_SOURCE_SHA = {
    "gpu_colbert_core.py": "d994f1b2f70fffbd777bb3e2c87b1f3c04a3957670faa312ced26a1955a88003",
    "prepare_colbert_train_v1.py": "52aedcfa0f1a9e46dc8dcfce5cfd147ac7d5be0f91d9b44376048a533ac4562f",
    "gpu_colbert_train_v1.py": "43f47c48c693d2d8666607bfb954efa6a4c0c31df3740998fd0e222237427492",
    "GPU_COLBERT_TRAIN_V1_PLAN.json": "8c1b224995ba09f50452fe7b5084081fdeafe7b8d4b673c6f9ee00d914a716b5",
    "GPU_COLBERT_HARD_V2_PLAN.json": "a14083ef677bcd5e0e6a4cac8643313337ebebcefaabd6a08bee20ef0709d089"}
HARD_SOURCE = "gpu_colbert_hard_v2.py"
PLAN_SHA = STATIC_SOURCE_SHA["GPU_COLBERT_HARD_V2_PLAN.json"]
DATA_PLAN_SHA = STATIC_SOURCE_SHA["GPU_COLBERT_TRAIN_V1_PLAN.json"]
PREPARED_SHA = "58ddb220d881f4612ca77a632c33808661246a1edb08ae1f49eec9a8b9064014"
ORDER_SHA = "ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4"
PUBLIC_SHA = "62f06151191ee7a284edea21398dcafc1f000298a81e43a7ea971c83b786bbe8"
PARENT_RATES = {"queries": 5.053803409397712, "documents": 517.7405477291339, "reviews": 1298.8821933495633}
SMALL_ASSETS = {
    "config.json": {"size": 743, "sha256": "cbdcc01dc7772fd0e5e1d85d5de695faf8c4935ae3c7ea3fdb6c24397b284f3c"},
    "artifact.metadata": {"size": 1633, "sha256": "0ddc5a54234cff6d13bc9411250a5479d9d96f3ffbace76d8a1884144377e434"},
    "tokenizer.json": {"size": 466081, "sha256": "5fd1c882abbd30517dced455a2c9768945ec726b96727927e4959348d9de550b"},
    "tokenizer_config.json": {"size": 405, "sha256": "a16a31c8d474339d7a46afe7eb8583b24f8b74806af6e25294506523f9d0acfb"},
    "special_tokens_map.json": {"size": 112, "sha256": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3"},
    "vocab.txt": {"size": 231508, "sha256": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"}}
PREFIX = "colbert_hard_run/"
JSON_NAMES = ("attempt.json", "warmup_history.json", "resource.json", "mining.json", "train_history.json", "selection.json", "dev_decision.json", "completion.json", "refusal.json", "interrupted.json")
BOOT_NAMES = ("colbert_hard_bootstrap_receipt.json", "colbert_hard_bootstrap_error.json")
ALLOWED_JSON = {*BOOT_NAMES, *(PREFIX + n for n in JSON_NAMES)}
EXPORTS = {"dev_top200.npy", "test_top10.npy", "selected_encoder.pt"}
REQUIRED = {BOOT_NAMES[0], *(PREFIX + n for n in JSON_NAMES[:8])}
TERMINAL = {"COMPLETE", "ERROR", "CANCELED", "CANCELLED"}
ACTIVE = {"QUEUED", "RUNNING", "PENDING", "INITIALIZING"}
MAX_JSON, MAX_NPY, WATCH_CAP, POLL_SECONDS = 1 << 20, 2 << 20, 30600, 30
IDENTITY_KEYS = ("trainer_sha256", "core_sha256", "preparer_sha256", "base_sha256", "data_plan_sha256", "plan_sha256", "prepared_sha256", "order_sha256", "attention_backend")


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(value, code=7):
    if not value: raise Error(code)


def valid_sha(v): return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
def digest(raw): return hashlib.sha256(raw).hexdigest()
def encoded(value): return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
def file_record(raw): return {"sha256": digest(raw), "size": len(raw)}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""): h.update(block)
    return h.hexdigest()


def read_json(raw):
    need(isinstance(raw, bytes) and len(raw) <= MAX_JSON)
    def bad_constant(value): raise Error(7)
    result = json.loads(raw, parse_constant=bad_constant)
    need(type(result) is dict); return result


def regular(path):
    p = Path(path); need(p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)), 2)
    return p


def remote_safe(name):
    need(type(name) is str and name and "\\" not in name and ":" not in name and "\x00" not in name)
    need(not PurePosixPath(name).is_absolute() and all(x not in ("", ".", "..") for x in name.split("/")))
    return name


def output_path(path):
    p = Path(path).expanduser().absolute()
    need(not any(x.is_symlink() for x in (p, *p.parents)), 2)
    p = p.resolve(); parent = (ROOT / "output/kaggle_20261123").resolve()
    need(p != parent and p.is_relative_to(parent), 2); return p


def local_path(root, name):
    remote_safe(name); p = root / name
    need(not any(x.is_symlink() for x in (p, *p.parents)), 2)
    need(p.resolve().is_relative_to(root.resolve()), 2); return p


def publish(root, name, raw):
    target = local_path(root, name); target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists(): need(regular(target).read_bytes() == raw, 4); return False
    with tempfile.NamedTemporaryFile(prefix=".publish_", dir=target.parent, delete=False) as f:
        tmp = Path(f.name); f.write(raw); f.flush(); os.fsync(f.fileno())
    try:
        try: os.link(tmp, target)
        except FileExistsError: need(regular(target).read_bytes() == raw, 4)
    finally: tmp.unlink(missing_ok=True)
    return True


def replace_json(root, name, value):
    target = local_path(root, name); raw = encoded(value)
    with tempfile.NamedTemporaryFile(prefix=".checkpoint_", dir=root, delete=False) as f:
        tmp = Path(f.name); f.write(raw); f.flush(); os.fsync(f.fileno())
    try: os.replace(tmp, target)
    finally: tmp.unlink(missing_ok=True)


def binding_read(path, expected):
    p = regular(path); need(valid_sha(expected) and p.stat().st_size <= MAX_JSON)
    raw = p.read_bytes(); need(digest(raw) == expected); b = read_json(raw)
    need(b.get("kernel") == KERNEL and type(b.get("kernel_version")) is int and b["kernel_version"] > 0)
    sources = b.get("source_sha256")
    need(type(sources) is dict and set(sources) == {*STATIC_SOURCE_SHA, HARD_SOURCE})
    need(all(sources[k] == v for k, v in STATIC_SOURCE_SHA.items()) and valid_sha(sources[HARD_SOURCE]))
    need(sources[HARD_SOURCE] != "0" * 64 and b.get("prepared_sha256") == PREPARED_SHA and valid_sha(b.get("wrapper_sha256")))
    need(b.get("phase") == "run" and b.get("signed_by") == "PM" and b.get("gpu_jobs_launched") == 1)
    need(b.get("no_run") is False and b.get("one_explicit_run") is True and b.get("audit_used") is False and b.get("paid") is False)
    need(b.get("server_source_and_private_inputs_verified") is True and b.get("server_timeout_requested_seconds") == 28800)
    need(b.get("dataset") == {"id": 13592235, "private": True, "version": 1, "status": "ready"})
    return b


def reference(binding): return binding["kernel"] + "/" + str(binding["kernel_version"])


def output_request(request_type, binding, token=None):
    request = request_type(); request.user_name, request.kernel_slug = binding["kernel"].split("/")
    request.version_label = "v" + str(binding["kernel_version"]); request.page_size = 20
    if token: request.page_token = token
    return request


@contextlib.contextmanager
def silent():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()): yield


class OfficialSDK:
    """Read-only official SDK2.2.5. Signed URLs remain opaque in memory."""
    def __init__(self):
        import importlib.metadata
        need(importlib.metadata.version("kaggle") == "2.2.5")
        with silent():
            from kaggle.api.kaggle_api_extended import KaggleApi
            self.api = KaggleApi(); self.api.authenticate()

    def status(self, binding):
        with silent(): result = self.api.kernels_status(reference(binding))
        return result.status.name

    def list_outputs(self, binding):
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        result, seen, token = {}, set(), None
        while True:
            request = output_request(ApiListKernelSessionOutputRequest, binding, token)
            with silent(), self.api.build_kaggle_client() as k:
                response = k.kernels.kernels_api_client.list_kernel_session_output(request)
            for item in response.files or []:
                name = remote_safe(item.file_name); need(name not in result); result[name] = item
            token = response.next_page_token
            if not token: break
            need(token not in seen and len(seen) < 100); seen.add(token)
        return result  # response.log is intentionally never accessed.

    def download_bytes(self, opaque, limit):
        import requests
        with silent(), requests.get(opaque.url, stream=True, timeout=60) as response:
            response.raise_for_status(); declared = response.headers.get("Content-Length")
            if declared is not None: need(0 <= int(declared) <= limit)
            result = bytearray()
            for block in response.iter_content(16384):
                need(len(result) + len(block) <= limit); result.extend(block)
        return bytes(result)


def finite(v, positive=False):
    need(type(v) in (int, float) and math.isfinite(v) and (v > 0 if positive else v >= 0)); return float(v)


def close(a, b): need(math.isclose(finite(a), finite(b), rel_tol=1e-8, abs_tol=1e-7))


def identity(binding):
    return {"trainer_sha256": binding["source_sha256"][HARD_SOURCE], "core_sha256": STATIC_SOURCE_SHA["gpu_colbert_core.py"],
            "preparer_sha256": STATIC_SOURCE_SHA["prepare_colbert_train_v1.py"],
            "base_sha256": STATIC_SOURCE_SHA["gpu_colbert_train_v1.py"], "data_plan_sha256": DATA_PLAN_SHA, "plan_sha256": PLAN_SHA,
            "prepared_sha256": binding["prepared_sha256"], "order_sha256": ORDER_SHA,
            "attention_backend": "fixed_math_only_SDPA_before_fresh_profile_and_training"}


def check_identity(value, binding):
    need(all(value.get(k) == v for k, v in identity(binding).items()))


def check_flags(value):
    need(value.get("audit_used") is False and value.get("old_scores_used") is False and value.get("selection_biased_dev") is True)


def metrics(value, queries):
    need(type(value) is dict and set(value) == {"queries", "recall_at_1", "recall_at_10", "recall_at_200"})
    need(type(value["queries"]) is int and value["queries"] == queries)
    r = [finite(value["recall_at_" + str(k)]) for k in (1, 10, 200)]
    need(0 <= r[0] <= r[1] <= r[2] <= 1)
    for v in r: need(abs(v * queries - round(v * queries)) < 1e-6)


def phase_stats(value, scheduled):
    need(type(value) is dict)
    need(all(type(value.get(k)) is int and value[k] >= 0 for k in ('attempted','applied','skipped','scheduled')))
    need(value['attempted'] == value['scheduled'] == scheduled and value['applied'] > 0)
    need(value['applied'] + value['skipped'] == scheduled and value['skipped'] / scheduled <= .25)


def phase_history(value, scheduled, phase):
    phase_stats(value, scheduled); need(value.get('phase') == phase)
    records = value['history']; need(type(records) is list and [r['attempted'] for r in records] == [3,6]+list(range(100,scheduled+1,100)))
    previous_applied = previous_skipped = 0
    for r in records:
        need(type(r['applied']) is type(r['skipped']) is int and r['applied'] >= previous_applied and r['skipped'] >= previous_skipped)
        need(r['applied'] + r['skipped'] == r['attempted']); finite(r['mean_finite_train_loss']); finite(r['elapsed_seconds'])
        previous_applied, previous_skipped = r['applied'], r['skipped']
    need((previous_applied,previous_skipped) == (value['applied'],value['skipped']))


def profiling(value):
    need(value['profiling_attempts']==6 and 'first_three_step_seconds' not in value)
    cold,steady,all_steps=(value[k] for k in ('cold_startup_step_seconds','steady_step_seconds','first_six_step_seconds'))
    need(type(cold) is type(steady) is type(all_steps) is list and len(cold)==len(steady)==3 and all_steps==cold+steady)
    for v in all_steps:finite(v,True)
    for k in ('cold_applied_updates','cold_skipped_updates','steady_applied_updates','steady_skipped_updates'):
        need(type(value[k]) is int and 0<=value[k]<=3)
    need(value['cold_applied_updates']+value['cold_skipped_updates']==3 and value['steady_applied_updates']+value['steady_skipped_updates']==3)
    need(value['steady_applied_updates']>=1)
    return cold,steady,all_steps


def initial_profile(value, step_times):
    ranks=value['training_profile_ranks']
    need(type(ranks) is list and len(ranks)==2 and sorted(r['rank'] for r in ranks)==[0,1])
    need(len({(r['applied'],r['skipped']) for r in ranks})==1)
    for r in ranks:
        need(type(r['applied']) is type(r['skipped']) is int and r['applied']>0 and r['skipped']>=0 and r['applied']+r['skipped']==6)
        for stem in ('cold_applied','cold_skipped','steady_applied','steady_skipped'):
            need(r[stem]==value[stem+'_updates'])
        need(r['applied']==r['cold_applied']+r['steady_applied'] and r['skipped']==r['cold_skipped']+r['steady_skipped'])
        finite(r['step_seconds'],True)
    close(step_times[-1],max(r['step_seconds'] for r in ranks))


def bootstrap(value, binding):
    need(value.get("version") == 1 and value.get("source_sha256") == binding["source_sha256"])
    need(value.get("prepared_sha256") == binding["prepared_sha256"] and value.get("public_metadata_sha256") == PUBLIC_SHA)
    need(value.get("data_plan_sha256") == DATA_PLAN_SHA and value.get("science_plan_sha256") == PLAN_SHA)
    need(valid_sha(value.get("archive_sha256")) and value.get("world_size") == 2 and value.get("quality_evaluated_by_bootstrap") is False)
    need((value.get("child_max_seconds"), value.get("outer_max_seconds"), value.get("setup_max_seconds"), value.get("shutdown_reserve_seconds")) == (28200, 28800, 570, 30))
    need(finite(value.get("setup_seconds")) <= 570)
    names = {"config.json", "artifact.metadata", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "model.safetensors"}
    need(type(value.get("assets")) is dict and set(value["assets"]) == names)
    for rec in value["assets"].values(): export_record(rec)
    need(all(value["assets"][name] == rec for name, rec in SMALL_ASSETS.items()))
    need(value["assets"]["model.safetensors"] == {"sha256": "3f58890b1dfdfec066ef12ba431fa9d56992da9e30a53489242c4156e37e9017", "size": 438349816})
    need(value.get("dataset") == {"ref": "pure30101/data304-colbert-train-inputs-20261123", "id": 13592235,
                                  "version": 1, "privacy_and_remote_content_checked_by_bootstrap": False})


def export_record(rec):
    need(type(rec) is dict and set(rec) == {"sha256", "size"} and valid_sha(rec["sha256"]))
    need(type(rec["size"]) is int and rec["size"] > 0)


def validate_complete(objects, binding, entries):
    need(REQUIRED.issubset(objects) and not ({BOOT_NAMES[1],PREFIX+'refusal.json',PREFIX+'interrupted.json'} & objects.keys()))
    bootstrap(objects[BOOT_NAMES[0]],binding)
    for name in JSON_NAMES[:8]:
        value=objects[PREFIX+name];check_identity(value,binding);check_flags(value);need(value.get('version')==1)
    attempt,warmup,resource,mining,hard,selection,decision,completion=(objects[PREFIX+n] for n in JSON_NAMES[:8])
    need(attempt.get('quality_evaluated') is False and attempt.get('dev_opened') is False and attempt.get('test_opened') is False)
    split=attempt['split'];need(split['train_queries']==14400 and split['validation_queries']==1600 and split['product_disjoint'] is True)
    for k in ('train_products','validation_products'):need(type(split[k]) is int and split[k]>0)
    need(split['validation_products']==math.ceil(.1*(split['train_products']+split['validation_products'])))
    phase_history(warmup,1800,'warmup');phase_history(hard,7200,'hard')
    need(warmup['completed'] is True and warmup['base_source_unchanged'] is True)
    need(warmup['warmup_arithmetic']=='pinned_base43f_training_arithmetic_timing_gate_at6')
    need(hard['epochs']==2 and hard['hard_initial_scale']==4096 and hard['completed'] is True)
    epochs=hard['epoch_stats'];need(type(epochs) is list and [e['checkpoint'] for e in epochs]==['hard1','hard2'])
    for e in epochs:
        need(e['attempted']==3600 and type(e['applied']) is type(e['skipped']) is int and min(e['applied'],e['skipped'])>=0)
        need(e['applied']+e['skipped']==3600)
    need(sum(e['applied'] for e in epochs)==hard['applied'] and sum(e['skipped'] for e in epochs)==hard['skipped'])
    train=selection['train'];need(type(train) is dict and set(train)=={'warmup','hard'} and completion['train']==train)
    for name,total,history in (('warmup',1800,warmup),('hard',7200,hard)):
        phase_stats(train[name],total);need(all(train[name][k]==history[k] for k in ('attempted','applied','skipped','scheduled')))
    wg=warmup['resource'];need(wg['kind']=='warmup_resource_gate_v2' and wg['feasible'] is True and wg['quality_evaluated'] is False and wg['phasecap_seconds']==3600)
    need(wg['factor']==1.5 and wg['reserve_seconds']==120 and wg['remaining_warmup_attempts']==1794)
    warm_cold,warm_steps,warm_all=profiling(wg);initial_profile(wg,warm_steps)
    need(profiling(warmup)==(warm_cold,warm_steps,warm_all))
    need(finite(wg['remaining_seconds'],True)<=3600)
    close(wg['projected_remaining_seconds'],1.5*1794*max(warm_steps)+120)
    need(wg['projected_remaining_seconds']<=wg['remaining_seconds'])
    need(resource['kind']=='hard_full_resource_gate_v2' and resource['feasible'] is True and resource['quality_evaluated'] is False and resource['initial_attempts_retained'] is True and resource['EXTRAPOLATED'] is True)
    need(resource['factor']==1.5 and resource['reserve_seconds']==1800 and finite(resource['remaining_seconds'],True)<=28200)
    need(resource['remaining_hard_attempts']==7194 and resource['remaining_mining_queries']==14376 and resource['quality_query_count']==26658 and resource['review_query_count']==41034)
    cold,steps,all_steps=profiling(resource);initial_profile(resource,steps)
    need(profiling(hard)==(cold,steps,all_steps))
    for phase,gate in ((warmup,wg),(hard,resource)):
        for stem in ('cold_applied','cold_skipped','steady_applied','steady_skipped'):
            need(phase[stem+'_updates']==gate[stem+'_updates'])
        early=phase['history'][:2]
        need(early[0]['applied']==gate['cold_applied_updates'] and early[0]['skipped']==gate['cold_skipped_updates'])
        need(early[1]['applied']-early[0]['applied']==gate['steady_applied_updates'] and early[1]['skipped']-early[0]['skipped']==gate['steady_skipped_updates'])
    for name,phase in (('warmup',warmup),('hard',hard)):
        need(profiling(train[name])==profiling(phase))
        for stem in ('cold_applied','cold_skipped','steady_applied','steady_skipped'):
            need(train[name][stem+'_updates']==phase[stem+'_updates'])
    rates=resource['rates'];need(set(rates)==set(PARENT_RATES))
    for k,v in rates.items():need(finite(v,True)<=PARENT_RATES[k]*(1+1e-12))
    parts={'remaining_hard_training':7194*max(steps),'remaining_mining':14376/rates['queries'],
           'review_encoding':41034*5/rates['reviews'],'quality_search':26658/rates['queries'],'catalog_encoding':150000/rates['documents']}
    need(set(resource['parts_seconds'])==set(parts))
    for k,v in parts.items():close(resource['parts_seconds'][k],v)
    close(resource['projected_remaining_seconds'],1.5*sum(parts.values())+1800)
    need(resource['projected_remaining_seconds']<=resource['remaining_seconds'])
    measurement=resource['measurement'];need(measurement['parent_rates']==PARENT_RATES and measurement['used_rates']==rates)
    need(measurement['profile_fit_train_queries']==32 and measurement['internal_validation_profiled'] is False and measurement['future_io_and_export_not_directly_measured'] is True)
    ranks=measurement['ranks'];need(type(ranks) is list and len(ranks)==2 and sorted(r['rank'] for r in ranks)==[0,1])
    for r in ranks:
        need(r['documents']==25000 and r['queries']==16 and r['reviews']==80)
        need(type(r['device_name']) is str and 'T4' in r['device_name'])
        need(r['true_full_catalog'] is True and valid_sha(r['native_score_digest']))
        finite(r['document_encode_seconds'],True);finite(r['review_encode_seconds'],True);need(len(r['cycle_seconds'])==3)
        for v in r['cycle_seconds']:finite(v,True)
    fresh={'documents':50000/max(r['document_encode_seconds'] for r in ranks),'reviews':160/max(r['review_encode_seconds'] for r in ranks),
           'queries':min(32/max(r['cycle_seconds'][i] for r in ranks) for i in range(3))}
    for k,v in fresh.items():close(measurement['fresh_rates'][k],v);close(rates[k],min(v,PARENT_RATES[k]))
    warm_hash=resource['warm_state_sha256'];need(valid_sha(warm_hash) and measurement['warm_state_sha256']==warm_hash)
    need(mining['rounds']==1 and mining['encoder']=='warmup' and mining['warm_state_sha256']==warm_hash and mining['pool_size']==64)
    need(mining['profile_queries']==24 and mining['remaining_queries']==14376 and mining['total_queries']==14400 and mining['completed'] is True)
    need(mining['profile_pools_unchanged'] is True and mining['optimizer_scaler_rng_restored'] is True)
    need(mining['own_gold_excluded'] is True and all(mining[k] is False for k in ('internal_validation_mined','dev_mined','test_mined')) and valid_sha(mining['pool_sha256']))
    history=selection['history'];need(type(history) is list and [r['checkpoint'] for r in history]==['warmup','hard1','hard2'])
    for r in history:
        metrics({k:v for k,v in r.items() if k not in ('checkpoint','state_sha256')},1600);need(valid_sha(r['state_sha256']))
    need(history[0]['state_sha256']==warm_hash and selection['full_catalog_encoded'] is True)
    chosen=max(range(3),key=lambda i:history[i]['recall_at_10']);selected=history[chosen]['checkpoint']
    need(selection['selected_checkpoint']==decision['selected_checkpoint']==completion['selected_checkpoint']==selected)
    metrics(decision['dev'],2000);accepted=decision['dev']['recall_at_10']>.7465
    need(type(decision['accepted']) is bool and decision['accepted'] is accepted and decision['baseline_recall_at_10']==.7465 and decision['dev_passes']==1 and decision['test_opened'] is False)
    need(completion['accepted'] is accepted and completion['dev']==decision['dev'] and completion['test_opened'] is accepted and completion['test_encoded_passes']==int(accepted))
    need(completion['quality_complete'] is True and completion['csv_created'] is False and completion['public_submission'] is False and finite(completion['elapsed_seconds'],True)<=28200)
    exports=completion['exports'];expected={'selected_encoder.pt','dev_top200.npy'}|({'test_top10.npy'} if accepted else set())
    need(type(exports) is dict and set(exports)==expected)
    for name,rec in exports.items():export_record(rec);need(PREFIX+name in entries)
    for name,body in (('dev_top200.npy',2000*200*4),('test_top10.npy',19858*10*4)):
        if name in exports:need(body+10<=exports[name]['size']<=body+65548)
    need(350000000<=exports['selected_encoder.pt']['size']<=600000000)
    need(not ({PREFIX+'catalog_vectors.npy',PREFIX+'catalog_mask.npy'} & entries.keys()))
    if not accepted:need(PREFIX+'test_top10.npy' not in entries)
    return {'accepted':accepted,'selected_checkpoint':selected,'dev_recall_at_10':decision['dev']['recall_at_10'],'exports':exports}


def validate_indices(raw, rows, columns):
    need(type(raw) is bytes and len(raw) <= MAX_NPY and raw[:6] == b"\x93NUMPY")
    version = tuple(raw[6:8]); need(version in ((1, 0), (2, 0), (3, 0)))
    length_size = 2 if version == (1, 0) else 4
    need(len(raw) >= 8 + length_size)
    length = int.from_bytes(raw[8:8 + length_size], "little"); need(0 < length <= 65536)
    start = 8 + length_size + length; need(start <= len(raw))
    header = ast.literal_eval(raw[8 + length_size:start].decode("utf8" if version == (3, 0) else "latin1"))
    need(type(header) is dict and set(header) == {"descr", "fortran_order", "shape"})
    shape = header["shape"]
    need(type(shape) is tuple and len(shape) == 2 and all(type(dimension) is int for dimension in shape))
    need(header["descr"] == "<i4" and header["fortran_order"] is False and shape == (rows, columns))
    need(len(raw) == start + rows * columns * 4)
    for row in struct.iter_unpack("<" + str(columns) + "i", raw[start:]): need(min(row) >= 0 and max(row) < 50000 and len(set(row)) == columns)
    return {"dtype": "int32", "shape": [rows, columns], "catalog_indices_valid": True, "distinct_per_row": True}


def collection_identity(output, binding, binding_sha):
    output.mkdir(parents=True, exist_ok=True)
    value = {"version": 1, "kind": "exact_colbert_hard_collection", "binding_sha256": binding_sha,
             "kernel": reference(binding), "collector_sha256": sha(__file__)}
    publish(output, "collection_identity.json", encoded(value)); return value


def diagnostic(value, bootstrap_error=False):
    need(type(value.get("error_code")) is int and 0 < value["error_code"] < 256)
    need(type(value.get("stage")) is int and 0 <= value["stage"] <= 64)
    t = value.get("error_type"); need(type(t) is str and len(t) <= 80 and t.isidentifier())
    if not bootstrap_error: finite(value["elapsed_seconds"])
    if "frames" in value:
        need(type(value["frames"]) is list and len(value["frames"]) <= 128)
        for frame in value["frames"]:
            need(set(frame) == {"file", "line", "function"})
            need(type(frame["line"]) is int and frame["line"] > 0)
            need(type(frame["file"]) is str and "/" not in frame["file"] and "\\" not in frame["file"])
            need(type(frame["function"]) is str and len(frame["function"]) <= 200)


def collect_bound(binding, binding_sha, output, backend, status=None, guard=None):
    def tick():
        if guard is not None: guard()
    tick()
    ident = collection_identity(output, binding, binding_sha)
    status = backend.status(binding) if status is None else status
    tick()
    need(status in TERMINAL | ACTIVE)
    if status not in TERMINAL: return {"terminal": False, "status": status, "kernel_version": binding["kernel_version"]}
    tick(); entries = backend.list_outputs(binding); tick()
    for name in entries: remote_safe(name)
    prior = None
    if (output / "collection_receipt.json").exists():
        prior = read_json(regular(output / "collection_receipt.json").read_bytes())
        need(all(prior.get(k) == v for k, v in ident.items()))
        need(prior.get("remote_status") == status and type(prior.get("files")) is dict)
        need(set(prior["files"]).issubset(ALLOWED_JSON | {PREFIX + "dev_top200.npy", PREFIX + "test_top10.npy"}))
        for name, rec in prior["files"].items():
            export_record(rec)
            local = local_path(output, name)
            if local.exists(): need(file_record(regular(local).read_bytes()) == rec)
    raw_files, objects = {}, {}
    for name in sorted(ALLOWED_JSON & entries.keys()):
        tick()
        target = local_path(output, name)
        raw = regular(target).read_bytes() if target.exists() and prior is not None else backend.download_bytes(entries[name], MAX_JSON)
        tick()
        if prior is not None: need(name in prior["files"] and file_record(raw) == prior["files"][name])
        objects[name] = read_json(raw); raw_files[name] = raw
    if status == "COMPLETE":
        result = validate_complete(objects, binding, entries)
        classification = "accepted" if result["accepted"] else "completed_negative"
        needed_indices = [("dev_top200.npy", 2000, 200)] + ([("test_top10.npy", 19858, 10)] if result["accepted"] else [])
        for basename, rows, columns in needed_indices:
            tick()
            name = PREFIX + basename; expected = result["exports"][basename]
            target = local_path(output, name)
            raw = regular(target).read_bytes() if target.exists() and prior is not None else backend.download_bytes(entries[name], MAX_NPY)
            tick()
            need(file_record(raw) == expected)
            result[("dev" if basename.startswith("dev") else "test") + "_indices_validation"] = validate_indices(raw, rows, columns); raw_files[name] = raw
    else:
        # ERROR never becomes completed_negative, even if partial quality exists.
        result = {"accepted": None, "selected_checkpoint": None, "exports": {}, "quality_outcome_claimed": False}
        classification = "terminal_error_diagnostics"
        if BOOT_NAMES[0] in objects: bootstrap(objects[BOOT_NAMES[0]], binding)
        for name in (BOOT_NAMES[1], PREFIX + "refusal.json", PREFIX + "interrupted.json"):
            if name in objects:
                diagnostic(objects[name], bootstrap_error=name == BOOT_NAMES[1])
                if any(k in objects[name] for k in IDENTITY_KEYS): check_identity(objects[name], binding)
        for name in (PREFIX + n for n in JSON_NAMES[:8]):
            if name in objects: check_identity(objects[name], binding)
        need(bool(objects), 3)
    for name, raw in raw_files.items(): tick(); publish(output, name, raw)
    proof = {**ident, "remote_status": status, "classification": classification, **result,
             "files": {n: file_record(raw) for n, raw in raw_files.items()}, "sdk_version": "2.2.5",
             "raw_logs_downloaded": False, "large_exports_downloaded": False, "csv_created": False, "public_submission": False}
    tick(); publish(output, "collection_receipt.json", encoded(proof)); tick()
    return {"terminal": True, "status": status, "classification": classification, "accepted": result["accepted"],
            "selected_checkpoint": result["selected_checkpoint"], "receipt_sha256": digest(encoded(proof)), "kernel_version": binding["kernel_version"],
            **({"dev_recall_at_10": result["dev_recall_at_10"]} if "dev_recall_at_10" in result else {})}


def collect(binding_path, expected, output, backend=None):
    binding = binding_read(binding_path, expected); output = output_path(output)
    backend = backend if backend is not None else OfficialSDK()
    return collect_bound(binding, expected, output, backend)


def watch_checkpoint(output, ident, clock):
    """Same durable identity/deadline check in parent and read-only worker."""
    checkpoint = output / "watch_checkpoint.json"
    if checkpoint.exists():
        state = read_json(regular(checkpoint).read_bytes())
        need(all(state.get(k) == v for k, v in ident.items()))
        close(state["deadline_unix"] - state["started_unix"], WATCH_CAP)
        need(type(state["polls"]) is int and state["polls"] >= 0)
        need(state.get("poll_seconds") == POLL_SECONDS)
    else:
        now = clock.time(); state = {**ident, "started_unix": now, "deadline_unix": now + WATCH_CAP, "poll_seconds": POLL_SECONDS, "polls": 0}
        publish(output, "watch_checkpoint.json", encoded(state))
    need(clock.time() >= finite(state["started_unix"]))
    if "last_unix" in state: need(clock.time() >= finite(state["last_unix"]))
    finite(state["deadline_unix"], True)
    return state


def watch(binding_path, expected, output, backend=None, clock=None):
    binding = binding_read(binding_path, expected); output = output_path(output)
    ident = collection_identity(output, binding, expected)
    clock = clock if clock is not None else time
    state = watch_checkpoint(output, ident, clock)
    monotonic = getattr(clock, "monotonic", clock.time); local_deadline = monotonic() + min(WATCH_CAP, max(0., state["deadline_unix"] - clock.time()))
    observed = finite(clock.time())
    def progress(check_budget=True):
        nonlocal observed
        now = finite(clock.time())
        need(now >= state['started_unix'] and now >= observed and now >= state.get('last_unix', state['started_unix']))
        observed = now
        if check_budget: need(now < state['deadline_unix'] and monotonic() < local_deadline, 4)
        return now
    # Checkpoint is durable before SDK/auth can perform any network operation.
    if progress(False) >= state["deadline_unix"]:
        state.update(last_unix=clock.time(), watch_timed_out=True); replace_json(output, "watch_checkpoint.json", state)
        return {"terminal": False, "watch_timed_out": True, "kernel_version": binding["kernel_version"]}
    backend = backend if backend is not None else OfficialSDK()
    if (output / "collection_receipt.json").exists():
        result = collect_bound(binding, expected, output, backend, guard=progress)
        state.update(last_unix=progress()); replace_json(output, 'watch_checkpoint.json', state)
        return result
    while True:
        now = progress(False)
        if now >= state["deadline_unix"] or monotonic() >= local_deadline:
            state.update(last_unix=now, watch_timed_out=True); replace_json(output, "watch_checkpoint.json", state)
            return {"terminal": False, "watch_timed_out": True, "kernel_version": binding["kernel_version"]}
        try: status = backend.status(binding); now = progress()
        except Exception as e:
            if not transient(e): raise
            now = progress()
            state.update(last_unix=now, last_error_type=type(e).__name__, polls=state["polls"] + 1)
            replace_json(output, "watch_checkpoint.json", state)
            print(json.dumps({"kernel_version": binding["kernel_version"], "transient_error": True, "poll": state["polls"]}), flush=True)
            clock.sleep(min(POLL_SECONDS, max(0., state["deadline_unix"] - clock.time()))); continue
        need(status in TERMINAL | ACTIVE)
        state.update(last_unix=now, last_status=status, polls=state["polls"] + 1); replace_json(output, "watch_checkpoint.json", state)
        print(json.dumps({"kernel_version": binding["kernel_version"], "status": status, "poll": state["polls"]}), flush=True)
        if status in TERMINAL:
            try:
                progress(); result = collect_bound(binding, expected, output, backend, status=status, guard=progress)
                state.update(last_unix=progress()); replace_json(output, 'watch_checkpoint.json', state)
                return result
            except Exception as e:
                if not transient(e): raise
                state.update(last_unix=progress())
                state.update(last_error_type=type(e).__name__); replace_json(output, "watch_checkpoint.json", state)
        clock.sleep(min(POLL_SECONDS, max(0., state["deadline_unix"] - clock.time())))


def transient(error):
    status = getattr(getattr(error, "response", None), "status_code", None)
    if type(status) is int: return status in (408, 429) or 500 <= status < 600
    return type(error).__module__.startswith(("requests.", "urllib3.")) and type(error).__name__ in ("ConnectionError", "Timeout", "ConnectTimeout", "ReadTimeout", "ProtocolError")


def watch_cli(args, runner=None, clock=None):
    """Hard outer wall guard also covers a hung SDK/socket call on Windows.

    Only the same read-only watch worker is spawned, never a service/GPU job.
    A timeout kills that helper; its atomically published checkpoint remains
    resumable. No raw log capture, shell command or credential argument is used.
    """
    # Parent must own the durable budget before any helper/SDK/auth. A resume
    # cannot gain another full30600s allowance while the SDK hangs in worker.
    binding = binding_read(args.binding, args.expected_binding_sha); output = output_path(args.output_dir)
    ident = collection_identity(output, binding, args.expected_binding_sha)
    clock = clock if clock is not None else time
    state = watch_checkpoint(output, ident, clock)
    remaining = min(WATCH_CAP, max(0., state["deadline_unix"] - clock.time()))
    if remaining <= 0:
        state.update(last_unix=clock.time(), watch_timed_out=True); replace_json(output, "watch_checkpoint.json", state)
        return {"terminal": False, "watch_timed_out": True, "kernel_version": binding["kernel_version"], "outer_wall_limit_seconds": 0}, 4
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "watch", "--binding", args.binding,
               "--expected-binding-sha", args.expected_binding_sha, "--output-dir", args.output_dir]
    options = {"stdin": subprocess.DEVNULL, "check": False}
    if os.name == "nt": options["creationflags"] = subprocess.CREATE_NO_WINDOW
    runner = subprocess.run if runner is None else runner
    try:
        # Account for parent setup time too; do not launch when it exhausted
        # the durable deadline between validation and subprocess dispatch.
        remaining = min(remaining, max(0., state["deadline_unix"] - clock.time()))
        if remaining <= 0: return {"terminal": False, "watch_timed_out": True, "kernel_version": binding["kernel_version"], "outer_wall_limit_seconds": 0}, 4
        options["timeout"] = remaining
        completed = runner(command, env={**os.environ, "COLBERT_COLLECTOR_WATCH_WORKER": "1"}, **options)
        return {"watch_worker_exit_code": completed.returncode}, completed.returncode
    except subprocess.TimeoutExpired:
        state = watch_checkpoint(output, ident, clock)
        state.update(last_unix=clock.time(), watch_timed_out=True); replace_json(output, "watch_checkpoint.json", state)
        return {"terminal": False, "watch_timed_out": True, "outer_wall_limit_seconds": remaining,
                "total_watch_cap_seconds": WATCH_CAP, "kernel_version": binding["kernel_version"]}, 4


def self_test():
    """Bounded synthetic bytes/fake SDK/virtual clocks only; no service or data."""
    import copy
    from types import SimpleNamespace
    checks=0
    def check(v):
        nonlocal checks
        need(v);checks+=1
    def reject(fn):
        try:fn()
        except (Error,KeyError,ValueError,TypeError):check(True)
        else:raise AssertionError('expected synthetic rejection')
    sources={**STATIC_SOURCE_SHA,HARD_SOURCE:'9'*64}
    binding={'kernel':KERNEL,'kernel_version':11,'source_sha256':sources,'prepared_sha256':PREPARED_SHA,
             'wrapper_sha256':'b'*64,'phase':'run','signed_by':'PM','gpu_jobs_launched':1,'no_run':False,
             'one_explicit_run':True,'audit_used':False,'paid':False,'server_source_and_private_inputs_verified':True,
             'server_timeout_requested_seconds':28800,'dataset':{'id':13592235,'private':True,'version':1,'status':'ready'}}
    request=output_request(SimpleNamespace,binding,'opaque_page_token')
    check(request.version_label=='v11' and request.page_size==20 and request.page_token=='opaque_page_token')
    for name in ('../x','/x','a//b','a\\b','a:b'):reject(lambda name=name:remote_safe(name))
    def npy(rows,columns,values=None,descr='<i4',fortran=False,shape=None):
        header=repr({'descr':descr,'fortran_order':fortran,'shape':(rows,columns) if shape is None else shape}).encode()
        header+=b' '*((64-(10+len(header)+1)%64)%64)+b'\n'
        row=struct.pack('<'+str(columns)+'i',*(range(columns) if values is None else values))
        return b'\x93NUMPY\x01\x00'+len(header).to_bytes(2,'little')+header+row*rows
    test=npy(19858,10);dev=npy(2000,200)
    check(validate_indices(test,19858,10)['shape']==[19858,10]);check(validate_indices(dev,2000,200)['shape']==[2000,200])
    for raw,rows,columns in ((npy(2,10),19858,10),(npy(19858,10,values=[0]*10),19858,10),
                             (npy(19858,10,values=[-1,*range(9)]),19858,10),(npy(2000,200,values=[50000,*range(199)]),2000,200),
                             (npy(19858,10,descr='>i4'),19858,10),(npy(2000,200,fortran=True),2000,200),
                             (npy(2000,200,shape=(2000.0,200)),2000,200),(npy(2000,200,shape=[2000,200]),2000,200),
                             (npy(19858,10,shape=(19858,10.0)),19858,10),(dev+b'extra',2000,200),(test[:-1],19858,10)):
        reject(lambda raw=raw,rows=rows,columns=columns:validate_indices(raw,rows,columns))
    ident=identity(binding);flags={'audit_used':False,'old_scores_used':False,'selection_biased_dev':True}
    common={'version':1,**ident,**flags};rates=PARENT_RATES.copy();warm_hash='a'*64
    def stats(total):return {'attempted':total,'applied':total-1,'skipped':1,'scheduled':total}
    def history(total):return [{'attempted':n,'applied':n-1,'skipped':1,'mean_finite_train_loss':.2,'elapsed_seconds':n} for n in [3,6]+list(range(100,total+1,100))]
    def metric(n,r10):return {'queries':n,'recall_at_1':.25,'recall_at_10':r10,'recall_at_200':.9}
    steps=[.1,.2,.15];cold=[2.5,.5,.4]
    timing={'profiling_attempts':6,'cold_startup_step_seconds':cold,'steady_step_seconds':steps,'first_six_step_seconds':cold+steps,
            'cold_applied_updates':2,'cold_skipped_updates':1,'steady_applied_updates':3,'steady_skipped_updates':0}
    profile=[{'rank':rank,'applied':5,'skipped':1,'step_seconds':steps[-1],'cold_applied':2,'cold_skipped':1,'steady_applied':3,'steady_skipped':0} for rank in (0,1)]
    warm_resource={**timing,'kind':'warmup_resource_gate_v2','feasible':True,'quality_evaluated':False,'phasecap_seconds':3600,'factor':1.5,'reserve_seconds':120,
                   'remaining_warmup_attempts':1794,'remaining_seconds':3500,
                   'projected_remaining_seconds':1.5*1794*max(steps)+120,'training_profile_ranks':profile}
    parts={'remaining_hard_training':7194*max(steps),'remaining_mining':14376/rates['queries'],
           'review_encoding':41034*5/rates['reviews'],'quality_search':26658/rates['queries'],'catalog_encoding':150000/rates['documents']}
    ranks=[{'rank':rank,'documents':25000,'queries':16,'reviews':80,'device_name':'Tesla T4','device_total_bytes':15636037632,
            'true_full_catalog':True,'native_score_digest':'e'*64,
            'document_encode_seconds':50000/rates['documents'],'review_encode_seconds':160/rates['reviews'],
            'cycle_seconds':[32/rates['queries']]*3} for rank in (0,1)]
    measurement={'parent_rates':rates.copy(),'fresh_rates':rates.copy(),'used_rates':rates.copy(),'ranks':ranks,'warm_state_sha256':warm_hash,
                 'profile_fit_train_queries':32,'internal_validation_profiled':False,'future_io_and_export_not_directly_measured':True}
    train={'warmup':{**stats(1800),**timing},'hard':{**stats(7200),**timing}}
    exports={'selected_encoder.pt':{'sha256':'3'*64,'size':438400000},'dev_top200.npy':file_record(dev)}
    boot={'version':1,'source_sha256':sources,'prepared_sha256':PREPARED_SHA,'public_metadata_sha256':PUBLIC_SHA,
          'data_plan_sha256':DATA_PLAN_SHA,'science_plan_sha256':PLAN_SHA,'archive_sha256':'c'*64,'world_size':2,
          'quality_evaluated_by_bootstrap':False,'child_max_seconds':28200,'outer_max_seconds':28800,'setup_max_seconds':570,
          'shutdown_reserve_seconds':30,'setup_seconds':50,'assets':copy.deepcopy(SMALL_ASSETS),
          'dataset':{'ref':'pure30101/data304-colbert-train-inputs-20261123','id':13592235,'version':1,'privacy_and_remote_content_checked_by_bootstrap':False}}
    boot['assets']['model.safetensors']={'sha256':'3f58890b1dfdfec066ef12ba431fa9d56992da9e30a53489242c4156e37e9017','size':438349816}
    objects={BOOT_NAMES[0]:boot,
             PREFIX+'attempt.json':{**common,'split':{'train_queries':14400,'validation_queries':1600,'train_products':14400,'validation_products':1600,'product_disjoint':True},'quality_evaluated':False,'dev_opened':False,'test_opened':False},
             PREFIX+'warmup_history.json':{**common,**timing,**stats(1800),'phase':'warmup','history':history(1800),'resource':warm_resource,'completed':True,'base_source_unchanged':True,'warmup_arithmetic':'pinned_base43f_training_arithmetic_timing_gate_at6'},
             PREFIX+'resource.json':{**common,**timing,'kind':'hard_full_resource_gate_v2','feasible':True,'quality_evaluated':False,'initial_attempts_retained':True,'EXTRAPOLATED':True,
                                     'factor':1.5,'reserve_seconds':1800,'remaining_seconds':27000,'remaining_hard_attempts':7194,
                                     'remaining_mining_queries':14376,'quality_query_count':26658,'review_query_count':41034,
                                     'rates':rates,'parts_seconds':parts,'projected_remaining_seconds':1.5*sum(parts.values())+1800,
                                     'measurement':measurement,'warm_state_sha256':warm_hash,'training_profile_ranks':profile},
             PREFIX+'mining.json':{**common,'rounds':1,'encoder':'warmup','warm_state_sha256':warm_hash,'pool_size':64,'profile_queries':24,
                                   'remaining_queries':14376,'total_queries':14400,'completed':True,'own_gold_excluded':True,
                                   'internal_validation_mined':False,'dev_mined':False,'test_mined':False,'pool_sha256':'d'*64,
                                   'profile_pools_unchanged':True,'optimizer_scaler_rng_restored':True},
             PREFIX+'train_history.json':{**common,**timing,**stats(7200),'phase':'hard','history':history(7200),'epochs':2,'hard_initial_scale':4096,'completed':True,
                                          'epoch_stats':[{'checkpoint':'hard1','attempted':3600,'applied':3599,'skipped':1},{'checkpoint':'hard2','attempted':3600,'applied':3600,'skipped':0}]},
             PREFIX+'selection.json':{**common,'history':[{'checkpoint':c,**metric(1600,r),'state_sha256':h} for c,r,h in (('warmup',.5,warm_hash),('hard1',.6,'b'*64),('hard2',.6,'c'*64))],
                                      'selected_checkpoint':'hard1','full_catalog_encoded':True,'train':train,'criterion':'earliest strict maximum internal FIT Recall@10'},
             PREFIX+'dev_decision.json':{**common,'selected_checkpoint':'hard1','dev':metric(2000,.7465),'accepted':False,'baseline_recall_at_10':.7465,'dev_passes':1,'test_opened':False},
             PREFIX+'completion.json':{**common,'selected_checkpoint':'hard1','dev':metric(2000,.7465),'accepted':False,'train':train,'test_opened':False,
                                       'test_encoded_passes':0,'quality_complete':True,'csv_created':False,'public_submission':False,'elapsed_seconds':20000,'exports':exports}}
    entries={name:name for name in objects};entries.update({PREFIX+n:PREFIX+n for n in exports})
    check(validate_complete(objects,binding,entries)['selected_checkpoint']=='hard1')
    for missing in REQUIRED:
        wrong=copy.deepcopy(objects);del wrong[missing];reject(lambda wrong=wrong:validate_complete(wrong,binding,entries))
    mutations=[('completion.json','accepted',True),('completion.json','test_encoded_passes',1),('dev_decision.json','dev_passes',2),
               ('selection.json','selected_checkpoint','hard2'),('attempt.json','dev_opened',True),('resource.json','feasible',False),
               ('resource.json','projected_remaining_seconds',1),('resource.json','warm_state_sha256','0'*64),('completion.json','trainer_sha256','0'*64),
               ('completion.json','data_plan_sha256',PLAN_SHA),('completion.json','plan_sha256',DATA_PLAN_SHA),('completion.json','csv_created',True),
               ('selection.json','old_scores_used',True),('mining.json','profile_queries',13),('mining.json','remaining_queries',14400),
               ('mining.json','dev_mined',True),('mining.json','rounds',2),('mining.json','warm_state_sha256','0'*64),
               ('train_history.json','hard_initial_scale',65536),('train_history.json','epochs',3),('train_history.json','completed',False),
               ('warmup_history.json','completed',False),('warmup_history.json','base_source_unchanged',False),
               ('mining.json','profile_pools_unchanged',False),('mining.json','optimizer_scaler_rng_restored',False)]
    for name,key,value in mutations:
        wrong=copy.deepcopy(objects);wrong[PREFIX+name][key]=value;reject(lambda wrong=wrong:validate_complete(wrong,binding,entries))
    # V2 gate proof must use retained scheduled steps4-6, with an optimizer
    # update in that steady window. Cold timings must not be extrapolated.
    for phase_name in ('warmup','hard'):
        for key,value in (('profiling_attempts',3),('cold_startup_step_seconds',[2.5,.5]),
                          ('steady_step_seconds',[.1,.2]),('first_six_step_seconds',cold+steps[:-1]),
                          ('steady_applied_updates',0),('cold_skipped_updates',0),('first_three_step_seconds',cold)):
            wrong=copy.deepcopy(objects)
            target=wrong[PREFIX+'warmup_history.json']['resource'] if phase_name=='warmup' else wrong[PREFIX+'resource.json']
            target[key]=value;reject(lambda wrong=wrong:validate_complete(wrong,binding,entries))
    wrong=copy.deepcopy(objects);wg=wrong[PREFIX+'warmup_history.json']['resource']
    wg['projected_remaining_seconds']=1.5*1794*max(cold)+120
    reject(lambda:validate_complete(wrong,binding,entries))
    wrong=copy.deepcopy(objects);wg=wrong[PREFIX+'warmup_history.json']['resource']
    wg['kind']='warmup_resource_gate';reject(lambda:validate_complete(wrong,binding,entries))
    for key,value in (('remaining_hard_attempts',7197),('remaining_mining_queries',14388),('review_query_count',41046),('kind','hard_full_resource_gate')):
        wrong=copy.deepcopy(objects);wrong[PREFIX+'resource.json'][key]=value
        reject(lambda wrong=wrong:validate_complete(wrong,binding,entries))
    wrong=copy.deepcopy(objects);gate=wrong[PREFIX+'resource.json']
    gate['parts_seconds']['remaining_hard_training']=7194*sorted(steps)[1]
    gate['projected_remaining_seconds']=1.5*sum(gate['parts_seconds'].values())+1800
    reject(lambda:validate_complete(wrong,binding,entries))
    for name in ('warmup_history.json','train_history.json'):
        wrong=copy.deepcopy(objects);wrong[PREFIX+name]['history']=wrong[PREFIX+name]['history'][2:]
        reject(lambda wrong=wrong:validate_complete(wrong,binding,entries))
    wrong=copy.deepcopy(objects);wrong[PREFIX+'resource.json']['training_profile_ranks'][0]['steady_applied']=2
    reject(lambda:validate_complete(wrong,binding,entries))
    wrong=copy.deepcopy(objects);wrong[PREFIX+'warmup_history.json']['steady_applied_updates']=2
    reject(lambda:validate_complete(wrong,binding,entries))
    wrong=copy.deepcopy(objects);wrong[PREFIX+'warmup_history.json']['warmup_arithmetic']='wrong'
    reject(lambda:validate_complete(wrong,binding,entries))
    wrong=copy.deepcopy(objects);wrong[PREFIX+'warmup_history.json']['resource']['projected_remaining_seconds']=1
    reject(lambda:validate_complete(wrong,binding,entries))
    wrong=copy.deepcopy(objects);wrong[PREFIX+'completion.json']['exports'].pop('dev_top200.npy')
    reject(lambda:validate_complete(wrong,binding,entries))
    wrong=copy.deepcopy(objects);wrong[PREFIX+'completion.json']['exports']['catalog_vectors.npy']={'sha256':'f'*64,'size':2304000128}
    reject(lambda:validate_complete(wrong,binding,entries))
    accepted=copy.deepcopy(objects)
    for name in ('dev_decision.json','completion.json'):accepted[PREFIX+name].update(accepted=True,dev=metric(2000,.75))
    accepted[PREFIX+'completion.json'].update(test_opened=True,test_encoded_passes=1,exports={**exports,'test_top10.npy':file_record(test)})
    accepted_entries={**entries,PREFIX+'test_top10.npy':PREFIX+'test_top10.npy'}
    check(validate_complete(accepted,binding,accepted_entries)['accepted'] is True)
    class FakeSDK:
        def __init__(self,values,status='COMPLETE'):
            self.values={n:encoded(v) for n,v in values.items()};self.entries={n:n for n in self.values}
            completion=values.get(PREFIX+'completion.json',{})
            if completion:
                self.values[PREFIX+'dev_top200.npy']=dev;self.entries[PREFIX+'dev_top200.npy']=PREFIX+'dev_top200.npy'
                self.entries[PREFIX+'selected_encoder.pt']=PREFIX+'selected_encoder.pt'
                if completion.get('accepted') is True:self.values[PREFIX+'test_top10.npy']=test;self.entries[PREFIX+'test_top10.npy']=PREFIX+'test_top10.npy'
            self.current_status=status;self.reads=[];self.refs=[]
        def status(self,b):self.refs.append(reference(b));return self.current_status
        def list_outputs(self,b):self.refs.append(reference(b));return self.entries
        def download_bytes(self,item,limit):
            need(item in ALLOWED_JSON or item in {PREFIX+'dev_top200.npy',PREFIX+'test_top10.npy'});self.reads.append(item)
            raw=self.values[item];need(len(raw)<=limit);return raw
    class Clock:
        def __init__(self):self.now=1000.;self.sleeps=[];self.on_sleep=None
        def time(self):return self.now
        def sleep(self,seconds):
            self.sleeps.append(seconds);self.now+=seconds
            if self.on_sleep:self.on_sleep()
    global ROOT
    original_root=ROOT
    try:
        with tempfile.TemporaryDirectory(prefix='colbert_hard_collector_synthetic_') as td:
            ROOT=Path(td);base=ROOT/'output/kaggle_20261123';base.mkdir(parents=True)
            bp=base/'binding.json';bp.write_bytes(encoded(binding));pin=sha(bp)
            check(binding_read(bp,pin)['kernel_version']==11)
            for key,value in (('kernel','pure30101/wrong-kernel'),('kernel_version',0),('no_run',True),('paid',True),('source_sha256',{}),
                              ('prepared_sha256','a'*64),('server_source_and_private_inputs_verified',False),('server_timeout_requested_seconds',21600),
                              ('dataset',{'id':13592235,'private':False,'version':1,'status':'ready'})):
                wrong={**binding,key:value};bad=base/('bad_'+key+'.json');bad.write_bytes(encoded(wrong));reject(lambda bad=bad:binding_read(bad,sha(bad)))
            reject(lambda:binding_read(bp,'0'*64));reject(lambda:output_path(ROOT/'outside'))
            neg=FakeSDK(objects);negative_dest=base/'negative';nr=collect(bp,pin,negative_dest,neg)
            check(nr['classification']=='completed_negative' and nr['accepted'] is False and nr['selected_checkpoint']=='hard1')
            check(PREFIX+'dev_top200.npy' in neg.reads and PREFIX+'test_top10.npy' not in neg.reads and PREFIX+'selected_encoder.pt' not in neg.reads)
            check(set(neg.refs)=={KERNEL+'/11'})
            acc=FakeSDK(accepted);dest=base/'accepted';ar=collect(bp,pin,dest,acc);check(ar['accepted'] is True)
            check(PREFIX+'test_top10.npy' in acc.reads and PREFIX+'dev_top200.npy' in acc.reads and PREFIX+'selected_encoder.pt' not in acc.reads)
            before=len(acc.reads);check(collect(bp,pin,dest,acc)==ar and len(acc.reads)==before)
            saved=(dest/(PREFIX+'attempt.json')).read_bytes();(dest/(PREFIX+'attempt.json')).write_bytes(saved+b' ')
            reject(lambda:collect(bp,pin,dest,acc));(dest/(PREFIX+'attempt.json')).write_bytes(saved)
            (dest/(PREFIX+'dev_top200.npy')).unlink();before=len(acc.reads)
            check(collect(bp,pin,dest,acc)['accepted'] is True and len(acc.reads)==before+1)
            wrong=FakeSDK(objects);wrong.values[PREFIX+'dev_top200.npy']=dev[:-1]
            reject(lambda:collect(bp,pin,base/'wrong_dev',wrong))
            wrong=FakeSDK(accepted);wrong.values[PREFIX+'test_top10.npy']=test[:-1]
            reject(lambda:collect(bp,pin,base/'wrong_test',wrong))
            diag_values={BOOT_NAMES[0]:boot,PREFIX+'attempt.json':objects[PREFIX+'attempt.json'],
                         PREFIX+'refusal.json':{**common,'error_code':5,'error_type':'Error','stage':10,'elapsed_seconds':300}}
            diag=FakeSDK(diag_values,'ERROR');dr=collect(bp,pin,base/'error',diag)
            check(dr['classification']=='terminal_error_diagnostics' and dr['accepted'] is None and not any(n.endswith('.npy') for n in diag.reads))
            pending=FakeSDK(diag_values,'RUNNING');check(collect(bp,pin,base/'pending',pending)['terminal'] is False and not pending.reads)
            clk=Clock();clk.on_sleep=lambda:setattr(pending,'current_status','ERROR')
            with silent():wr=watch(bp,pin,base/'watch',pending,clk)
            check(wr['terminal'] is True and clk.sleeps==[30])
            class TransientHTTP(Exception):response=SimpleNamespace(status_code=503)
            check(transient(TransientHTTP()));denied=TransientHTTP();denied.response=SimpleNamespace(status_code=403);check(not transient(denied))
            original_status=pending.status;calls=[]
            def flaky(b):
                calls.append(1)
                if len(calls)==1:raise TransientHTTP()
                return original_status(b)
            pending.status=flaky;clk=Clock()
            with silent():tr=watch(bp,pin,base/'transient',pending,clk)
            check(tr['terminal'] is True and clk.sleeps==[30] and len(calls)==2);pending.status=original_status
            class RollbackClock(Clock):
                def __init__(self):super().__init__();self.steady=1000.
                def monotonic(self):return self.steady
                def sleep(self,seconds):
                    self.sleeps.append(seconds);self.steady+=seconds;self.now=999.
            # The second poll must fail BEFORE another status/list/read/state
            # operation even though the monotonic clock correctly advances.
            rollback=RollbackClock();rolling=FakeSDK(diag_values,'RUNNING');rd=base/'midloop_rollback'
            with silent():reject(lambda:watch(bp,pin,rd,rolling,rollback))
            rs=read_json((rd/'watch_checkpoint.json').read_bytes())
            check(len(rolling.refs)==1 and rs['last_unix']==1000 and not rolling.reads and not (rd/'collection_receipt.json').exists())
            # A blocking status call that moves wall time backwards is checked
            # before last_unix is overwritten or terminal collection begins.
            rollback=RollbackClock();rolling=FakeSDK(diag_values,'ERROR');status_calls=[];rd=base/'status_rollback'
            def rolled_status(b):
                status_calls.append(1);rollback.now=999.;return 'ERROR'
            rolling.status=rolled_status
            with silent():reject(lambda:watch(bp,pin,rd,rolling,rollback))
            rs=read_json((rd/'watch_checkpoint.json').read_bytes())
            check(len(status_calls)==1 and not rolling.reads and not rolling.refs and rs.get('last_unix',1000)>=1000 and not (rd/'collection_receipt.json').exists())
            # The collection guard rechecks after a blocking download, before
            # JSON/index publication, so a rollback during collection fails.
            rollback=RollbackClock();rolling=FakeSDK(diag_values,'ERROR');download=rolling.download_bytes;rd=base/'download_rollback'
            def rolled_download(item,limit):
                raw=download(item,limit);rollback.now=999.;return raw
            rolling.download_bytes=rolled_download
            with silent():reject(lambda:watch(bp,pin,rd,rolling,rollback))
            check(len(rolling.reads)==1 and not (rd/'collection_receipt.json').exists() and not any((rd/n).exists() for n in ALLOWED_JSON))
            args=SimpleNamespace(binding=str(bp),expected_binding_sha=pin,output_dir=str(base/'parent_watch'))
            launches=[]
            def runner(command,**kwargs):launches.append((command,kwargs));return SimpleNamespace(returncode=0)
            pc=Clock();result,code=watch_cli(args,runner,pc)
            check(code==0 and launches[0][1]['timeout']==30600 and launches[0][0][3]=='watch')
            cp=Path(args.output_dir)/'watch_checkpoint.json';initial=read_json(cp.read_bytes())
            check(initial['collector_sha256']==sha(__file__) and initial['binding_sha256']==pin)
            pc.now=initial['deadline_unix']-10
            def hung(command,**kwargs):
                launches.append((command,kwargs));pc.now+=kwargs['timeout'];raise subprocess.TimeoutExpired('synthetic hung SDK',kwargs['timeout'])
            result,code=watch_cli(args,hung,pc);check(code==4 and launches[-1][1]['timeout']==10 and result['outer_wall_limit_seconds']==10)
            check(read_json(cp.read_bytes())['deadline_unix']==initial['deadline_unix'])
            before=len(launches);result,code=watch_cli(args,runner,pc);check(code==4 and len(launches)==before)
            pc.now=initial['started_unix']-1;reject(lambda:watch_cli(args,runner,pc));check(len(launches)==before)
            pc.now=initial['started_unix']+1
            for key,value in (('collector_sha256','0'*64),('binding_sha256','0'*64),('kernel',KERNEL+'/12'),('deadline_unix',initial['deadline_unix']+1),('last_unix',pc.now+1)):
                replace_json(Path(args.output_dir),'watch_checkpoint.json',{**initial,key:value});reject(lambda:watch_cli(args,runner,pc));check(len(launches)==before)
            other={**binding,'kernel_version':12};op=base/'other_binding.json';op.write_bytes(encoded(other));reject(lambda:collect(op,sha(op),dest,acc))
    finally:ROOT=original_root
    reject(lambda:parser().parse_args(['collect','--binding','x']))
    check(parser().parse_args(['watch','--binding','x','--expected-binding-sha','a'*64,'--output-dir','y']).command=='watch')
    return {'self_test_passed':True,'checks':checks,'actual_data_used':False,'network_used':False,'gpu_used':False}


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def parser():
    p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)
    sub.add_parser("self-test")
    for name in ("collect", "watch"):
        q = sub.add_parser(name)
        for flag in ("binding", "expected-binding-sha", "output-dir"): q.add_argument("--" + flag, required=True)
    return p


def main(argv=None):
    try:
        args = parser().parse_args(argv)
        if args.command == "self-test": result = self_test()
        elif args.command == "watch" and os.environ.get("COLBERT_COLLECTOR_WATCH_WORKER") != "1":
            result, code = watch_cli(args)
            print(json.dumps(result, sort_keys=True, allow_nan=False)); return code
        else:
            operation = collect if args.command == "collect" else watch
            result = operation(args.binding, args.expected_binding_sha, args.output_dir)
        print(json.dumps(result, sort_keys=True, allow_nan=False)); return 0
    except SystemExit as e:
        if e.code == 0: return 0
        print(json.dumps({"error_code": 2, "error_type": "SystemExit"})); return 2
    except BaseException as e:
        code = getattr(e, "code", 7); code = code if type(code) is int and 0 < code < 256 else 7
        print(json.dumps({"error_code": code, "error_type": type(e).__name__,
                          "http_status": getattr(getattr(e, "response", None), "status_code", None)})); return code


if __name__ == "__main__": sys.exit(main())
