"""Exact-version PM BGE numeric monitor. Run self-test without SDK/auth/network.

monitor requires --launch-binding PATH --binding-sha RAW_SHA --output-dir NEW.
Only documented official SDK2.2.5 status and logs-stream methods are used.
"""
from __future__ import annotations
import argparse, contextlib, hashlib, importlib.metadata, io, json, math
import multiprocessing as mp
from pathlib import Path
from collections import deque
import os, queue, sys, tempfile, time
sys.dont_write_bytecode=True
KERNEL="pure30101/data304-bge-rerank-20261123"
SDK_VERSION="2.2.5"
CHILD_SHA="a0a98747a534ea01fd71d6469d7a4acf82da2320c8e32bffb43a895989e1c886"
PLAN_SHA="409cbbd3039941dfdd038bfa94faf3b9060294bfa8ffe959830d7163a8ecb50b"
PACKAGER_SHA="6b65315ee9b8cb1b83d74486c09a2252cf9d01fbd4f2427147a8471bfeb5f7bd"
BINDING_KEYS={"version","kind","signed_by","pm_config_approved","kernel","kernel_version","child_source_path",
    "child_source_sha256","plan_sha256","wrapper_path","wrapper_sha256","packager_sha256","kernel_metadata_sha256",
    "prepared_sha256","prepared_fingerprint","declaration_sha256","created_unix"}
STATES={"QUEUED":1,"RUNNING":2,"COMPLETE":3,"ERROR":4,"CANCELLED":5,"CANCELED":5}
EVENT_FIELDS={"bootstrap_complete","child_max_seconds","gpu_count","wrapper_complete","accepted","budget_rejected",
    "estimated_seconds","remaining_seconds","epoch","new_rrf_weight","fused_r10","ce_r10","ce_r1","coverage",
    "attempted","applied","skipped","loss","gradient_norm","gradient_nonfinite","experiment_complete","selected_epoch",
    "budget_exhausted","stage","error_code","interrupted"}
META_FIELDS={"monitor_version","kernel_version","sdk_version_code","time_unix","event_index","status_code","events_total",
    "events_retained","elapsed_seconds","binding_verified","stream_eof","stream_retry","stream_failed","rejected_lines",
    "dropped_events","status_failures","status_unavailable","monitor_complete","monitor_interrupted","monitor_timeout",
    "error_code","stage","worker_kind","message_kind"}
DOC_FIELDS={"runtime":{"elapsed","cursor","attempted","applied","skipped","consecutive_skips"},
    "error":{"error_code","stage"}}
MAX_LINE=4096
MAX_CHUNK=16384


class Error(Exception):
    def __init__(self,code=7): self.code=code

def require(value,code=7):
    if not value: raise Error(code)

def finite(value):
    try: return type(value) in (int,float) and math.isfinite(value)
    except OverflowError: return False

def encoded(value): return (json.dumps(value,sort_keys=True,allow_nan=False)+"\n").encode()

def emit(value):
    allowed=EVENT_FIELDS|META_FIELDS|{"self_test_passed","checks","network_executed","auth_executed"}
    require(type(value) is dict and bool(value) and set(value)<=allowed and all(finite(v) for v in value.values()))
    sys.stdout.write(encoded(value).decode());sys.stdout.flush()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def valid_sha(value): return type(value) is str and len(value)==64 and all(c in "0123456789abcdef" for c in value)

def unique_object(pairs):
    result={}
    for key,value in pairs:
        if key in result: raise ValueError()
        result[key]=value
    return result

def read_binding(path,digest):
    path=Path(path);require(valid_sha(digest) and path.is_file() and not path.is_symlink(),2)
    require(path.stat().st_size<=65536 and sha(path)==digest)
    raw=path.read_bytes();require(hashlib.sha256(raw).hexdigest()==digest)
    value=json.loads(raw,object_pairs_hook=unique_object)
    require(type(value) is dict and set(value)==BINDING_KEYS and type(value["version"]) is int and value["version"]==1 and value["kind"]=="ce_bge"
        and value["signed_by"]=="PM" and value["pm_config_approved"] is True and value["kernel"]==KERNEL
        and type(value["kernel_version"]) is int and value["kernel_version"]>0
        and value["child_source_sha256"]==CHILD_SHA and value["plan_sha256"]==PLAN_SHA
        and value["packager_sha256"]==PACKAGER_SHA and finite(value["created_unix"]) and value["created_unix"]>0)
    for key in ("wrapper_sha256","kernel_metadata_sha256","prepared_sha256","prepared_fingerprint","declaration_sha256"):
        require(valid_sha(value[key]))
    for key in ("child_source_path","wrapper_path"): require(type(value[key]) is str and 0<len(value[key])<=4096)
    require(sha(path)==digest)
    return value,KERNEL+"/"+str(value["kernel_version"])

def parse_event(text):
    """Whole single-level JSON object only; no regex recovery of inner objects."""
    if type(text) is not str or not 0<len(text)<=MAX_LINE: return None
    try: value=json.loads(text,object_pairs_hook=unique_object)
    except (ValueError,TypeError,RecursionError): return None
    if type(value) is not dict or not value or not set(value)<=EVENT_FIELDS or not all(finite(x) for x in value.values()): return None
    return value

def scrub_document(value,kind):
    """Pure numeric projection; never serializes a runtime/error doc wholesale."""
    require(kind in DOC_FIELDS)
    if type(value) is not dict: return {}
    return {k:v for k,v in value.items() if k in DOC_FIELDS[kind] and finite(v)}

class Parser:
    def __init__(self): self.buffer="";self.dropping=False;self.rejected=0
    def feed(self,chunk):
        out=[]
        if type(chunk) is not str: self.rejected+=1;return out
        if len(chunk)>MAX_CHUNK:
            self.buffer="";self.dropping=not chunk.endswith("\n");self.rejected+=1;return out
        parts=chunk.split("\n")
        for i,part in enumerate(parts):
            ended=i<len(parts)-1
            if self.dropping:
                if ended: self.dropping=False
                continue
            if len(self.buffer)+len(part)>MAX_LINE:
                self.buffer="";self.dropping=not ended;self.rejected+=1;continue
            self.buffer+=part
            value=parse_event(self.buffer)
            if ended or value is not None:
                if value is not None: out.append(value)
                elif self.buffer.strip(): self.rejected+=1
                self.buffer=""
        return out
    def finish(self):
        value=parse_event(self.buffer) if not self.dropping else None
        if self.buffer.strip() and value is None: self.rejected+=1
        self.buffer="";self.dropping=False
        return [value] if value is not None else []

class OfficialSDK:
    """Created only inside a muted worker AFTER exact PM binding validation."""
    def __init__(self):
        require(importlib.metadata.version("kaggle")==SDK_VERSION,7)
        from kaggle.api.kaggle_api_extended import KaggleApi
        self.api=KaggleApi();self.api.authenticate()
    def status(self,reference):
        self.exact_reference(reference)
        # SDK2.2.5 constructs ApiGetKernelSessionStatusRequest(version_label=vN).
        response=self.api.kernels_status(reference)
        name=response.status.name  # typed enum; failure_message is never accessed
        require(name in STATES,7);return STATES[name]
    def stream(self,reference):
        self.exact_reference(reference)
        # Official documented SSE + persisted-event fallback; no kernels_logs,
        # CLI output, direct URL, raw log file or output download/listing path.
        return self.api.kernels_logs_stream(reference)
    @staticmethod
    def exact_reference(reference):
        parts=reference.split("/") if type(reference) is str else []
        require(len(parts)==3 and "/".join(parts[:2])==KERNEL and parts[2].isdigit()
            and int(parts[2])>0 and str(int(parts[2]))==parts[2],2)

def put(target,value):
    require(type(value) is dict and set(value)<=EVENT_FIELDS|META_FIELDS and all(finite(x) for x in value.values()))
    try: target.put_nowait(value);return True
    except queue.Full: return False

def status_loop(backend,reference,target,stop,interval):
    failures=0
    while not stop.is_set():
        try:
            state=backend.status(reference);require(type(state) is int and state in STATES.values())
            put(target,{"message_kind":2,"status_code":state,"status_failures":failures})
        except Exception:
            failures+=1;put(target,{"message_kind":3,"status_failures":failures})
        if stop.wait(interval): return

def stream_loop(backend,reference,target,stop,interval):
    seen=0;failures=0;dropped=0
    while not stop.is_set():
        before=seen;parser=Parser()
        try:
            for index,event in enumerate(backend.stream(reference)):
                if stop.is_set(): return
                if index<seen: continue
                seen=index+1
                chunk=event.get("data") if type(event) is dict else None
                for value in parser.feed(chunk):
                    if not put(target,{**value,"message_kind":1}): dropped+=1
            for value in parser.finish():
                if not put(target,{**value,"message_kind":1}): dropped+=1
            put(target,{"message_kind":4,"stream_eof":1,"rejected_lines":parser.rejected,"dropped_events":dropped})
            failures=0
        except Exception:
            failures=failures+1 if seen==before else 0
            put(target,{"message_kind":4,"stream_retry":1,"stream_failed":int(failures>=5),"rejected_lines":parser.rejected})
            if failures>=5: return
        if stop.wait(min(interval,5.)): return

def sdk_worker(kind,reference,target,stop,interval):
    # Separate process confines SDK stdout/stderr/auth/log bytes; no raw files.
    with open(os.devnull,"w") as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
        try:
            backend=OfficialSDK()
            if kind==1: stream_loop(backend,reference,target,stop,interval)
            else: status_loop(backend,reference,target,stop,interval)
        except BaseException:
            try: put(target,{"message_kind":3,"worker_kind":kind,"error_code":8})
            except BaseException: pass

class Store:
    def __init__(self,path,version,limit):
        self.path=Path(path);self.version=version;self.rows=deque(maxlen=limit);self.total=0
        self.path.mkdir(parents=True,exist_ok=False)
        self.write("live_numeric.jsonl",b"");self.write("live_latest.json",encoded({"monitor_version":1,"kernel_version":version}))
    def write(self,name,raw):
        path=self.path/name;temporary=path.with_suffix(path.suffix+".tmp")
        try: temporary.write_bytes(raw);os.replace(temporary,path)
        finally:
            if temporary.exists(): temporary.unlink()
    def event(self,value,now):
        require(type(value) is dict and value and set(value)<=EVENT_FIELDS and all(finite(v) for v in value.values()))
        self.total+=1;row={**value,"monitor_version":1,"kernel_version":self.version,"event_index":self.total,"time_unix":now}
        self.rows.append(row);self.write("live_numeric.jsonl",b"".join(encoded(x) for x in self.rows))
        self.write("live_latest.json",encoded(row));emit(row)
    def status(self,value):
        require(type(value) is dict and set(value)<=META_FIELDS and all(finite(v) for v in value.values()))
        value={**value,"monitor_version":1,"kernel_version":self.version,"sdk_version_code":20205,
            "events_total":self.total,"events_retained":len(self.rows),"binding_verified":1}
        self.write("status.json",encoded(value));emit(value)

def stop_processes(processes,stop):
    stop.set()
    for process in processes:
        process.join(timeout=.5)
        if process.is_alive(): process.terminate();process.join(timeout=1)
        if process.is_alive(): process.kill();process.join(timeout=1)

def monitor(binding_path,digest,output,interval=30.,seconds=15000.,limit=1024,context=None,clock=time):
    require(finite(interval) and 1<=interval<=45 and finite(seconds) and 0<seconds<=172800
        and type(limit) is int and 1<=limit<=4096,2)
    binding,reference=read_binding(binding_path,digest)
    require(not Path(output).exists(),4)
    store=Store(output,binding["kernel_version"],limit);ctx=context or mp.get_context("spawn")
    stop=ctx.Event();events=ctx.Queue(maxsize=128);statuses=ctx.Queue(maxsize=8);processes=[]
    started=last_status=clock.monotonic();state=0;terminal=None;last_eof=None;next_report=started+interval
    snapshot={"status_code":0,"elapsed_seconds":0.,"time_unix":clock.time()}
    store.status(snapshot)
    try:
        for kind,target in ((1,events),(2,statuses)):
            process=ctx.Process(target=sdk_worker,args=(kind,reference,target,stop,interval),daemon=True)
            process.start();processes.append(process)
        while True:
            now=clock.monotonic()
            for target in (statuses,events):
                for _ in range(128):
                    try: message=target.get_nowait()
                    except queue.Empty: break
                    require(type(message) is dict and set(message)<=EVENT_FIELDS|META_FIELDS and all(finite(v) for v in message.values()))
                    kind=message.pop("message_kind",0)
                    if kind==1: store.event(message,clock.time())
                    elif kind==2:
                        incoming=message["status_code"];require(incoming in STATES.values())
                        require(terminal is None or incoming==state)
                        state=incoming
                        last_status=now;snapshot.update(status_code=state,status_failures=message["status_failures"])
                        if state in (3,4,5) and terminal is None: terminal=now
                    elif kind in (3,4):
                        snapshot.update({k:v for k,v in message.items() if k in META_FIELDS})
                        if "stream_eof" in message: last_eof=now
                    else: require(False)
            snapshot.update(time_unix=clock.time(),elapsed_seconds=now-started,status_code=state)
            if terminal is not None and ((last_eof is not None and last_eof>=terminal) or now-terminal>=10):
                snapshot["monitor_complete"]=1;store.status(snapshot);return 0 if state==3 else state
            if now-started>=seconds:
                snapshot["monitor_timeout"]=1;store.status(snapshot);return 124
            if terminal is None and (now-last_status>=45 or not processes[1].is_alive()):
                snapshot["status_unavailable"]=1;snapshot["error_code"]=8;store.status(snapshot);return 8
            if now>=next_report: store.status(snapshot);next_report=now+interval
            stop.wait(min(1.,interval))
    except KeyboardInterrupt:
        snapshot["monitor_interrupted"]=1;store.status(snapshot);return 130
    except Exception:
        snapshot["error_code"]=8;store.status(snapshot);return 8
    finally:
        stop_processes(processes,stop)
        for target in (events,statuses): target.cancel_join_thread();target.close()

def self_test():
    from unittest.mock import patch,MagicMock
    from types import SimpleNamespace,ModuleType
    checks=0
    def check(value):
        nonlocal checks
        require(value);checks+=1
    def fails(call,code=None):
        nonlocal checks
        try: call()
        except Error as e: require(code is None or e.code==code);checks+=1
        else: require(False)
    check(parse_event('{"attempted":1,"applied":1,"loss":0.5}')=={"attempted":1,"applied":1,"loss":.5})
    for text in ('{"query_id":123}', '{"loss":1,"unknown":2}', '{"loss":true}', '{"loss":"1"}',
                 '{"loss":NaN}', '{"loss":Infinity}', '{"loss":1e999}', '{"loss":1,"loss":2}',
                 '{"loss":{"loss":1}}', '[{"loss":1}]', 'secret {"loss":1}', '{"error_code":1,"frames":[1]}'):
        check(parse_event(text) is None)
    check(parse_event('{"loss":'+('1'*4096)+'}') is None)
    parser=Parser();check(parser.feed('{"att')==[] and parser.feed('empted":1}\n')==[{"attempted":1}])
    check(parser.feed('{"loss":1}')==[{"loss":1}] and parser.feed('{"loss":2}')==[{"loss":2}])
    check(parser.feed('private text\n{"epoch":0,"new_rrf_weight":2,"fused_r10":0.75}\n')
        ==[{"epoch":0,"new_rrf_weight":2,"fused_r10":.75}])
    parser=Parser();check(parser.feed('x'*(MAX_CHUNK+1))==[] and len(parser.buffer)<=MAX_LINE)
    check(parser.feed('ignored\n{"loss":3}\n')==[{"loss":3}])
    check(scrub_document({"elapsed":4.,"identity":{"query_ids":[1,2]},"raw":"private","cursor":1},"runtime")=={"elapsed":4.,"cursor":1})
    check(scrub_document({"error_code":7,"stage":2,"frames":[{"source":"private"}],"message":"https://secret.invalid"},"error")=={"error_code":7,"stage":2})
    check(scrub_document({"stage":True,"error_code":float("nan")},"error")=={})
    backend=object.__new__(OfficialSDK);api=SimpleNamespace(kernels_status=MagicMock(return_value=SimpleNamespace(status=SimpleNamespace(name="RUNNING"))),
        kernels_logs_stream=MagicMock(return_value=iter(())))
    backend.api=api;reference=KERNEL+"/7"
    check(backend.status(reference)==2);backend.stream(reference)
    check(api.kernels_status.call_args.args==(reference,) and api.kernels_logs_stream.call_args.args==(reference,))
    for bad in (KERNEL,KERNEL+"/latest",KERNEL+"/0","other/private/7"):
        fails(lambda:backend.stream(bad),2)
    api.kernels_status.return_value=SimpleNamespace(status=SimpleNamespace(name="UNRECOGNIZED"));fails(lambda:backend.status(reference))
    # Authentication and version guard use fake modules only.
    fake=MagicMock();module=ModuleType("kaggle.api.kaggle_api_extended");module.KaggleApi=MagicMock(return_value=fake)
    modules={"kaggle":ModuleType("kaggle"),"kaggle.api":ModuleType("kaggle.api"),"kaggle.api.kaggle_api_extended":module}
    with patch.dict(sys.modules,modules),patch("importlib.metadata.version",return_value="2.2.5"):
        OfficialSDK();check(fake.authenticate.call_count==1)
    with patch.dict(sys.modules,modules),patch("importlib.metadata.version",return_value="2.2.4"):
        fails(OfficialSDK,7);check(fake.authenticate.call_count==1)
    class FakeClock:
        def __init__(self): self.now=0.
        def monotonic(self): return self.now
        def time(self): return 1000.+self.now
    class Stop:
        def __init__(self,clock=None,waits=0): self.clock=clock;self.stopped=False;self.waits=waits
        def is_set(self): return self.stopped
        def set(self): self.stopped=True
        def wait(self,seconds):
            if self.clock is not None: self.clock.now+=seconds;return self.stopped
            self.waits-=1
            return self.waits<0
    target=queue.Queue();seen=[]
    class Replay:
        def stream(self,ref):
            seen.append(ref)
            return iter([{"data":'{"attempted":1}\n'}, {"data":'{"attempted":2}\n'}][:len(seen)])
    stream_loop(Replay(),reference,target,Stop(waits=1),30.)
    data=[]
    while not target.empty():
        row=target.get()
        if row["message_kind"]==1: data.append(row["attempted"])
    check(seen==[reference,reference] and data==[1,2])
    target=queue.Queue();status_backend=SimpleNamespace(status=MagicMock(return_value=3))
    status_loop(status_backend,reference,target,Stop(),45.)
    check(target.get()["status_code"]==3 and status_backend.status.call_args.args==(reference,))
    with patch(__name__+".OfficialSDK",side_effect=RuntimeError("secret credentials URL")):
        sdk_worker(2,reference,target,Stop(),30.)
    check(target.get()=={"message_kind":3,"worker_kind":2,"error_code":8})
    full=queue.Queue(maxsize=1);check(put(full,{"message_kind":4,"stream_eof":1}) is True)
    check(put(full,{"message_kind":4,"stream_eof":1}) is False)
    class Q(queue.Queue):
        def cancel_join_thread(self): pass
        def close(self): pass
    class Context:
        def __init__(self,clock,state=3,events=None,alive=True):
            self.clock=clock;self.state=state;self.events=events or [];self.alive=alive;self.calls=[]
        def Event(self): self.stop=Stop(self.clock);return self.stop
        def Queue(self,maxsize): return Q(maxsize)
        def Process(self,target,args,daemon):
            ctx=self
            class Process:
                def start(self):
                    kind,ref,q,stop,interval=args;ctx.calls.append((kind,ref,interval))
                    if kind==2 and ctx.state is not None: q.put({"message_kind":2,"status_code":ctx.state,"status_failures":0})
                    if kind==1:
                        for value in ctx.events: q.put({"message_kind":1,**value})
                        q.put({"message_kind":4,"stream_eof":1})
                def join(self,timeout): pass
                def is_alive(self): return ctx.alive and not ctx.stop.is_set()
                def terminate(self): ctx.stop.set()
                def kill(self): ctx.stop.set()
            return Process()
    with tempfile.TemporaryDirectory(prefix="bge_monitor_synthetic_") as tmp:
        root=Path(tmp);binding=root/"binding.json"
        b={"version":1,"kind":"ce_bge","signed_by":"PM","pm_config_approved":True,"kernel":KERNEL,"kernel_version":7,
            "child_source_path":"gpu_ce_bge_rank.py","child_source_sha256":CHILD_SHA,"plan_sha256":PLAN_SHA,
            "wrapper_path":"source_only_wrapper.py","wrapper_sha256":"1"*64,"packager_sha256":PACKAGER_SHA,
            "kernel_metadata_sha256":"2"*64,"prepared_sha256":"3"*64,"prepared_fingerprint":"4"*64,
            "declaration_sha256":"5"*64,"created_unix":1000.}
        binding.write_bytes(encoded(b));digest=sha(binding)
        check(read_binding(binding,digest)[1]==reference);fails(lambda:read_binding(binding,"0"*64))
        for changes in ({"kernel_version":0},{"kernel_version":True},{"kernel_version":"7"},
                        {"kernel":KERNEL+"/latest"},{"pm_config_approved":False},{"child_source_sha256":"f"*64},
                        {"plan_sha256":"f"*64},{"packager_sha256":"f"*64},{"extra":"private"}):
            binding.write_bytes(encoded({**b,**changes}));fails(lambda:read_binding(binding,sha(binding)))
        binding.write_bytes(encoded(b));digest=sha(binding)
        with contextlib.redirect_stdout(io.StringIO()):
            store=Store(root/"ring",7,2)
            for i in range(5): store.event({"attempted":i},float(i))
            store.status({"status_code":2,"elapsed_seconds":5.})
        rows=[json.loads(x) for x in (root/"ring/live_numeric.jsonl").read_text().splitlines()]
        check(len(rows)==2 and rows[0]["event_index"]==4 and store.total==5)
        check({x.name for x in (root/"ring").iterdir()}=={"live_numeric.jsonl","live_latest.json","status.json"})
        for state,code in ((3,0),(4,4),(5,5)):
            clock=FakeClock();ctx=Context(clock,state,events=[{"loss":.25,"attempted":1}]);out=root/("state"+str(state))
            with contextlib.redirect_stdout(io.StringIO()):
                check(monitor(binding,digest,out,30.,100.,2,ctx,clock)==code)
            check(ctx.calls==[(1,reference,30.),(2,reference,30.)] and ctx.stop.stopped)
            check(json.loads((out/"status.json").read_bytes())["status_code"]==state)
            for file in out.iterdir():
                for line in file.read_text().splitlines():
                    value=json.loads(line);require(type(value) is dict and all(finite(x) for x in value.values()))
            checks+=1
        clock=FakeClock();ctx=Context(clock,None);out=root/"unavailable"
        with contextlib.redirect_stdout(io.StringIO()): check(monitor(binding,digest,out,45.,100.,2,ctx,clock)==8)
        check(clock.now==45 and json.loads((out/"status.json").read_bytes())["status_unavailable"]==1)
        clock=FakeClock();ctx=Context(clock,2)
        with contextlib.redirect_stdout(io.StringIO()): check(monitor(binding,digest,root/"timeout",30.,2.,2,ctx,clock)==124)
        clock=FakeClock();ctx=Context(clock,3,events=[{"query_id":123}]);out=root/"invalid_ipc"
        with contextlib.redirect_stdout(io.StringIO()): check(monitor(binding,digest,out,30.,100.,2,ctx,clock)==8)
        check(all("query_id" not in file.read_text() for file in out.iterdir()))
        fails(lambda:monitor(binding,digest,root/"bad_interval",46.),2)
        fails(lambda:monitor(binding,digest,root/"ring"),4)
        check(not (root/"bad_interval").exists())
        for argv in ([],["monitor"],["monitor","--launch-binding",str(binding),"--output-dir",str(root/"absent")]):
            with patch(__name__+".monitor") as run,contextlib.redirect_stdout(io.StringIO()):
                check(main(argv)==2 and not run.called)
        check(not (root/"absent").exists())
    emit({"self_test_passed":1,"checks":checks,"network_executed":0,"auth_executed":0})

def main(argv=None):
    class NumericParser(argparse.ArgumentParser):
        def error(self,message): raise Error(2)
    try:
        parser=NumericParser();commands=parser.add_subparsers(dest="command",required=True,parser_class=NumericParser)
        commands.add_parser("self-test");p=commands.add_parser("monitor")
        p.add_argument("--launch-binding",type=Path,required=True);p.add_argument("--binding-sha",required=True)
        p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--poll-seconds",type=float,default=30.)
        p.add_argument("--max-seconds",type=float,default=15000.);p.add_argument("--max-events",type=int,default=1024)
        args=parser.parse_args(argv)
        if args.command=="self-test": self_test();return 0
        return monitor(args.launch_binding,args.binding_sha,args.output_dir,args.poll_seconds,args.max_seconds,args.max_events)
    except KeyboardInterrupt: emit({"monitor_interrupted":1});return 130
    except Exception as error:
        code=getattr(error,"code",1);code=code if type(code) is int and 0<code<=255 else 1
        emit({"error_code":code,"stage":0});return code

if __name__=="__main__": sys.exit(main())
