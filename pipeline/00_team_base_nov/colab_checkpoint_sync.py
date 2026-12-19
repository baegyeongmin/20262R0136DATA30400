"""Windows -> WSL Colab artifact mirror; standard library only, no kernel access.

    python colab_checkpoint_sync.py --session final-gpu-20261120 --remote-run /content/RUN --local-dir output/backup watch
    python colab_checkpoint_sync.py --session final-gpu-20261120 --remote-run /content/RUN --local-dir output/backup watch --once
    python colab_checkpoint_sync.py --session final-gpu-20261120 --remote-run /content/RUN --local-dir output/backup bootstrap --archive initial_model.tar.gz --sha256 HEX
    python colab_checkpoint_sync.py self-test

watch checks names once per poll (default 60s), then downloads the small remote
checkpoint_manifest.json FIRST. Schema: {files:{'checkpoints/best.pt':{sha256,
size},'checkpoints/last.pt':{sha256,size}},step,epoch}. Entries may be absent.
best is checked every poll, last at most once per --last-interval (300s), starting
on the first poll. Heavy downloads happen ONLY for a changed remote SHA/size or
a missing/damaged local copy. Files absent from ls/manifest are quietly skipped.
Metadata baseline_metrics.json/history.json/selection.json/prepared.json/
environment.json is mirrored when present. Optional filename.sha256 sidecars
are read before metadata download; absent a sidecar/manifest entry, metadata is
JSON-validated and locally hashed, not claimed to be remotely hash-verified.

Every download uses a unique sibling temporary file, validates size/SHA when
available, fsyncs, and os.replace()s the destination. A remote checkpoint changing
between manifest read and download is rejected; the previous local file survives
and the next poll retries. No unverified checkpoint ever replaces a good one.
checkpoint_manifest.remote.json is the OBSERVED remote snapshot, which can be
ahead of the backup. mirror_state.json and mirror_hashlog.jsonl describe ACTUAL
locally verified files, each with its own source step/epoch. Use those receipts
when restoring; do not infer that all remote snapshot entries were downloaded.

bootstrap mirrors ONE explicit model/prepared archive, never extracts it, and
requires --sha256 or the archive's .sha256 sidecar (read first). Remote path is
relative to --remote-run; local archive keeps its relative name. Do not put review
datasets in the archive. No model/data content is logged or printed.

Only subprocess argv is used: wsl -d Ubuntu -- /home/pure3/.local/bin/colab
{ls,download,status}. Never exec/run/new/stop/rm/restart. --timeout bounds each
host subprocess (installed CLI 0.7.5 download has no --timeout option). Captured
stdout/stderr are NEVER printed or persisted; they may include private tokens.
Explicit session-not-found/expired errors exit successfully, preserving backup.
Other transport failures emit numeric codes and retry next poll. Ctrl+C exits 0.
An in-progress transfer can delay polling; slow transfers do not run in parallel.
Start with a new/empty local directory (or this mirror's matching existing state).
One mirror process per local directory; do not edit backup files during syncing.

Numeric stdout error codes: 1 unexpected, 2 config/CLI, 3 transport/timeout,
4 hash/size mismatch, 5 invalid manifest/JSON, 6 conflicting local mirror source.
Private local receipt files contain filenames and hashes but no credentials.
Self-test uses a fake subprocess CLI, temporary fabricated bytes only, no WSL,
network, credentials, real checkpoints, model data, sessions or background jobs.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import subprocess
import sys
import tempfile
import time
import uuid

VERSION = 1
ROOT = Path(__file__).resolve().parent
METADATA = ("baseline_metrics.json", "history.json", "selection.json", "prepared.json", "environment.json")
CHECKPOINTS = ("checkpoints/best.pt", "checkpoints/last.pt")
SHA = re.compile(r"^[0-9a-fA-F]{64}$")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class SyncError(Exception):
    def __init__(self, code):
        self.code = code


class SessionGone(Exception):
    pass


def require(condition, code=2):
    if not condition:
        raise SyncError(code)


def emit(**values):
    require(all(isinstance(v, (int, float)) and math.isfinite(v) for v in values.values()))
    print(json.dumps(values, sort_keys=True), flush=True)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (ValueError, UnicodeError):
        raise SyncError(5) from None


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp_" + uuid.uuid4().hex)
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        with contextlib.suppress(OSError):
            temporary.unlink()


def relative_name(name):
    path = PurePosixPath(name)
    require(bool(name) and not path.is_absolute() and all(p not in ("..", ".") for p in path.parts)
            and "\\" not in name and ":" not in name and not any(ord(c) < 32 for c in name))
    return str(path)


def local_target(root, relative):
    target = root.joinpath(*PurePosixPath(relative_name(relative)).parts).resolve()
    require(target.is_relative_to(root), 2)
    return target


def wsl_destination(path):
    if os.name != "nt":
        return str(path)
    windows = PureWindowsPath(str(path.resolve()))
    require(bool(re.fullmatch(r"[A-Za-z]:", windows.drive)), 2)
    return "/mnt/" + windows.drive[0].lower() + "/" + "/".join(windows.parts[1:])


def gone_message(text):
    value = ANSI.sub("", text).lower()
    return bool(re.search(r"session[^\n]{0,240}(?:not found|does not exist|expired|terminated)", value)
                or "runtime has been deleted" in value or "runtime no longer exists" in value)


class Transport:
    def __init__(self, args, run=None):
        self.args = args
        self.run = subprocess.run if run is None else run
        self.destination_arg = wsl_destination

    def call(self, command, *arguments):
        require(command in ("ls", "download", "status"))
        argv = ["wsl", "-d", self.args.wsl_distro, "--", self.args.colab_bin,
                command, *map(str, arguments), "--session", self.args.session]
        options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE,
                   "stderr": subprocess.PIPE, "text": True, "encoding": "utf-8",
                   "errors": "replace", "timeout": self.args.timeout, "shell": False}
        if os.name == "nt":
            options["creationflags"] = subprocess.CREATE_NO_WINDOW
        try:
            result = self.run(argv, **options)
        except (subprocess.TimeoutExpired, OSError):
            raise SyncError(3) from None
        output = (result.stdout or "") + "\n" + (result.stderr or "")
        if result.returncode:
            if gone_message(output):
                raise SessionGone()
            raise SyncError(3)
        return result.stdout or ""

    def names(self, remote):
        output = self.call("ls", remote)
        # CLI 0.7.5 emits one basename per line. Ignore banners/ANSI, never log it.
        return {line.strip() for line in ANSI.sub("", output).splitlines()
                if line.strip() and not line.strip().startswith("[")}

    def download(self, remote, local):
        self.call("download", remote, self.destination_arg(local))
        require(local.is_file(), 3)

    def probe_gone(self):
        try:
            self.call("status")
        except SyncError:
            pass


def validate_manifest(value):
    require(isinstance(value, dict) and isinstance(value.get("files"), dict), 5)
    require(all(type(value.get(k)) is int and value[k] >= 0 for k in ("step", "epoch")), 5)
    for name in CHECKPOINTS + METADATA:
        if name not in value["files"]:
            continue
        entry = value["files"][name]
        require(isinstance(entry, dict) and isinstance(entry.get("sha256"), str)
                and SHA.fullmatch(entry["sha256"]) and type(entry.get("size")) is int
                and entry["size"] >= 0, 5)
    return value


class Mirror:
    def __init__(self, args, transport=None):
        self.args = args
        self.root = args.local_dir.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.transport = transport or Transport(args)
        self.remote = str(PurePosixPath(args.remote_run))
        self.state_path = self.root / "mirror_state.json"
        source = {"session": args.session, "remote_run": self.remote,
                  "wsl_distro": args.wsl_distro, "colab_bin": args.colab_bin}
        if self.state_path.exists():
            self.state = read_json(self.state_path)
            require(self.state.get("source") == source and self.state.get("version") == VERSION, 6)
        else:
            require(not any(self.root.iterdir()), 6)
            self.state = {"version": VERSION, "source": source, "files": {}, "last_checked": 0.}
            atomic_json(self.state_path, self.state)
        self.verified = {}

    def remote_path(self, name):
        return str(PurePosixPath(self.remote) / relative_name(name))

    @contextlib.contextmanager
    def temporary_download(self, name):
        target = local_target(self.root, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name("." + target.name + ".partial_" + uuid.uuid4().hex)
        try:
            self.transport.download(self.remote_path(name), temporary)
            yield temporary
        finally:
            with contextlib.suppress(OSError):
                temporary.unlink()

    def identical(self, name, expected):
        target = local_target(self.root, name)
        if not target.is_file() or (expected.get("size") is not None
                                    and target.stat().st_size != expected["size"]):
            return False
        stat = target.stat()
        stamp = (stat.st_size, stat.st_mtime_ns, expected["sha256"].lower())
        if self.verified.get(name) != stamp:
            if digest(target) != stamp[2]:
                return False
            self.verified[name] = stamp
        return True

    def record(self, name, sha, size, step, epoch, remote_verified):
        entry = {"sha256": sha, "size": size, "step": step, "epoch": epoch,
                 "remote_verified": int(remote_verified), "saved_at": time.time()}
        self.state["files"][name] = entry
        atomic_json(self.state_path, self.state)
        # Private hash log, not stdout. Never records subprocess text or credentials.
        with (self.root / "mirror_hashlog.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"file": name, **entry}, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def mirror_file(self, name, expected=None, step=0, epoch=0, json_file=False):
        if expected is not None and self.identical(name, expected):
            # Also repair a missing receipt after interruption just after replace.
            saved = self.state["files"].get(name, {})
            if saved.get("sha256") != expected["sha256"].lower():
                self.record(name, expected["sha256"].lower(), local_target(self.root, name).stat().st_size,
                            step, epoch, True)
            return 0
        with self.temporary_download(name) as temporary:
            size, sha = temporary.stat().st_size, digest(temporary)
            if expected is not None:
                require(sha == expected["sha256"].lower()
                        and (expected.get("size") is None or size == expected["size"]), 4)
            if json_file:
                value = read_json(temporary)
                require(isinstance(value, (dict, list)), 5)
            target = local_target(self.root, name)
            if target.is_file() and target.stat().st_size == size and digest(target) == sha:
                if self.state["files"].get(name, {}).get("sha256") != sha:
                    self.record(name, sha, size, step, epoch, expected is not None)
                return 0
            with temporary.open("r+b") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, target)
            self.record(name, sha, size, step, epoch, expected is not None)
            self.verified[name] = (size, target.stat().st_mtime_ns, sha)
            return size

    def sidecar(self, name, names):
        side = name + ".sha256"
        if side not in names:
            return None
        with self.temporary_download(side) as temporary:
            require(temporary.stat().st_size <= 4096, 5)
            parts = temporary.read_text(encoding="utf-8").strip().split()
            require(parts and SHA.fullmatch(parts[0]), 5)
            return {"sha256": parts[0].lower(), "size": None}

    def poll(self):
        names = self.transport.names(self.remote)
        manifest = {"files": {}, "step": 0, "epoch": 0}
        transferred = failures = 0
        if "checkpoint_manifest.json" in names:
            with self.temporary_download("checkpoint_manifest.json") as temporary:
                require(temporary.stat().st_size <= 1024 * 1024, 5)
                manifest = validate_manifest(read_json(temporary))
            atomic_json(self.root / "checkpoint_manifest.remote.json", manifest)
        step, epoch = manifest["step"], manifest["epoch"]
        # Last's timer is independent of unchanged hashes, persisted on each check.
        last_due = time.time() - self.state["last_checked"] >= self.args.last_interval
        for name in CHECKPOINTS:
            if name not in manifest["files"] or (name.endswith("last.pt") and not last_due):
                continue
            if name.endswith("last.pt"):
                self.state["last_checked"] = time.time()
                atomic_json(self.state_path, self.state)
            try:
                transferred += self.mirror_file(name, manifest["files"][name], step, epoch)
            except SyncError as error:
                failures += 1
                emit(error_code=error.code, artifact=1 if name.endswith("best.pt") else 2)
        for index, name in enumerate(METADATA, 3):
            if name not in names:
                continue
            try:
                expected = manifest["files"].get(name) or self.sidecar(name, names)
                transferred += self.mirror_file(name, expected, step, epoch, json_file=True)
            except SyncError as error:
                failures += 1
                emit(error_code=error.code, artifact=index)
        emit(poll_complete=1, step=step, epoch=epoch, bytes_downloaded=transferred,
             failures=failures, files_saved=len(self.state["files"]))
        return failures

    def bootstrap(self):
        name = relative_name(self.args.archive)
        require(name not in CHECKPOINTS + METADATA + ("mirror_state.json", "mirror_hashlog.jsonl",
                "checkpoint_manifest.json", "checkpoint_manifest.remote.json"), 2)
        names = self.transport.names(self.remote)
        if self.args.sha256:
            expected = {"sha256": self.args.sha256.lower(), "size": self.args.size}
        else:
            # Nested archive: list its parent exactly once for sidecar discovery.
            parent = str(PurePosixPath(name).parent)
            if parent != ".":
                child_names = self.transport.names(self.remote_path(parent))
                names = {parent + "/" + child for child in child_names}
            expected = self.sidecar(name, names)
            require(expected is not None, 5)
        size = self.mirror_file(name, expected)
        emit(bootstrap_complete=1, bytes_downloaded=size)


def watch(args):
    mirror = Mirror(args)
    while True:
        started = time.monotonic()
        try:
            failures = mirror.poll()
        except SyncError as error:
            emit(error_code=error.code)
            mirror.transport.probe_gone()
            failures = 1
        if args.once:
            return 3 if failures else 0
        remaining = max(0., args.interval - (time.monotonic() - started))
        while remaining > 0:
            delay = min(1., remaining)
            time.sleep(delay)
            remaining -= delay


def self_test(args):
    checks = 0
    with tempfile.TemporaryDirectory(prefix="mirror_fake_") as temporary:
        root = Path(temporary)
        fake_args = argparse.Namespace(local_dir=root / "private output", remote_run="/content/run with spaces",
            session="fake-session", wsl_distro="Ubuntu", colab_bin="/home/pure3/.local/bin/colab",
            timeout=30., interval=60., last_interval=300., archive="initial.tar.gz", sha256=None, size=None)

        class FakeCLI:
            def __init__(self):
                self.files, self.downloads, self.gone = {}, [], False

            def __call__(self, argv, **options):
                require(isinstance(argv, list) and argv[:5] == ["wsl", "-d", "Ubuntu", "--", fake_args.colab_bin])
                require(options["shell"] is False and options["stdin"] == subprocess.DEVNULL)
                require(argv[-2:] == ["--session", fake_args.session])
                if self.gone:
                    return subprocess.CompletedProcess(argv, 1, "[colab] Session 'fake-session' not found.", "")
                command, remote = argv[5], argv[6] if len(argv) > 8 else ""
                if command == "ls":
                    prefix = remote.rstrip("/") + "/"
                    names = sorted({path[len(prefix):].split("/")[0] for path in self.files if path.startswith(prefix)})
                    return subprocess.CompletedProcess(argv, 0, "[colab] banner suppressed\n" + "\n".join(names), "")
                if command == "status":
                    return subprocess.CompletedProcess(argv, 0, "private status must never be logged", "")
                self.downloads.append(remote)
                if remote not in self.files:
                    return subprocess.CompletedProcess(argv, 1, "private missing path", "")
                Path(argv[7]).write_bytes(self.files[remote])
                return subprocess.CompletedProcess(argv, 0, "private output must never be logged", "")

        fake = FakeCLI()
        transport = Transport(fake_args, run=fake)
        transport.destination_arg = str
        mirror = Mirror(fake_args, transport)

        def remote(name):
            return fake_args.remote_run + "/" + name

        def announce(best, last, step):
            for name, value in zip(CHECKPOINTS, (best, last)):
                fake.files[remote(name)] = value
            value = {"files": {name: {"sha256": hashlib.sha256(content).hexdigest(), "size": len(content)}
                               for name, content in zip(CHECKPOINTS, (best, last))}, "step": step, "epoch": 1}
            fake.files[remote("checkpoint_manifest.json")] = json.dumps(value).encode()

        announce(b"synthetic-best-1", b"synthetic-last-1", 1)
        fake.files[remote("history.json")] = b"[]"
        require(mirror.poll() == 0)
        require((mirror.root / CHECKPOINTS[0]).read_bytes() == b"synthetic-best-1")
        require((mirror.root / CHECKPOINTS[1]).read_bytes() == b"synthetic-last-1")
        checks += 1
        fake.downloads.clear()
        require(mirror.poll() == 0 and not any(name.endswith(".pt") for name in fake.downloads))
        checks += 1
        announce(b"synthetic-best-2", b"synthetic-last-2", 2)
        require(mirror.poll() == 0 and (mirror.root / CHECKPOINTS[0]).read_bytes() == b"synthetic-best-2")
        require((mirror.root / CHECKPOINTS[1]).read_bytes() == b"synthetic-last-1")
        checks += 1
        # Race: manifest describes version 2, transport now serves different bytes.
        announce(b"synthetic-best-racing", b"synthetic-last-racing", 3)
        fake.files[remote(CHECKPOINTS[0])] = b"wrong-checkpoint"
        require(mirror.poll() == 1)
        require((mirror.root / CHECKPOINTS[0]).read_bytes() == b"synthetic-best-2")
        checks += 1
        announce(b"synthetic-best-3", b"synthetic-last-3", 3)
        mirror.state["last_checked"] = 0
        require(mirror.poll() == 0 and (mirror.root / CHECKPOINTS[1]).read_bytes() == b"synthetic-last-3")
        checks += 1
        # A fresh process validates local hashes and avoids another heavy transfer.
        fake.downloads.clear()
        restarted = Mirror(fake_args, transport)
        require(restarted.poll() == 0 and not any(name.endswith(".pt") for name in fake.downloads))
        checks += 1
        fake.files[remote("initial.tar.gz")] = b"synthetic-model-archive"
        fake.files[remote("initial.tar.gz.sha256")] = hashlib.sha256(b"synthetic-model-archive").hexdigest().encode()
        restarted.bootstrap()
        require((mirror.root / "initial.tar.gz").read_bytes() == b"synthetic-model-archive")
        fake.downloads.clear()
        restarted.bootstrap()
        require(remote("initial.tar.gz") not in fake.downloads)
        checks += 1
        try:
            local_target(mirror.root, "../escape")
        except SyncError:
            checks += 1
        else:
            raise SyncError(2)
        fake.gone = True
        try:
            restarted.poll()
        except SessionGone:
            checks += 1
        else:
            raise SyncError(3)
        require(not list(mirror.root.rglob("*.partial_*")))
        require((mirror.root / "mirror_hashlog.jsonl").is_file())
        checks += 1
    emit(self_test_passed=1, checks=checks)


class NumericParser(argparse.ArgumentParser):
    def error(self, message):
        raise SyncError(2)


def parser_for():
    parser = NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def options(p, suppress=False):
        default = lambda value: argparse.SUPPRESS if suppress else value
        p.add_argument("--session", default=default(None))
        p.add_argument("--remote-run", default=default(None))
        p.add_argument("--local-dir", type=Path, default=default(None))
        p.add_argument("--wsl-distro", default=default("Ubuntu"))
        p.add_argument("--colab-bin", default=default("/home/pure3/.local/bin/colab"))
        p.add_argument("--timeout", type=float, default=default(300.))

    options(parser)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=NumericParser)
    p = sub.add_parser("watch", help="poll verified best/last and small metadata; no kernel access")
    options(p, True)
    p.add_argument("--interval", type=float, default=60.)
    p.add_argument("--last-interval", type=float, default=300.)
    p.add_argument("--once", action="store_true")
    p = sub.add_parser("bootstrap", help="mirror one model/prepared archive; never extract")
    options(p, True)
    p.add_argument("--archive", required=True)
    p.add_argument("--sha256")
    p.add_argument("--size", type=int)
    sub.add_parser("self-test", help="fake CLI only; no WSL, sessions, network or data")
    return parser


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        if args.command == "self-test":
            self_test(args)
            return 0
        require(args.session and args.remote_run and args.local_dir and args.timeout > 0
                and math.isfinite(args.timeout))
        require(not any(ord(c) < 32 for c in args.session + args.remote_run))
        require(".." not in PurePosixPath(args.remote_run).parts)
        args.local_dir = args.local_dir.expanduser().resolve()
        if args.command == "watch":
            require(args.interval > 0 and args.last_interval > 0 and math.isfinite(args.interval)
                    and math.isfinite(args.last_interval))
            return watch(args)
        require(args.sha256 is None or SHA.fullmatch(args.sha256))
        require(args.size is None or args.size >= 0)
        Mirror(args).bootstrap()
        return 0
    except SessionGone:
        emit(session_gone=1, stopped=1)
        return 0
    except KeyboardInterrupt:
        emit(interrupted=1, stopped=1)
        return 0
    except SyncError as error:
        emit(error_code=error.code)
        return error.code
    except Exception:
        emit(error_code=1)
        return 1


if __name__ == "__main__":
    sys.exit(main())
