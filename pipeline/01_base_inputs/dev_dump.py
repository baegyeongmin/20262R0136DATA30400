# Reproduce the team's 2000-query dev parent (raw 1500 / balanced 1511 hits) and dump per-expert aligned features.
import importlib.util, os, sys, numpy as np
from pathlib import Path
ROOT = Path(r'C:/Users/pure3/Documents/2026수업/2026-2 빅데분/final_project'); os.chdir(ROOT); sys.path.insert(0, str(ROOT))
S = 'C:/Users/pure3/AppData/Local/Temp/claude/s/888738691530/scratchpad/'
spec = importlib.util.spec_from_file_location("_dev_eval", ROOT / "evaluate_global_catalog_balance_v1.py")
h = importlib.util.module_from_spec(spec); sys.modules[spec.name] = h; spec.loader.exec_module(h)
import time; phase = h.Phase(1200., start=time.monotonic())
decl = h.authority()
parent = h.load(h.REPLAY, "_dev_parent"); tracker = parent.ap.Inputs()
args = h.parent_namespace(ROOT / "output/continuous_20261201/global_catalog_balance_input_metadata_v1.json",
                          "2040c39e12dcfc6d20e3edde824dd4c885ef167f3d0d7b846a25386cdde45092", h.DEV_ARGS)
math_fn, inputs, load_large, _ = parent.ap.load_parent(args, tracker)
prot = []
def capture_large():
    if not prot: prot.append(load_large())
    return prot[0]
running, top = parent.ap.replay_parent(math_fn, inputs, capture_large)
pool, gold = inputs["pool"], inputs["gold"]
print('pool', pool.shape, 'raw hits', int((top == gold[:, None]).any(1).sum()), flush=True)
adjusted, _ = h.balanced(pool, running, phase, decl, S + 'dev_solver_profile.json')
bt = h.top10(pool, adjusted); print('balanced hits', int((bt == gold[:, None]).any(1).sum()), flush=True)
print('inputs keys', list(inputs.keys())); print('sources', list(inputs['sources'].keys()), 'ranks', list(inputs['ranks'].keys()))
out = dict(pool=pool, gold=gold, raw=running, adjusted=adjusted)
for name, (sp_, sc_) in inputs['sources'].items():
    out[f'src_{name}_pool'] = sp_; out[f'src_{name}_scores'] = sc_
lp, ls = prot[0]; out['src_large_pool'] = lp; out['src_large_scores'] = ls
for name, r in inputs['ranks'].items(): out[f'rank_{name}'] = r
np.savez(S + 'dev_dump.npz', **out); print({k: (v.shape, str(v.dtype)) for k, v in out.items()})
