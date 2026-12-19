# Rebuild the 0.78567 parent's deep scores with the team's own frozen replay code; save pool/raw/balanced arrays.
import sys, importlib.util, json, numpy as np
from pathlib import Path
from types import SimpleNamespace as NS
ROOT=Path(r'C:/Users/pure3/Documents/2026수업/2026-2 빅데분/final_project'); SC=Path(r'C:/Users/pure3/AppData/Local/Temp/claude/s/888738691530/scratchpad')
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('pb',ROOT/'publish_global_catalog_balance_v1.py'); pb=importlib.util.module_from_spec(spec); sys.modules['pb']=pb; spec.loader.exec_module(pb)
import os; os.chdir(ROOT)
h=pb.load_evaluator(); phase=h.Phase(1200.,start=pb.PROCESS_START); decl=h.authority()
parent=h.load(pb.PARENT,'_exact_c890_current_parent')
a=NS(parent_args='output/continuous_20261201/global_catalog_balance_input_metadata_v1.json',parent_args_sha='2040c39e12dcfc6d20e3edde824dd4c885ef167f3d0d7b846a25386cdde45092')
out=ROOT/'output/replay_capture_20261210_unused'
args=pb.parent_namespace(h,a,out)
PD=ROOT/'output/submission_20261201_protected_all20k_final'
state=pb.capture_current(h,parent,args,PD/'2025320605_final.csv',h.read(PD/'prediction_receipt.json'),phase)
adjusted,proof=h.balanced(state['pool'],state['scores'],phase,decl,SC/'solver_profile.json')
top=h.top10(state['pool'],adjusted)
ref=np.load(ROOT/'output/submission_20261201_global_catalog_balance_v2/global_catalog_balance_top10.npz')['balanced']
print('pool',state['pool'].shape,state['pool'].dtype,'top10 equals 0.78567 CSV:',np.array_equal(top,ref))
np.savez(SC/'parent_deep.npz',pool=state['pool'],raw=state['scores'],adjusted=adjusted.astype(np.float32),products=np.asarray(state['products']))
