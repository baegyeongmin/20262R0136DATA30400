# Runs the three steps in order; each step's log goes to /content/redo.log. Stops at the first failure.
import subprocess, sys
steps = [['python', '-u', 'docs_step.py'],
         ['python', '-u', 'splade_ft_v1.py', '--data', '/content/data', '--docs', '/content/spl/docs.pt', '--out', '/content/splft', '--pool', '/content/data/parent_pool.npy', '--team_dev', '/content/data/team_dev.npz'],
         ['python', '-u', 'splade_memory_check_v1.py']]
log = open('/content/redo.log', 'a')
for s in steps:
    log.write(f'=== STEP {s[2]}\n'); log.flush()
    r = subprocess.run(s, stdout=log, stderr=subprocess.STDOUT, cwd='/content', env={**__import__('os').environ, 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
    if r.returncode: log.write(f'STEP FAILED {s[2]} {r.returncode}\nTraceback marker\n'); break
else: log.write('ALL STEPS DONE\n')
