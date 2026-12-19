import subprocess, os, shutil, json
shutil.copy('/content/up_splade_ft_v1.py', '/content/splade_ft_v1.py')
rows = 20000 - 1000 - len(__import__('numpy').load('/content/data/team_dev.npz')['rows'])
os.rename('/content/splft.log', '/content/splft_oom1.log') if os.path.exists('/content/splft.log') else None
subprocess.Popen(['python', '-u', 'splade_ft_v1.py', '--data', '/content/data', '--docs', '/content/spl/docs.pt', '--out', '/content/splft',
                  '--pool', '/content/data/parent_pool.npy', '--team_dev', '/content/data/team_dev.npz'],
                 stdout=open('/content/splft.log', 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, cwd='/content', env={**os.environ, 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
print('launched, about', rows, 'train rows')
