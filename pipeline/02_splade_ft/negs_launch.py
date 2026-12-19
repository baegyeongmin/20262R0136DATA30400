import subprocess, shutil
shutil.copy('/content/up_negs.py', '/content/negs.py')
subprocess.Popen(['python', '-u', 'negs.py'], stdout=open('/content/negs.log', 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, cwd='/content')
print('launched negs')
