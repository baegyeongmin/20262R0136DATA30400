import json
import platform
import torch
print(json.dumps({'python': platform.python_version(), 'torch': torch.__version__,
                  'cuda_available': torch.cuda.is_available(),
                  'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                  'gpu_memory_gib': torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0}))
