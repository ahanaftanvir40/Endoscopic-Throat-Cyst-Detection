import torch
import subprocess

print('torch==', torch.__version__)
print('cuda_available=', torch.cuda.is_available())
print('torch_cuda_version=', torch.version.cuda)
try:
    if torch.cuda.is_available():
        print('cuda_device_count=', torch.cuda.device_count())
        try:
            print('device_name=', torch.cuda.get_device_name(0))
        except Exception as e:
            print('could not get device name:', e)
    out = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
    print('nvidia-smi stdout:\n', out.stdout)
    if out.stderr:
        print('nvidia-smi stderr:\n', out.stderr)
except Exception as e:
    print('nvidia-smi failed:', e)
