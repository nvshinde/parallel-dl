# MLP to train MNIST dataset

## USE
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Download MNIST data (if not already present)
python3 dataloader.py
nvcc -o mlp mlp.cu

```
