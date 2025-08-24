#!/bin/bash

# 🐧 Conda Environment Setup für LLM Training
# Einfaches Setup für JupyterLab auf Linux/RunPod

echo "🐧 LLM Training - Conda Environment Setup"
echo "========================================"

# 1. Conda Environment erstellen
ENV_NAME="llm_training"
echo "📦 Erstelle Conda Environment: $ENV_NAME"

conda create -n $ENV_NAME python=3.11 -y

# 2. Environment aktivieren
echo "🔧 Aktiviere Environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate $ENV_NAME

# 3. PyTorch mit CUDA installieren
echo "🚀 Installiere PyTorch mit CUDA..."
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y

# 4. Weitere Dependencies
echo "📚 Installiere weitere Dependencies..."
pip install transformers>=4.40.0 tqdm psutil numpy

# 5. JupyterLab (falls nicht vorhanden)
echo "📓 Installiere JupyterLab..."
conda install jupyterlab -y

# 6. Environment als Jupyter Kernel registrieren
echo "🔧 Registriere Kernel für JupyterLab..."
python -m ipykernel install --user --name=$ENV_NAME --display-name="LLM Training (Python 3.11)"

# 7. GPU Test
echo ""
echo "🖥️  GPU Test..."
python -c "
import torch
print('=== GPU SETUP VALIDATION ===')
print(f'PyTorch Version: {torch.__version__}')
print(f'CUDA Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA Version: {torch.version.cuda}')
    print(f'GPU Count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f'GPU {i}: {props.name}')
        print(f'  Memory: {props.total_memory/1e9:.1f} GB')
        print(f'  Compute: {props.major}.{props.minor}')
    print('✅ GPU Setup erfolgreich!')
else:
    print('❌ CUDA nicht verfügbar')
"

echo ""
echo "✅ Setup abgeschlossen!"
echo ""
echo "🚀 Nächste Schritte:"
echo "1. Environment aktivieren: conda activate $ENV_NAME"
echo "2. Training starten: python gpu_training_optimized.py"
echo ""
echo "📓 Für JupyterLab:"
echo "1. JupyterLab starten: jupyter lab"
echo "2. Kernel wählen: 'LLM Training (Python 3.11)'"
echo "3. Training in Notebook: %run gpu_training_optimized.py"
