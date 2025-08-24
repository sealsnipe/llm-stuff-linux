#!/bin/bash

# 🐧 Linux-Optimiertes LLM Training Script
# Dieses Script setzt alle Linux-spezifischen Optimierungen und startet das Training

echo "🐧 Linux LLM Training - Optimiert für RunPod/Cloud GPUs"
echo "=================================================="

# 1. Environment Variablen für maximale Performance
echo "🔧 Setze Linux GPU-Optimierungen..."

# CUDA Optimierungen
export CUDA_LAUNCH_BLOCKING=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# Triton Cache für torch.compile
export TRITON_CACHE_DIR=/tmp/triton_cache
mkdir -p $TRITON_CACHE_DIR
echo "✅ Triton Cache: $TRITON_CACHE_DIR"

# PyTorch Optimierungen
export TORCH_CUDNN_V8_API_ENABLED=1
export PYTORCH_NVFUSER_DISABLE_FALLBACK=1

# Memory Optimierungen
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "✅ Environment-Variablen gesetzt"

# 2. GPU Status Check
echo ""
echo "🖥️  GPU Status Check..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.free,temperature.gpu --format=csv,noheader,nounits
    echo ""
else
    echo "⚠️  nvidia-smi nicht gefunden - GPU Status unbekannt"
fi

# 3. Python Dependencies Check
echo "📦 Checking Python Dependencies..."
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA Version: {torch.version.cuda}')
    print(f'GPU Count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f'  GPU {i}: {props.name} ({props.total_memory/1e9:.1f} GB)')
"

# 4. Starte Training mit Logging
echo ""
echo "🚀 Starting LLM Training..."
echo "Logs werden in training.log gespeichert"
echo ""

# Training mit vollständigem Logging
python gpu_training_optimized.py 2>&1 | tee training.log

# 5. Training Status
if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Training erfolgreich abgeschlossen!"
    echo "📊 Checkpoints gespeichert in: checkpoints/"
    echo "📝 Logs verfügbar in: training.log"
    
    # Zeige letzte Checkpoints
    if [ -d "checkpoints" ]; then
        echo ""
        echo "📁 Verfügbare Checkpoints:"
        ls -la checkpoints/*.pt 2>/dev/null || echo "Keine .pt Dateien gefunden"
    fi
else
    echo ""
    echo "❌ Training mit Fehler beendet (Exit Code: $?)"
    echo "📝 Prüfe training.log für Details"
fi

echo ""
echo "🐧 Linux Training Script beendet"
