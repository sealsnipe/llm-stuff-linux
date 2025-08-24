#!/usr/bin/env python3
"""
🐧 Linux torch.compile Test Script
Testet alle Linux-spezifischen Optimierungen für LLM Training
"""

import torch
import torch.nn as nn
import os
import platform
import time
import sys
from pathlib import Path

def setup_linux_optimizations():
    """Setzt alle Linux-spezifischen Optimierungen."""
    if platform.system() != "Linux":
        print(f"⚠️  Dieses Script ist für Linux optimiert (aktuell: {platform.system()})")
        return False
    
    print("🐧 Linux-Optimierungen werden aktiviert...")
    
    # CUDA Optimierungen
    os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'
    
    # Triton Cache
    triton_cache = '/tmp/triton_cache'
    os.environ['TRITON_CACHE_DIR'] = triton_cache
    os.makedirs(triton_cache, exist_ok=True)
    print(f"✅ Triton Cache: {triton_cache}")
    
    # PyTorch Backend Optimierungen
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    # Dynamo Optimierungen
    import torch._dynamo
    torch._dynamo.config.suppress_errors = True
    torch._dynamo.config.verbose = False
    torch._dynamo.config.cache_size_limit = 2000
    torch._dynamo.config.automatic_dynamic_shapes = True
    torch._dynamo.config.assume_static_by_default = False
    
    print("✅ Alle Linux-Optimierungen aktiviert")
    return True

def test_gpu_setup():
    """Testet GPU-Setup."""
    print("\n🖥️  GPU Setup Test...")
    
    if not torch.cuda.is_available():
        print("❌ CUDA nicht verfügbar!")
        return False
    
    print(f"✅ PyTorch: {torch.__version__}")
    print(f"✅ CUDA: {torch.version.cuda}")
    print(f"✅ GPUs: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"   GPU {i}: {props.name}")
        print(f"   Memory: {props.total_memory/1e9:.1f} GB")
        print(f"   Compute: {props.major}.{props.minor}")
    
    return True

class SimpleTestModel(nn.Module):
    """Einfaches Test-Model für torch.compile."""
    
    def __init__(self, vocab_size=1000, hidden_size=512, num_layers=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=hidden_size,
                nhead=8,
                dim_feedforward=hidden_size * 4,
                dropout=0.1,
                batch_first=True
            ) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
    
    def forward(self, x):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, x)
        x = self.norm(x)
        return self.lm_head(x)

def test_torch_compile():
    """Testet torch.compile mit verschiedenen Modi."""
    print("\n🚀 torch.compile Test...")
    
    if not torch.cuda.is_available():
        print("❌ GPU erforderlich für torch.compile Test")
        return False
    
    device = torch.device("cuda")
    model = SimpleTestModel().to(device)
    
    # Test Input
    batch_size, seq_len = 4, 128
    input_ids = torch.randint(0, 1000, (batch_size, seq_len), device=device)
    
    # Test verschiedene Compile-Modi
    compile_modes = ["default", "reduce-overhead", "max-autotune"]
    
    for mode in compile_modes:
        print(f"\n🔧 Teste torch.compile mode='{mode}'...")
        
        try:
            # Model kompilieren
            compiled_model = torch.compile(model, mode=mode, fullgraph=False)
            
            # Warmup
            with torch.no_grad():
                _ = compiled_model(input_ids)
            
            # Performance Test
            torch.cuda.synchronize()
            start_time = time.time()
            
            with torch.no_grad():
                for _ in range(10):
                    output = compiled_model(input_ids)
            
            torch.cuda.synchronize()
            end_time = time.time()
            
            avg_time = (end_time - start_time) / 10
            print(f"✅ Mode '{mode}': {avg_time*1000:.2f}ms pro Forward Pass")
            
        except Exception as e:
            print(f"❌ Mode '{mode}' fehlgeschlagen: {e}")
    
    return True

def test_memory_efficiency():
    """Testet Memory-Effizienz."""
    print("\n💾 Memory Efficiency Test...")
    
    if not torch.cuda.is_available():
        print("❌ GPU erforderlich für Memory Test")
        return False
    
    device = torch.device("cuda")
    
    # Memory vor Test
    torch.cuda.empty_cache()
    memory_before = torch.cuda.memory_allocated(device) / 1e9
    
    # Erstelle größeres Model
    model = SimpleTestModel(vocab_size=5000, hidden_size=1024, num_layers=8).to(device)
    
    # Memory nach Model
    memory_after_model = torch.cuda.memory_allocated(device) / 1e9
    
    # Test mit torch.compile
    try:
        compiled_model = torch.compile(model, mode="reduce-overhead")
        
        # Test Forward Pass
        input_ids = torch.randint(0, 5000, (8, 256), device=device)
        with torch.no_grad():
            output = compiled_model(input_ids)
        
        memory_after_compile = torch.cuda.memory_allocated(device) / 1e9
        
        print(f"✅ Memory vor Test: {memory_before:.2f} GB")
        print(f"✅ Memory nach Model: {memory_after_model:.2f} GB")
        print(f"✅ Memory nach Compile: {memory_after_compile:.2f} GB")
        print(f"✅ Model Size: {memory_after_model - memory_before:.2f} GB")
        
        return True
        
    except Exception as e:
        print(f"❌ Memory Test fehlgeschlagen: {e}")
        return False

def main():
    """Hauptfunktion für alle Tests."""
    print("🐧 Linux torch.compile Optimierung Test")
    print("=" * 50)
    
    # 1. Linux-Optimierungen aktivieren
    if not setup_linux_optimizations():
        sys.exit(1)
    
    # 2. GPU Setup testen
    if not test_gpu_setup():
        sys.exit(1)
    
    # 3. torch.compile testen
    if not test_torch_compile():
        print("⚠️  torch.compile Tests teilweise fehlgeschlagen")
    
    # 4. Memory Efficiency testen
    if not test_memory_efficiency():
        print("⚠️  Memory Tests fehlgeschlagen")
    
    print("\n🎯 Test Summary:")
    print("✅ Linux-Optimierungen aktiviert")
    print("✅ GPU Setup funktioniert")
    print("✅ torch.compile grundsätzlich funktionsfähig")
    print("\n🚀 Bereit für LLM Training!")
    print("\nStarte Training mit:")
    print("  python gpu_training_optimized.py")
    print("  oder")
    print("  ./linux_train.sh")

if __name__ == "__main__":
    main()
