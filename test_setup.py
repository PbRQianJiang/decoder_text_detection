"""
测试脚本，用于验证环境设置和基本功能
"""

import os
import sys
import torch
import json
from transformers import AutoTokenizer, AutoModelForCausalLM


def test_imports():
    """测试必要的包是否安装"""
    print("Testing imports...")
    try:
        import datasets
        import pandas
        import numpy
        import tqdm
        import accelerate
        print("✓ All required packages imported successfully")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False


def test_gpu():
    """测试GPU是否可用"""
    print("\nTesting GPU availability...")
    if torch.cuda.is_available():
        print(f"✓ GPU available: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        return True
    else:
        print("✗ No GPU available, will use CPU (slower)")
        return False


def test_cache_dirs():
    """测试缓存目录是否存在"""
    print("\nTesting cache directories...")
    cache_dirs = [
        "/mnt/data/users/qian_jiang/models",
        "/mnt/data/users/qian_jiang/cache"
    ]
    
    all_exist = True
    for dir_path in cache_dirs:
        if os.path.exists(dir_path):
            print(f"✓ Cache directory exists: {dir_path}")
        else:
            print(f"✗ Cache directory not found: {dir_path}")
            all_exist = False
    
    return all_exist


def test_data_loader():
    """测试数据加载器"""
    print("\nTesting data loader...")
    try:
        from data_loader import DataLoader
        loader = DataLoader()
        
        # 尝试加载一个小样本
        print("  Loading sample from XSum...")
        data = loader.load_xsum(n_samples=1)
        if data and len(data) > 0:
            print(f"✓ Data loader works, loaded {len(data)} sample")
            print(f"  Sample keys: {list(data[0].keys())}")
            return True
        else:
            print("✗ Data loader returned no data")
            return False
    except Exception as e:
        print(f"✗ Data loader error: {e}")
        return False


def test_model_loading():
    """测试模型加载（使用小模型）"""
    print("\nTesting model loading...")
    print("  Note: This will test with a small model (gpt2) for speed")
    
    try:
        model_name = "gpt2"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        
        # 测试生成
        input_text = "Hello, this is a test"
        inputs = tokenizer(input_text, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=10)
        
        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"✓ Model loading and generation works")
        print(f"  Input: {input_text}")
        print(f"  Output: {generated}")
        return True
        
    except Exception as e:
        print(f"✗ Model loading error: {e}")
        return False


def test_file_structure():
    """测试文件结构"""
    print("\nTesting file structure...")
    
    required_files = [
        "data_loader.py",
        "model_inference.py",
        "generate_summary.py",
        "run_experiments.sh",
        "run_single.sh",
        "requirements.txt",
        "README.md"
    ]
    
    all_exist = True
    for file in required_files:
        if os.path.exists(file):
            print(f"✓ File exists: {file}")
        else:
            print(f"✗ File missing: {file}")
            all_exist = False
    
    # 创建必要的目录
    dirs_to_create = ["data", "data/prompts", "results", "logs"]
    for dir_name in dirs_to_create:
        if not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)
            print(f"  Created directory: {dir_name}")
        else:
            print(f"✓ Directory exists: {dir_name}")
    
    return all_exist


def main():
    print("=" * 60)
    print("LLM Text Generation System - Setup Test")
    print("=" * 60)
    
    results = []
    
    # 运行所有测试
    results.append(("Imports", test_imports()))
    results.append(("GPU", test_gpu()))
    results.append(("Cache Directories", test_cache_dirs()))
    results.append(("File Structure", test_file_structure()))
    results.append(("Data Loader", test_data_loader()))
    results.append(("Model Loading", test_model_loading()))
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("Test Summary:")
    print("=" * 60)
    
    all_passed = True
    for test_name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name:20s}: {status}")
        if not passed:
            all_passed = False
    
    print("=" * 60)
    if all_passed:
        print("✓ All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("1. Generate prompts: python data_loader.py")
        print("2. Run a test experiment: bash run_single.sh falcon-7b xsum --baseline")
        print("3. Or run all experiments: bash run_experiments.sh")
    else:
        print("✗ Some tests failed. Please fix the issues before running experiments.")
        print("\nCommon fixes:")
        print("1. Install missing packages: pip install -r requirements.txt")
        print("2. Create cache directories if needed")
        print("3. Ensure GPU drivers are properly installed")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
