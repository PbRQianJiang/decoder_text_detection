"""
实验结果汇总脚本
用于生成实验结果的汇总报告
"""

import os
import json
import argparse
from typing import Dict, List, Any
from collections import defaultdict


def load_results(results_dir: str) -> Dict[str, Any]:
    """加载所有实验结果"""
    all_results = {}
    
    if not os.path.exists(results_dir):
        print(f"Results directory {results_dir} does not exist!")
        return all_results
    
    # 遍历结果目录
    for filename in os.listdir(results_dir):
        if filename.endswith('.json') and not filename.startswith('summary'):
            filepath = os.path.join(results_dir, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    exp_name = filename.replace('.json', '')
                    all_results[exp_name] = data
            except Exception as e:
                print(f"Error loading {filepath}: {e}")
    
    return all_results


def analyze_results(all_results: Dict[str, Any]) -> Dict[str, Any]:
    """分析实验结果"""
    summary = {
        'total_experiments': len(all_results),
        'models': defaultdict(list),
        'datasets': defaultdict(list),
        'generation_configs': defaultdict(list),
        'statistics': {}
    }
    
    # 收集统计信息
    for exp_name, data in all_results.items():
        model = data.get('model', 'unknown')
        dataset = data.get('dataset', 'unknown')
        config = data.get('generation_config', {})
        results = data.get('results', [])
        
        # 记录实验
        summary['models'][model].append(exp_name)
        summary['datasets'][dataset].append(exp_name)
        
        # 分析生成配置
        config_key = json.dumps(config, sort_keys=True)
        summary['generation_configs'][config_key].append(exp_name)
        
        # 计算文本长度统计
        if results:
            human_lengths = [len(r['human_text'].split()) for r in results if 'human_text' in r]
            ai_lengths = [len(r['ai_generated'].split()) for r in results if 'ai_generated' in r]
            
            summary['statistics'][exp_name] = {
                'model': model,
                'dataset': dataset,
                'n_samples': len(results),
                'avg_human_length': sum(human_lengths) / len(human_lengths) if human_lengths else 0,
                'avg_ai_length': sum(ai_lengths) / len(ai_lengths) if ai_lengths else 0,
                'generation_config': config
            }
    
    # 转换defaultdict为dict
    summary['models'] = dict(summary['models'])
    summary['datasets'] = dict(summary['datasets'])
    summary['generation_configs'] = dict(summary['generation_configs'])
    
    return summary


def create_comparison_csv(summary: Dict[str, Any], csv_file: str):
    """创建对比CSV文件（不依赖pandas）"""
    headers = [
        'Experiment', 'Model', 'Dataset', 'Samples', 
        'Avg_Human_Length', 'Avg_AI_Length', 'Temperature', 
        'Top_p', 'Top_k', 'Beam_Size', 'Rep_Penalty', 'Sampling'
    ]
    
    rows = []
    for exp_name, stats in summary['statistics'].items():
        row = [
            exp_name,
            stats['model'],
            stats['dataset'],
            str(stats['n_samples']),
            f"{stats['avg_human_length']:.1f}",
            f"{stats['avg_ai_length']:.1f}",
            str(stats['generation_config'].get('temperature', 'N/A')),
            str(stats['generation_config'].get('top_p', 'N/A')),
            str(stats['generation_config'].get('top_k', 'N/A')),
            str(stats['generation_config'].get('num_beams', 1)),
            str(stats['generation_config'].get('repetition_penalty', 1.0)),
            str(stats['generation_config'].get('do_sample', False))
        ]
        rows.append(row)
    
    # 写入CSV文件
    with open(csv_file, 'w', encoding='utf-8') as f:
        f.write(','.join(headers) + '\n')
        for row in rows:
            f.write(','.join(row) + '\n')
    
    print(f"CSV comparison table saved to {csv_file}")


def generate_markdown_report(summary: Dict[str, Any], output_file: str):
    """生成Markdown格式的报告"""
    report = []
    
    # 标题
    report.append("# LLM Text Generation Experiment Report\n\n")
    
    # 概览
    report.append("## Overview\n\n")
    report.append(f"- **Total experiments**: {summary['total_experiments']}\n")
    report.append(f"- **Models tested**: {', '.join(summary['models'].keys())}\n")
    report.append(f"- **Datasets used**: {', '.join(summary['datasets'].keys())}\n")
    report.append(f"- **Unique configurations**: {len(summary['generation_configs'])}\n\n")
    
    # 按模型分组的结果
    report.append("## Results by Model\n\n")
    for model, experiments in summary['models'].items():
        report.append(f"### {model}\n\n")
        report.append(f"Total experiments: {len(experiments)}\n\n")
        
        # 创建该模型的表格
        model_stats = {exp: summary['statistics'][exp] 
                      for exp in experiments if exp in summary['statistics']}
        
        if model_stats:
            report.append("| Dataset | Config | Samples | Avg Length (Human/AI) |\n")
            report.append("|---------|--------|---------|----------------------|\n")
            
            for exp_name, stats in sorted(model_stats.items()):
                config = stats['generation_config']
                config_str = []
                if config.get('do_sample'):
                    config_str.append(f"T={config.get('temperature', 'N/A')}")
                if config.get('top_p'):
                    config_str.append(f"p={config['top_p']}")
                if config.get('top_k'):
                    config_str.append(f"k={config['top_k']}")
                if config.get('num_beams', 1) > 1:
                    config_str.append(f"beam={config['num_beams']}")
                if config.get('repetition_penalty', 1.0) != 1.0:
                    config_str.append(f"rep={config['repetition_penalty']}")
                if not config.get('do_sample', True):
                    config_str.append("greedy")
                
                config_display = ', '.join(config_str) if config_str else 'baseline'
                
                report.append(f"| {stats['dataset']} | {config_display} | "
                            f"{stats['n_samples']} | "
                            f"{stats['avg_human_length']:.1f}/{stats['avg_ai_length']:.1f} |\n")
        
        report.append("\n")
    
    # 按数据集分组的结果
    report.append("## Results by Dataset\n\n")
    for dataset, experiments in summary['datasets'].items():
        report.append(f"### {dataset}\n\n")
        report.append(f"Total experiments: {len(experiments)}\n")
        
        # 按模型分组显示该数据集的结果
        dataset_by_model = defaultdict(list)
        for exp in experiments:
            if exp in summary['statistics']:
                model = summary['statistics'][exp]['model']
                dataset_by_model[model].append(exp)
        
        for model, model_exps in dataset_by_model.items():
            report.append(f"- **{model}**: {len(model_exps)} experiments\n")
        
        report.append("\n")
    
    # 配置分析
    report.append("## Configuration Analysis\n\n")
    config_counts = {}
    for config_key, experiments in summary['generation_configs'].items():
        try:
            config = json.loads(config_key)
            config_name = []
            if config.get('do_sample'):
                config_name.append(f"sampling(T={config.get('temperature', 1.0)})")
            if config.get('top_p'):
                config_name.append(f"top_p={config['top_p']}")
            if config.get('top_k'):
                config_name.append(f"top_k={config['top_k']}")
            if config.get('num_beams', 1) > 1:
                config_name.append(f"beam_search({config['num_beams']})")
            if not config.get('do_sample', True):
                config_name.append("greedy")
            
            config_display = ', '.join(config_name) if config_name else 'default'
            config_counts[config_display] = len(experiments)
        except:
            config_counts['unknown'] = len(experiments)
    
    for config_name, count in sorted(config_counts.items(), key=lambda x: x[1], reverse=True):
        report.append(f"- **{config_name}**: {count} experiments\n")
    
    report.append("\n")
    
    # 保存Markdown报告
    md_file = output_file.replace('.json', '.md')
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write(''.join(report))
    print(f"Markdown report saved to {md_file}")


def print_summary_table(summary: Dict[str, Any]):
    """打印摘要表格（不依赖pandas）"""
    print("\n=== Experiment Results Summary ===")
    print(f"{'Experiment':<35} {'Model':<15} {'Dataset':<10} {'Samples':<8} {'Avg Lengths':<15}")
    print("-" * 85)
    
    for exp_name, stats in sorted(summary['statistics'].items()):
        lengths = f"{stats['avg_human_length']:.1f}/{stats['avg_ai_length']:.1f}"
        print(f"{exp_name[:34]:<35} {stats['model']:<15} {stats['dataset']:<10} {stats['n_samples']:<8} {lengths:<15}")


def main():
    parser = argparse.ArgumentParser(description='Generate summary report for experiments')
    parser.add_argument('--results_dir', type=str, default='results',
                        help='Directory containing result files')
    parser.add_argument('--output_file', type=str, default='results/summary.json',
                        help='Output file for summary')
    
    args = parser.parse_args()
    
    # 加载所有结果
    print(f"Loading results from {args.results_dir}...")
    all_results = load_results(args.results_dir)
    
    if not all_results:
        print("No results found!")
        return
    
    print(f"Loaded {len(all_results)} experiment results")
    
    # 分析结果
    summary = analyze_results(all_results)
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    # 保存汇总JSON
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Summary saved to {args.output_file}")
    
    # 创建对比表格（CSV）
    csv_file = args.output_file.replace('.json', '.csv')
    create_comparison_csv(summary, csv_file)
    
    # 生成Markdown报告
    generate_markdown_report(summary, args.output_file)
    
    # 打印摘要
    print(f"\n=== Summary ===")
    print(f"Total experiments: {summary['total_experiments']}")
    print(f"Models: {list(summary['models'].keys())}")
    print(f"Datasets: {list(summary['datasets'].keys())}")
    print(f"Unique configurations: {len(summary['generation_configs'])}")
    
    # 打印详细表格
    print_summary_table(summary)


if __name__ == "__main__":
    main()