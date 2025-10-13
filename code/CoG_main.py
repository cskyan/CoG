import json
import argparse
from SPARQLWrapper import SPARQLWrapper, JSON
import time 
import copy
import re
import sys
import os
import random
from CoG_func import *

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='运行基于LLM的知识图谱查询引擎 (多线程版)')
    parser.add_argument('--json_path', type=str, default=' ', help='包含问题和主题实体的JSON文件路径')
    parser.add_argument('--api_key', type=str, default=DEFAULT_API_KEY, help='OpenAI API Key')
    parser.add_argument('--sparql_endpoint', type=str, default=SPARQL_ENDPOINT, help='SPARQL端点URL')
    parser.add_argument('--output_jsonl', type=str, default=' ', help='用于存储最终结果的JSONL文件路径')
    parser.add_argument('--adaptive_width', default=False, help='启用自适应宽度剪枝模式，让LLM自行决定返回关系的数量。')
    parser.add_argument('--num_workers', type=int, default=10, help='同时处理问题的线程数量')
    args = parser.parse_args()

    if 'webqsp' in args.json_path.lower():
        question_string = "RawQuestion"
    else:
        question_string = "question"
    print(COLOR_YELLOW + f"--- 根据文件名，自动设置问题键为: '{question_string}' ---" + COLOR_END)

    if not __import__('os').path.exists(args.json_path):
        print(f"示例文件 '{args.json_path}' 不存在，正在创建一个...")
        sample_data = [{"question": "Which college did the mayor of the capital of California graduate from?","topic_entity": {"m.01j4k": "California"}}]
        with open(args.json_path, 'w', encoding='utf-8') as f: json.dump(sample_data, f, indent=4)

    if args.api_key == "YOUR_API_KEY_HERE" or not args.sparql_endpoint:
        print(COLOR_RED + "错误: 请通过 --api_key 和 --sparql_endpoint 参数提供您的配置，或在代码中修改默认值。" + COLOR_END)
    else:

        answered_questions = set()
        if os.path.exists(args.output_jsonl):
            print(COLOR_YELLOW + f"发现已存在的结果文件: {args.output_jsonl}，将进行断点续传。" + COLOR_END)
            with open(args.output_jsonl, 'r', encoding='utf-8') as f_in:
                for line in f_in:
                    try:
                        data = json.loads(line)
                        if question_string in data:
                            answered_questions.add(data[question_string])
                    except json.JSONDecodeError:
                        continue 
            print(f"已加载 {len(answered_questions)} 个已完成的问题。")
        try:
            with open(args.json_path, 'r', encoding='utf-8') as f:
                full_dataset = json.load(f)
            random_length = 1000
            if len(full_dataset) > random_length:
                full_dataset = random.sample(full_dataset, random_length)
            questions_to_process = [
                item for item in full_dataset 
                if item.get(question_string) not in answered_questions
            ]
            
            if not questions_to_process:
                print(COLOR_GREEN + "所有问题均已处理完毕！程序结束。" + COLOR_END)
                all_stats = []
                if os.path.exists(args.output_jsonl):
                    with open(args.output_jsonl, 'r', encoding='utf-8') as f_stats:
                        for line in f_stats:
                            try:
                                stats_data = json.loads(line)
                                results_obj = json.loads(stats_data.get('results', '{}'))
                                if 'stats' in results_obj:
                                    all_stats.append(results_obj['stats'])
                            except:
                                continue
            else:
                print(COLOR_YELLOW + f"--- INFO: 共有 {len(questions_to_process)} / {len(full_dataset)} 个新问题待处理 ---" + COLOR_END)
                all_stats = []

            with ThreadPoolExecutor(max_workers=args.num_workers) as executor:

                future_to_item = {
                    executor.submit(process_single_question, item, question_string, args, args.adaptive_width): item 
                    for item in questions_to_process
                }
                
    
                progress_bar = tqdm(as_completed(future_to_item), total=len(questions_to_process), desc="并行处理中")
                
                for future in progress_bar:
                    try:
                        stats = future.result() 
                        if stats:
                            all_stats.append(stats)
                    except Exception as exc:
                        item = future_to_item[future]
                        print(COLOR_RED + f"问题 '{item.get(question_string)}' 在处理时发生异常: {exc}" + COLOR_END)

      
            if all_stats:
                num_questions = len(all_stats)
                avg_duration = np.mean([s['duration'] for s in all_stats])
                avg_calls = np.mean([s['llm_calls'] for s in all_stats])
                avg_total_tokens = np.mean([s['total_tokens'] for s in all_stats])
                avg_input_tokens = np.mean([s['total_input_tokens'] for s in all_stats])
                avg_output_tokens = np.mean([s['total_output_tokens'] for s in all_stats])
                avg_normal_entities = np.mean([s.get('explored_normal_entities', 0) for s in all_stats])
                avg_cvt_nodes = np.mean([s.get('explored_cvt_nodes', 0) for s in all_stats])
                avg_total_nodes = np.mean([s.get('total_explored_nodes', 0) for s in all_stats])
                avg_depth = np.mean([s.get('effective_depth', 0) for s in all_stats])
                print(COLOR_GREEN + "\n\n" + "="*20 + " 最终统计报告 " + "="*20 + COLOR_END)
                print(COLOR_GREEN + f"已处理问题总数 (本次运行+历史): {num_questions}" + COLOR_END)
                print(COLOR_GREEN + f"平均用时: {avg_duration:.2f} 秒 / 问题" + COLOR_END)
                print(COLOR_GREEN + f"平均LLM调用次数: {avg_calls:.2f} 次 / 问题" + COLOR_END)
                print(COLOR_GREEN + f"平均Token消耗: {avg_total_tokens:.2f} / 问题 (输入: {avg_input_tokens:.2f}, 输出: {avg_output_tokens:.2f})" + COLOR_END)
                print(COLOR_PURPLE + f"平均探索节点总数: {avg_total_nodes:.2f} / 问题" + COLOR_END)
                print(COLOR_PURPLE + f"  -> 常规实体: {avg_normal_entities:.2f} / 问题" + COLOR_END)
                print(COLOR_PURPLE + f"  -> CVT 节点: {avg_cvt_nodes:.2f} / 问题" + COLOR_END)
                print(COLOR_PURPLE + f"平均有效探索深度: {avg_depth:.2f} 步 / 问题" + COLOR_END)
                print(COLOR_GREEN + "="*55 + COLOR_END)

        except Exception as e:
            print(f"主程序发生严重错误: {e}")