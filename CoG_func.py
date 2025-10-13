import json
import argparse
import openai
from SPARQLWrapper import SPARQLWrapper, JSON
import time 
import copy
from sentence_transformers import SentenceTransformer
from sentence_transformers import util
import re
import sys
import os
import random

top_k_rel=20
top_n_rel=2

# SPARQL_ENDPOINT = 
# DEFAULT_API_KEY = 
similarity_model = SentenceTransformer('../models/sentence-transformers/msmarco-distilbert-base-tas-b')
def retrieve_top_docs(query, docs, model, width=70):
    query_emb = model.encode(query)
    doc_emb = model.encode(docs)
    scores = util.dot_score(query_emb, doc_emb)[0].cpu().tolist()
    doc_score_pairs = sorted(list(zip(docs, scores)), key=lambda x: x[1], reverse=True)
    top_docs = [pair[0] for pair in doc_score_pairs[:width]]
    top_scores = [pair[1] for pair in doc_score_pairs[:width]]
    return top_docs, top_scores

COLOR_YELLOW = "\033[93m"
COLOR_GREEN = "\033[92m"
COLOR_RED = "\033[91m"
COLOR_BLUE = "\033[94m"
COLOR_PURPLE = "\033[95m"
COLOR_END = "\033[0m"
# SPARQL_ENDPOINT = 
# DEFAULT_API_KEY = 
# AZURE_API_KEY = 
# siliconflow_api_key=
# AZURE_ENDPOINT = 
# AZURE_API_VERSION = 
# AZURE_DS_DEPLOYMENT_NAME = 
PRINT_IN=True
PRINT_OUT=True

def run_llm(prompt, engine_instance: 'KGQueryEngine', temperature=0.3, max_tokens=4096, openai_api_keys=DEFAULT_API_KEY, engine="gpt", print_in=PRINT_IN, print_out=PRINT_OUT, max_retries=3, context: str = "general"):

    if print_in:
        print(COLOR_GREEN + "\n--- PROMPT SENT TO LLM ---" + COLOR_END)
        print(COLOR_GREEN + prompt + COLOR_END)
        print(COLOR_GREEN + "--------------------------" + COLOR_END)
        
    for attempt in range(max_retries):
        try:
            client = None
            model_name = engine
            
  
            if 'DeepSeek-V3-0324' in engine:

                client = openai.AzureOpenAI(
                    api_key=AZURE_API_KEY,
                    azure_endpoint=AZURE_ENDPOINT,
                    api_version=AZURE_API_VERSION
                )
       
                model_name = AZURE_DS_DEPLOYMENT_NAME
            elif 'deepseek-chat' in engine:
   
                if openai_api_keys == "YOUR_API_KEY_HERE":
                    raise ValueError("请提供有效的OpenAI API Key。")
                client = openai.OpenAI(api_key=openai_api_keys, base_url="https://api.openai-proxy.org/v1")
         
            elif 'qiniukimi' in engine:
                model_name='kimi-k2'

                if openai_api_keys == "YOUR_API_KEY_HERE":
                    raise ValueError("请提供有效的OpenAI API Key。")
                client = openai.OpenAI(api_key=siliconflow_api_key, base_url="https://openai.qiniu.com/v1") 
            elif 'qiniuqw235' in engine:
                model_name='qwen3-235b-a22b'
       
                if openai_api_keys == "YOUR_API_KEY_HERE":
                    raise ValueError("请提供有效的OpenAI API Key。")
                client = openai.OpenAI(api_key=siliconflow_api_key, base_url="https://openai.qiniu.com/v1") 
            elif 'qiniudsv3' in engine:
                model_name='deepseek-v3'
          
                if openai_api_keys == "YOUR_API_KEY_HERE":
                    raise ValueError("请提供有效的OpenAI API Key。")
                client = openai.OpenAI(api_key=siliconflow_api_key, base_url="https://openai.qiniu.com/v1")  
            elif 'qiniuqwen3' in engine:
                model_name='qwen3-32b'
         
                if openai_api_keys == "YOUR_API_KEY_HERE":
                    raise ValueError("请提供有效的OpenAI API Key。")
                client = openai.OpenAI(api_key=siliconflow_api_key, base_url="https://openai.qiniu.com/v1")                 
            elif 'gpt' in engine:
           
                model_name='gpt-3.5-turbo-0125'
                if openai_api_keys == "YOUR_API_KEY_HERE":
                    raise ValueError("请提供有效的OpenAI API Key。")
                client = openai.OpenAI(api_key=openai_api_keys, base_url="https://api.openai-proxy.org/v1")

            else:
                raise ValueError(f"未知的引擎: '{engine}'. 支持 'gpt' 或 'deepseek'。")
 
    
            messages = [{"role": "system", "content": "You are an AI assistant..."},
                        {"role": "user", "content": prompt}]
            print(model_name)
            completion = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    frequency_penalty=0,
                    presence_penalty=0)
            
            result = completion.choices[0].message.content
            
         
            if engine_instance and completion.usage:
                engine_instance.current_question_stats["total_input_tokens"] += completion.usage.prompt_tokens
                engine_instance.current_question_stats["total_output_tokens"] += completion.usage.completion_tokens
                engine_instance.current_question_stats["total_tokens"] += completion.usage.total_tokens
                engine_instance.current_question_stats["llm_calls"] += 1
    
                if context == "summarize":
                    engine_instance.current_question_stats["summarize_calls"] += 1
                    engine_instance.current_question_stats["total_summarize_tokens"] += completion.usage.total_tokens
              
            if print_out:
                print(COLOR_YELLOW + "--- LLM RESPONSE ---" + COLOR_END)
                print(COLOR_YELLOW + result + COLOR_END)
                print(COLOR_YELLOW + "--------------------" + COLOR_END)
                
            token_num = engine_instance.current_question_stats["total_tokens"]
            return result, token_num

        except Exception as e:
            print(COLOR_RED + f"LLM调用时发生错误 (尝试 {attempt + 1}/{max_retries}): {e}" + COLOR_END)
            if attempt < max_retries - 1:
                time.sleep(2) 
            else:
                return f"ERROR: {e}", {}
                
    return "ERROR: Max retries reached.", {}

class KnowledgeGraph:
    def __init__(self):
 
        self.subgraphs = []

    def add_hop(self, head_relations):

        subgraph = {}
        for head_entity_id, relations_data in head_relations.items():
            node_data = relations_data.copy()
            node_data.setdefault("forward", {})
            node_data.setdefault("backward", {})
            node_data.setdefault("last_hop_connection", [])
            subgraph[head_entity_id] = node_data

            if self.subgraphs:
                last_subgraph = self.subgraphs[-1]
                for last_head_id, last_relations in last_subgraph.items():
  
                    for relation, tail_entity_objects in last_relations.get("forward", {}).items():

                        tail_entity_ids = [e['id'] for e in tail_entity_objects]
                        if head_entity_id in tail_entity_ids:
                            subgraph[head_entity_id]["last_hop_connection"].append({
                                "head": last_head_id,
                                "relation": relation,
                                "direction": "forward"
                            })

                    for relation, head_entity_objects in last_relations.get("backward", {}).items():
                        head_entity_ids = [e['id'] for e in head_entity_objects]
                        if head_entity_id in head_entity_ids:
                            subgraph[head_entity_id]["last_hop_connection"].append({
                                "head": last_head_id,
                                "relation": relation,
                                "direction": "backward"
                            })
        self.subgraphs.append(subgraph)
   

    def update_subgraph(self, hop_index, head_entity, direction, relation, entities):

        if hop_index >= len(self.subgraphs):
            raise ValueError("Hop index out of range")
        if direction not in ["forward", "backward"]:
            raise ValueError("Direction must be 'forward' or 'backward'")
        subgraph = self.subgraphs[hop_index]
        if head_entity not in subgraph:
            subgraph[head_entity] = {"forward": {}, "backward": {}, "last_hop_connection": []}
        subgraph[head_entity][direction][relation] = entities

    def get_inference_path(self, final_head, final_relation, final_tail, final_direction="forward"):

        path = [f"{final_head} --{final_relation}--> {final_tail}" if final_direction == "forward" else f"{final_tail} --{final_relation}--> {final_head}"]
        current_head = final_head if final_direction == "forward" else final_tail
        
        while True:
            found = False
            for hop_index in range(len(self.subgraphs) - 1, -1, -1):
                subgraph = self.subgraphs[hop_index]
                if current_head in subgraph and "last_hop_connection" in subgraph[current_head]:
                    for last_hop in subgraph[current_head]["last_hop_connection"]:
                        last_hop_head = last_hop["head"]
                        last_hop_relation = last_hop["relation"]
                        last_hop_direction = last_hop["direction"]
                        if last_hop_direction == "forward":
                            path.append(f"{last_hop_head} --{last_hop_relation}--> {current_head}")
                        else:
                            path.append(f"{current_head} --{last_hop_relation}--> {last_hop_head}")
                        current_head = last_hop_head
                        found = True
                    current_entity = next((item for item in subgraph if current_head in item), None)
                    if found and current_entity and not current_entity[current_head]["last_hop_connection"]:
                        return path[::-1]
                    break
            if not found:
                break
        
        return path[::-1]

    def get_subgraphs(self):

        return self.subgraphs

    def generate_prompt_for_llm(self, question, topic_entity, inference_path=None, expected_property=None):

        path_str = "\n推理路径: " + " -> ".join(inference_path) if inference_path else ""
        prompt = f"Answer the question based on the knowledge graph:{path_str}\nQuestion: {question}\nTopic Entity: {topic_entity}"
        if expected_property:
            prompt += f"\nExpected Property: {expected_property}"
        return prompt


class Memory:
    def __init__(self, question, topic_entities, parallel_plan):

        self.question = question
        self.topic_entities = topic_entities 
        

        self.task_flows = {}
        for entity_name, task_chain in parallel_plan.items():

            processed_task_chain = []
            for task in task_chain:
                if isinstance(task, dict):
                    task.setdefault('type', 'exploration')
                    if 'hint' in task and 'task_intent' not in task['hint']:
                        task['hint']['task_intent'] = 'find_entity'
                    processed_task_chain.append(task)

            self.task_flows[entity_name] = {
                "tasks": processed_task_chain,
                "current_task_index": 0,
                "answers_per_step": [], 
                "status": "in_progress" 
            }

    def get_next_task(self):

        for entity_name, flow_data in self.task_flows.items():
            if flow_data["status"] == "in_progress":
                task_index = flow_data["current_task_index"]
                if task_index < len(flow_data["tasks"]):
                    return entity_name, task_index, flow_data["tasks"][task_index]
        return None, None, None # 所有任务都完成了

    def get_start_entities_for_task(self, entity_name: str, task_index: int):

        if entity_name not in self.task_flows:
            return []
            
        flow_data = self.task_flows[entity_name]
        if task_index == 0:
  
            entity_id = self.topic_entities.get(entity_name)
            return [{'id': entity_id, 'name': entity_name}] if entity_id else []
        else:
   
            if task_index - 1 < len(flow_data["answers_per_step"]):
                return flow_data["answers_per_step"][task_index - 1]
            return []

    def complete_task_and_move_to_next(self, entity_name: str, answer_entities: list):

        if entity_name in self.task_flows:
            flow_data = self.task_flows[entity_name]
            flow_data["answers_per_step"].append(answer_entities)
            flow_data["current_task_index"] += 1
            
            answer_names = [e.get('name', e.get('id')) for e in answer_entities]
            if flow_data["current_task_index"] >= len(flow_data["tasks"]):
                flow_data["status"] = "completed"
    def fail_task(self, entity_name: str, task_index: int):

        if entity_name in self.task_flows:
            flow_data = self.task_flows[entity_name]
            flow_data["status"] = "failed"
            flow_data["failed_at_index"] = task_index
            
            task_description = flow_data["tasks"][task_index].get('task', 'N/A')
        else:
            print(COLOR_RED + f"错误: 尝试标记一个不存在的任务流 '{entity_name}' 为失败。" + COLOR_END)
            
    def get_final_results(self):

        final_results = {}
        for entity_name, flow_data in self.task_flows.items():
            if flow_data["status"] == "completed" and flow_data["answers_per_step"]:
                final_answer_entities = flow_data["answers_per_step"][-1]
                final_results[entity_name] = [e.get('name', e.get('id')) for e in final_answer_entities]
        return final_results

    def create_snapshot(self):

        return copy.deepcopy(self)

    def update_plan(self, failed_entity_name: str, new_task_chain: list):

        if failed_entity_name in self.task_flows:
            flow_data = self.task_flows[failed_entity_name]

            completed_tasks = flow_data["tasks"][:flow_data["current_task_index"]]
            
    
            flow_data["tasks"] = completed_tasks + new_task_chain
            
 
            flow_data["status"] = "in_progress"


    def get_linear_summary(self) -> str:
 
        path_summary_parts = []
        
        step_counter = 1
        
       
        for entity_name in sorted(self.task_flows.keys()):
            flow_data = self.task_flows[entity_name]
            
      
            if flow_data["status"] == "in_progress" and flow_data["current_task_index"] == 0:
                continue
                
            path_summary_parts.append(f"\n--- Reasoning for Topic Entity: {entity_name} ---")
            
            for i, task in enumerate(flow_data["tasks"]):

                if i < flow_data["current_task_index"]:
                    answer_entities = flow_data["answers_per_step"][i]
                    answer_names = [e.get('name', e.get('id')) for e in answer_entities]
       
                    answer_str = str(answer_names)
                    path_summary_parts.append(f"Step {step_counter}: {task.get('task')} -> Answer: {answer_str}")
                    step_counter += 1

            if flow_data["status"] == "failed":
                 failed_task_index = flow_data.get("failed_at_index", flow_data["current_task_index"])
                 failed_task = flow_data["tasks"][failed_task_index]
                 path_summary_parts.append(f"Step {step_counter}: {failed_task.get('task')} -> FAILED")
                 step_counter += 1

        return "\n".join(path_summary_parts)
 
class KGInteractionModule:
    def __init__(self, endpoint_url):
        self.sparql_endpoint = SPARQLWrapper(endpoint_url)
        self.sparql_endpoint.setReturnFormat(JSON)
        self.templates = {
            "head_relations": "PREFIX ns: <http://rdf.freebase.com/ns/> SELECT DISTINCT ?relation WHERE { ns:%s ?relation ?x . }",
            "tail_relations": "PREFIX ns: <http://rdf.freebase.com/ns/> SELECT DISTINCT ?relation WHERE { ?x ?relation ns:%s . }",
            "tail_entities": "PREFIX ns: <http://rdf.freebase.com/ns/> SELECT DISTINCT ?tailEntity WHERE { ns:%s ns:%s ?tailEntity . } ",
            "head_entities": "PREFIX ns: <http://rdf.freebase.com/ns/> SELECT DISTINCT ?headEntity WHERE { ?headEntity ns:%s ns:%s . }",
            "id_to_name": "PREFIX ns: <http://rdf.freebase.com/ns/> SELECT DISTINCT ?name WHERE { ns:%s ns:type.object.name ?name . FILTER(lang(?name) = 'en') }",
            "id_to_type": "PREFIX ns: <http://rdf.freebase.com/ns/> SELECT DISTINCT ?type WHERE { ns:%s ns:type.object.type ?type . }"
      
        }
        self.entity_name_to_id = {}  
        self.subquestion_status = {} 
    def _execute_query(self, query):
        try:
            self.sparql_endpoint.setQuery(query)
            return self.sparql_endpoint.query().convert()["results"]["bindings"]
        except Exception as e:
            print(COLOR_RED + f"SPARQL查询失败: {e}\n查询语句: {query}" + COLOR_END)
            return []
    



    def get_entities_from_relation_batch(self, start_entity_ids: list, relation: str, is_forward: bool):
        """
        (新增) 使用 VALUES 子句批量查询多个起点实体。
        """
        if not start_entity_ids:
            return {} 
        values_clause = "VALUES ?startNode { " + " ".join([f"ns:{eid}" for eid in start_entity_ids]) + " }"
        
        key = 'tailEntity' if is_forward else 'headEntity'
      
        if is_forward:
            query = f"PREFIX ns: <http://rdf.freebase.com/ns/> SELECT DISTINCT ?startNode ?tailEntity WHERE {{ {values_clause} ?startNode ns:{relation} ?tailEntity . }}"
        else:
            query = f"PREFIX ns: <http://rdf.freebase.com/ns/> SELECT DISTINCT ?startNode ?headEntity WHERE {{ {values_clause} ?headEntity ns:{relation} ?startNode . }}"

        results = self._execute_query(query)
        
        output_map = {eid: [] for eid in start_entity_ids}
        result_key = 'tailEntity' if is_forward else 'headEntity'
        
        for res in results:
            start_node_id = res['startNode']['value'].replace("http://rdf.freebase.com/ns/", "")
            end_node_id = res[result_key]['value'].replace("http://rdf.freebase.com/ns/", "")
            output_map[start_node_id].append(end_node_id)
            
        return output_map

    def get_relations_of_entity(self, entity_id: str):
        query_fwd = self.templates["head_relations"] % entity_id
        results_fwd = self._execute_query(query_fwd)
        fwd_relations = [res['relation']['value'].replace("http://rdf.freebase.com/ns/", "") for res in results_fwd]
        query_bwd = self.templates["tail_relations"] % entity_id
        results_bwd = self._execute_query(query_bwd)
        bwd_relations = [res['relation']['value'].replace("http://rdf.freebase.com/ns/", "") for res in results_bwd]
        return {"forward": list(set(fwd_relations)), "backward": list(set(bwd_relations))}

    def get_entities_from_relation(self, start_entity_id: str, relation: str, is_forward: bool):
        key = 'tailEntity' if is_forward else 'headEntity'
        template_key = "tail_entities" if is_forward else "head_entities"
        query = self.templates[template_key] % (start_entity_id, relation) if is_forward else self.templates[template_key] % (relation, start_entity_id)
        results = self._execute_query(query)
        return [res[key]['value'].replace("http://rdf.freebase.com/ns/", "") for res in results]


    def get_entity_name(self, entity_id: str) -> tuple[str, bool]:
  
        query_name = self.templates["id_to_name"] % entity_id
        results_name = self._execute_query(query_name)
        
        if results_name:
        
            name = results_name[0]['name']['value']
            self.entity_name_to_id[name] = entity_id
            return name, False
        query_type = self.templates["id_to_type"] % entity_id
        results_type = self._execute_query(query_type)
        
        if results_type:
            type_uri = results_type[0]['type']['value']
            type_name = type_uri.split('/')[-1].split('.')[-1]
    
            combined_name = f"{type_name}_{entity_id}"
            self.entity_name_to_id[combined_name] = entity_id
            return combined_name, True 
        return entity_id, False





class KGQueryEngine:
    def __init__(self, api_key, sparql_endpoint,adaptive_width=False):
        if not sparql_endpoint: raise ValueError("SPARQL_ENDPOINT必须提供！")
        self.api_key = api_key
        self.kg_interaction_module = KGInteractionModule(sparql_endpoint)
        self.current_question_stats = {} 

        self.entity_name_cache = {}
        self.cvt_was_triggered_this_step = False

        self.cvt_decision_cache = {} 
        self.adaptive_width_mode = adaptive_width
   
    def _reset_stats(self):
   
        self.current_question_stats = {
            "llm_calls": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_tokens": 0,
            "start_time": time.time(),
            "end_time": 0,
            "duration": 0,
             "summarize_calls": 0,
            "total_summarize_tokens": 0,
            "explored_normal_entities": 0,
            "explored_cvt_nodes": 0,
            "total_explored_nodes": 0,
            "effective_depth": 0
        }

    def get_entity_name_with_cache(self, entity_id: str) -> tuple[str, bool]:
      
        if entity_id in self.entity_name_cache:
            return self.entity_name_cache[entity_id]
    
        name, is_cvt = self.kg_interaction_module.get_entity_name(entity_id)

        result_tuple = (name, is_cvt)
        self.entity_name_cache[entity_id] = result_tuple
        
        return result_tuple


    def execute_query(self, question, topic_entity):

  
        self.entity_name_cache.clear()
        self.cvt_decision_cache.clear()
        self._reset_stats()
        total_effective_steps = 0
 
        topic_entity_names = list(topic_entity.values())

        parallel_plan = generate_subquestions(question, topic_entity_names, self.api_key,self)
        
        if not parallel_plan or not isinstance(parallel_plan, dict):

            return {"error": "Initial parallel planning failed."}

        topic_entity_name_to_id_map = {name: id for id, name in topic_entity.items()}
        memory = Memory(question, topic_entity_name_to_id_map, parallel_plan)


        while True:
            entity_name, task_index, current_task = memory.get_next_task()
            
            if not current_task:

                break
            
            task_description = current_task.get('task', '未定义任务')

            dependency_entities = memory.get_start_entities_for_task(entity_name, task_index)

            num_start_entities = len(dependency_entities)
            self.current_question_stats["explored_normal_entities"] += num_start_entities
    
            self.current_question_stats["total_explored_nodes"] += num_start_entities




            
            task_failed = not dependency_entities
            if task_failed:
                print(COLOR_RED + f"失败: 任务流 '{entity_name}' 步骤 {task_index + 1} 无法获取起点实体。" + COLOR_END)

            if not task_failed:

                initial_hop_graph = KnowledgeGraph()
                for e in dependency_entities:
                    name, _ = self.get_entity_name_with_cache(e['id'])
                    e['name'] = name
                initial_hop_graph.add_hop({e['id']: {'name': e['name'], 'forward': {}, 'backward': {}} for e in dependency_entities})

                subgraph_with_relations = explore_and_prune_relations(
                    initial_hop_graph,
                    dependency_entities, 
                    question, 
                    current_task, 
                    self.kg_interaction_module, 
                    self.api_key, 
                    self, 
                    similarity_model,
                    adaptive_width=self.adaptive_width_mode
                )
                
                if subgraph_with_relations is not None and subgraph_with_relations.subgraphs:
                    exploration_subgraph = explore_all_entities(subgraph_with_relations, question, current_task, self.kg_interaction_module, self)
                    
                    evaluation = summarize_and_evaluate(dependency_entities, question, current_task, exploration_subgraph, self.api_key, self)
                    
          
                    if evaluation.get("sufficient") and evaluation.get("answer_entities"):
                        memory.complete_task_and_move_to_next(entity_name, evaluation["answer_entities"])
                    else:
                        task_failed = True 
                        print(COLOR_RED + f"任务流 '{entity_name}' 步骤 {task_index + 1} 评估失败。LLM理由: {evaluation.get('reasoning')}" + COLOR_END)
                else:
                    task_failed = True
                    print(COLOR_RED + "关系探索与剪枝阶段未能返回有效的子图或关系。" + COLOR_END)

                if self.cvt_was_triggered_this_step:
                    total_effective_steps += 1

                    self.cvt_was_triggered_this_step = False 
     
            if task_failed:
            
                memory.fail_task(entity_name, task_index)
        
                continue


        final_answer_obj = generate_final_answer(memory, self.api_key,self)
 
        for entity_name, flow_data in memory.task_flows.items():
            if flow_data["status"] == "completed":
    
                total_effective_steps += len(flow_data["tasks"])
            elif flow_data["status"] == "failed":
 
                failed_index = flow_data.get("failed_at_index", flow_data["current_task_index"])
                total_effective_steps += (failed_index + 1)
        

        self.current_question_stats["effective_depth"] = total_effective_steps


        self.current_question_stats["end_time"] = time.time()
        self.current_question_stats["duration"] = self.current_question_stats["end_time"] - self.current_question_stats["start_time"]
        
        print(COLOR_GREEN + "\n--- 最终答案 ---" + COLOR_END)
        print(json.dumps(final_answer_obj, indent=2, ensure_ascii=False))
        

        stats = self.current_question_stats
        print(COLOR_PURPLE + "\n--- 单次查询统计 ---" + COLOR_END)
        print(COLOR_PURPLE + f"  -> 总用时: {stats['duration']:.2f} 秒" + COLOR_END)
        print(COLOR_PURPLE + f"  -> LLM调用次数: {stats['llm_calls']}" + COLOR_END)
        print(COLOR_PURPLE + f"  -> Token总消耗: {stats['total_tokens']} (输入: {stats['total_input_tokens']}, 输出: {stats['total_output_tokens']})" + COLOR_END)
        
        print(COLOR_GREEN + "--- 推理结束 ---" + COLOR_END)
        

        final_answer_obj['stats'] = self.current_question_stats
        return final_answer_obj

def generate_subquestions(question: str, topic_entities_names: list, api_key: str, engine_instance: 'KGQueryEngine'):
    topic_entities_str = json.dumps(topic_entities_names)
    prompt = f"""You are an expert AI reasoning planner for knowledge graphs. Your task is to analyze a complex question and generate a complete, executable, parallel query plan.

**YOUR THOUGHT PROCESS (Follow these steps meticulously):**

1.  **Analyze the Question**: Identify all entities and the logical relationships between them.
2.  **Predict the FULL Reasoning Path (Thinking CoT)**: First, construct the **complete, end-to-end reasoning path** that connects all entities and constraints to the final answer. This path should be logically perfect, like a database query plan.
3.  **Select ROBUST Starting Entities**:
    - **Your Goal**: To create a robust, parallel plan that is resilient to knowledge graph imperfections.
    - **Principle**: It's often better to start explorations from multiple concrete entities in parallel and join the results later, rather than creating a single, long, fragile chain.
    - **Action**: From the `Topic Entities`, select all entities that are **concrete and specific** to serve as starting points for parallel task flows.
    - **DO NOT select** entities that are:
        - **Abstract or overly broad concepts** (e.g., "Continent", "Country", "City").
        - **Constraint values that are not real-world things** (e.g., "Bachelor's degree", "UTC-05:00", "1993").
        - Entities **not explicitly mentioned** in the user's question text.
4.  **Generate the Parallel Plan**: Create the final JSON output. The keys of the `plan` object MUST be the robust starting entities you selected. Each entity will have its own short, independent task chain. The logical connections from your `thinking_cot` will be implicitly resolved in the final answering stage.

--- DIVERSE EXAMPLES ---

**Example 1: Two concrete CORE entities -> Parallel Plan**
Q:
Question: What country bordering France contains an airport that serves Nijmegen?
Topic Entities: ["France", "Nijmegen"]
A:
{{
  "thinking_cot": "'France' - borders_with -> ?Country - contains -> ?Airport - serves -> 'Nijmegen'",
  "plan": {{
    "France": [
      {{
        "task": "Q1: Find all countries that border France.",
        "hint": {{"relation_contains": ["borders", "adjoins", "neighboring"], "answer_type": "country", "task_intent": "find_entity"}}
      }}
    ],
    "Nijmegen": [
      {{
        "task": "Q1: Find the airport that serves the city of Nijmegen.",
        "hint": {{"relation_contains": ["airport", "served_by", "serves"], "answer_type": "airport", "task_intent": "find_entity"}}
      }},
      {{
        "task": "Q2: For the airport(s) found, determine the country they are located in.",
        "hint": {{"relation_contains": ["country", "located_in", "part_of"], "answer_type": "country", "task_intent": "find_entity"}}
      }}
    ]
  }}
}}

**Example 2: One concrete CORE entity, one is a constraint -> Single Plan**
Q:
Question: Which movie directed by Steven Spielberg was released in the year 1993?
Topic Entities: ["Steven Spielberg", "1993"]
A:
{{
  "thinking_cot": "'Steven Spielberg' - directs -> ?Movie - has_release_date -> '1993'",
  "plan": {{
    "Steven Spielberg": [
      {{
        "task": "Q1: Find all movies directed by Steven Spielberg.",
        "hint": {{"relation_contains": ["director.film", "directed"], "answer_type": "movie", "task_intent": "find_entity"}}
      }},
      {{
        "task": "Q2: From the movies found, identify the one(s) with a 'release_date' of '1993'.",
        "hint": {{"relation_contains": ["release_date", "year"], "answer_type": "movie", "task_intent": "filter_by_property"}}
      }}
    ]
  }}
}}

**Example 3: One concrete CORE entity, others are broad/unmentioned -> Single Plan**
Q:
Question: What Central Time Zone continent do the Falkland Islands belong to?
Topic Entities: ["Falkland Islands", "Continent", "Central Time Zone"]
A:
{{
  "thinking_cot": "'Falkland Islands' - located_in -> ?Continent - has_time_zone -> 'Central Time Zone'",
  "plan": {{
    "Falkland Islands": [
      {{
        "task": "Q1: Find the continent where the Falkland Islands are located.",
        "hint": {{"relation_contains": ["continent", "located_in", "part_of"], "answer_type": "continent", "task_intent": "find_entity"}}
      }},
      {{
        "task": "Q2: From the continents found, identify the one(s) in the Central Time Zone.",
        "hint": {{"relation_contains": ["time_zone"], "answer_type": "continent", "task_intent": "filter_by_property"}}
      }}
    ]
  }}
}}

**Example 4:Simple one-Hop question

Q:
Question: what does jamaican people speak
Topic Entities: ["Jamaica"]
A:
{{
  "thinking_cot": "'Jamaica' - countries_spoken_in -> ?language",
  "plan": {{
    "Jamaica": [
      {{
        "task": "Q1: Find languages that jamaican people speak.",
        "hint": {{"relation_contains": ["countries_spoken_in", "speaking"], "answer_type": "language", "task_intent": "find_entity"}}
      }}
    ]
  }}
}}

**Example 5: One CORE entity, linear "find_entity" chain**
Q:
Question: What does the "Country Nation World Tour" concert artist have degree in?
Topic Entities: {{'Country Nation World Tour', "Bachelor's degree"}}
A:
{{
  "thinking_cot": "'Country Nation World Tour' - performed_by -> ?artist - has_education -> ?education_record - major_field_of_study -> ?field of study",
  "plan": {{
    "Country Nation World Tour": [
      {{
        "task": "Q1: Find the artist who performed in the 'Country Nation World Tour' concert.",
        "hint": {{"relation_contains": ["artist", "performer"], "answer_type": "artist", "task_intent": "find_entity"}}
      }},
      {{
        "task": "Q2: Find out what field the artist's degree is in.",
        "hint": {{"relation_contains": ["education", "college", "degree"], "answer_type": "field", "task_intent": "find_entity"}}
      }}
    ]
  }}
}}

**Example 6: Superlative query (e.g., largest, latest) -> find_entity then a single filter step**
Q:
Question: Which country in Africa has the highest population?
Topic Entities: ["Africa"]
A:
{{
  "thinking_cot": "'Africa' - contains -> ?Country - has_population -> ?Max_Population ",
  "plan": {{
    "Africa": [
      {{
        "task": "Q1: Find all countries located in the continent of Africa.",
        "hint": {{"relation_contains": ["country", "contains"], "answer_type": "country", "task_intent": "find_entity"}}
      }},
      {{
        "task": "Q2: From the list of African countries, identify the one with the highest population.",
        "hint": {{"relation_contains": ["population"], "answer_type": "country", "task_intent": "filter_by_property"}}
      }}
    ]
  }}
}}


--- YOUR TASK ---

Follow the thought process meticulously. Provide your complete response in the specified JSON format.

The question is:
Q:
Question: {question}
Topic Entities: {topic_entities_str}
A:
"""
    response, _ = run_llm(prompt=prompt, engine_instance=engine_instance, openai_api_keys=api_key)
    try:
        # 使用健壮的JSON提取逻辑
        match = re.search(r"```json\s*(\{.*?\})\s*```", response, re.DOTALL)
        if match:
            json_str = match.group(1)
        else:
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            if start_idx != -1 and end_idx != 0:
                json_str = response[start_idx:end_idx]
            else:
                raise ValueError("Response does not contain a valid JSON object.")
        
        full_plan_object = json.loads(json_str)
        
        # 验证返回的结构
        if isinstance(full_plan_object, dict) and "thinking_cot" in full_plan_object and "plan" in full_plan_object:
            executable_plan = full_plan_object["plan"]
            
            if not isinstance(executable_plan, dict):
                raise TypeError("The 'plan' key does not contain a valid JSON object.")

            # 后处理，确保所有任务都有默认值
            for entity_name, task_chain in executable_plan.items():
                for task in task_chain:
                    task.setdefault('type', 'exploration')
                    if 'hint' in task and 'task_intent' not in task['hint']:
                        task['hint']['task_intent'] = 'find_entity'
            
            print(COLOR_PURPLE + f"  -> [规划 CoT]: {full_plan_object['thinking_cot']}" + COLOR_END)
            
            # 只返回可执行的部分
            return executable_plan
            
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        print(COLOR_RED + f"解析 All-in-One 计划JSON失败: {e}" + COLOR_END)

        print(COLOR_YELLOW + f"原始响应: {response}" + COLOR_END)
    return {}


def abandon_rels(relation):
    return relation.startswith(("type.object.", "common.", "freebase.", "kg.object_profile.")) or "sameAs" in relation

def beautify_subgraph_for_llm(
    exploration_subgraph: KnowledgeGraph, 
    dependency_entities: list,
    sub_question: dict
) -> dict:

    if not exploration_subgraph or not exploration_subgraph.subgraphs:
        return {}

    start_entity_ids = {e['id'] for e in dependency_entities}
    beautiful_graph = {}
    
    start_nodes_level = exploration_subgraph.subgraphs[0]
    
    for entity_id, entity_data in start_nodes_level.items():
        if entity_id not in start_entity_ids:
            continue
            
        entity_name = entity_data.get('name', entity_id)
        

        processed_directions = {}

        for direction in ["forward", "backward"]:
            beautiful_direction_graph = {}
  
            for rel, entity_objects in entity_data.get(direction, {}).items():
        
                grouped_entities = {}
                for obj in entity_objects:
                    path_key = obj.get('cvt_path', '') 
                    grouped_entities.setdefault(path_key, []).append(obj)
                
      
                for path_key, objects in grouped_entities.items():
              
                    new_rel_key = f"{rel} -> {path_key}" if path_key else rel
                    
        
                    pure_names = [obj.get('name', obj.get('id', '')) for obj in objects]
               
                    if pure_names:
                        beautiful_direction_graph[new_rel_key] = pure_names


            if beautiful_direction_graph:
                processed_directions[direction] = beautiful_direction_graph

        if processed_directions:
            beautiful_graph[entity_name] = processed_directions
        else:
    return beautiful_graph


def explore_and_prune_relations(
    initial_hop_graph: KnowledgeGraph,
    start_entities: list, 
    question: str, 
    sub_question: dict,
    kg_module: 'KGInteractionModule', 
    api_key: str, 
    engine_instance: 'KGQueryEngine',
    similarity_model,
    top_k_similarity=top_k_rel,
    top_k_llm=5,
    adaptive_width=False
) -> KnowledgeGraph:
    mode = "批量" if len(start_entities) > 3 else "常规"
    print(COLOR_BLUE + f"\n--- 启动关系探索与剪枝 ({mode}模式) ---" + COLOR_END)
    
    if not start_entities or not initial_hop_graph.subgraphs: return initial_hop_graph
    start_entity_ids = {e['id'] for e in start_entities}
    start_entity_names = {e['name'] for e in start_entities}
    fwd_relations_set, bwd_relations_set = set(), set()
    print("  -> [1/6] 收集所有起点实体的关系...")
    for entity_id in start_entity_ids:
        rels = kg_module.get_relations_of_entity(entity_id)
        fwd_relations_set.update({rel for rel in rels.get('forward', []) if not abandon_rels(rel)})
        bwd_relations_set.update({rel for rel in rels.get('backward', []) if not abandon_rels(rel)})
    
    unique_relations = sorted(list(fwd_relations_set.union(bwd_relations_set)))
    if not unique_relations: return initial_hop_graph
    print(f"  -> 发现 {len(unique_relations)} 个唯一关系。")

    print(f"  -> [2/6] 使用目标导向的相似度模型剪枝至 top {top_k_similarity}...")
    task_description = sub_question.get('task', '')
    relation_keywords = sub_question.get('hint', {}).get('relation_contains', [])
    similarity_query = " ".join(relation_keywords).replace('_', ' ') if relation_keywords else task_description
    top_relations_by_similarity, _ = retrieve_top_docs(similarity_query, unique_relations, similarity_model, width=top_k_similarity)
    
    print("  -> [3/6] 为每个关系查找样本并构建三元组上下文...")
    relation_to_context = {}
    rel_to_owner_entities = {}
    for entity_id in start_entity_ids:
        rels = kg_module.get_relations_of_entity(entity_id)
        for rel in {r for r in rels.get('forward', []) if not abandon_rels(r)}: rel_to_owner_entities.setdefault(rel, []).append(entity_id)
        for rel in {r for r in rels.get('backward', []) if not abandon_rels(r)}: rel_to_owner_entities.setdefault(rel, []).append(entity_id)

    for rel in top_relations_by_similarity:
        found_sample = False
        owner_ids = rel_to_owner_entities.get(rel, [])
        if not owner_ids: continue
        owner_name = next((e['name'] for e in start_entities if e['id'] in owner_ids), "start_entity")
        if rel in fwd_relations_set:
            for start_id in owner_ids:
                tail_ids = kg_module.get_entities_from_relation(start_id, rel, is_forward=True)
                for tail_id in tail_ids:
                    name, is_cvt = engine_instance.get_entity_name_with_cache(tail_id)
                    if tail_id not in start_entity_ids and name not in start_entity_names:
                        end_point = f"CVT:{name.split('_')[0]}" if is_cvt else f"'{name}'"
                        triple_str = f"('{owner_name}', '{rel}', {end_point})"
                        relation_to_context[rel] = (triple_str, "forward")
                        found_sample = True
                        break
                if found_sample: break
        
        if not found_sample and rel in bwd_relations_set:
            for start_id in owner_ids:
                head_ids = kg_module.get_entities_from_relation(start_id, rel, is_forward=False)
                for head_id in head_ids:
                    name, is_cvt = engine_instance.get_entity_name_with_cache(head_id)
                    if head_id not in start_entity_ids and name not in start_entity_names:
                        start_point = f"CVT:{name.split('_')[0]}" if is_cvt else f"'{name}'"
                        triple_str = f"({start_point}, '{rel}', '{owner_name}')"
                        relation_to_context[rel] = (triple_str, "backward")
                        found_sample = True
                        break
                if found_sample: break

    print("  -> [4/6] 准备向LLM发送请求进行最终排序...")
    task_description = sub_question.get('task', '')
    hint_obj = sub_question.get('hint', {})
    answer_type = hint_obj.get('answer_type', 'unknown')
    task_intent = hint_obj.get('task_intent', 'find_entity')
    relations_with_triples_str = "\n".join([f"- {triple}" for rel, (triple, direction) in relation_to_context.items()])
    
    prompt = ""

    if adaptive_width:
        print(COLOR_PURPLE + "  -> 启用【自适应宽度】剪枝模式。" + COLOR_END)

        prompt = f"""You are a hyper-focused knowledge graph relation evaluator. Your task is to **select all and only the relations that are essential** to answer the sub-question.

**CRITICAL RULES:**
1.  **Analyze the Triple Structure**: `(head, relation, tail)`.
2.  **Strictly Adhere to Intent**:
    - If `Task Intent` is **"find_entity"**: Select relations that discover NEW, relevant entities.
    - If `Task Intent` is **"filter_by_property"**: Select ONLY the relation that connects to the specific property value.
3.  **BE SELECTIVE**: Do not just rank the relations. You must decide which ones are **truly necessary**. It is better to return an empty list than to include an irrelevant relation.
4.  **Strict JSON Output**: Return a JSON **list of the essential relation name strings**. 

--- EXAMPLE (find_entity) ---
- Sub-Question: "Find countries that trade with China."
- Candidate Triples:
- (CVT:imports, '...exported_to', 'China')
- ('China', '...imported_from', CVT:imports)
- ('China', '...capital', 'Beijing')
- **Correct Output (selected relations):**
[
  "location.imports_and_exports.exported_to",
  "location.imports_and_exports.imported_from"
]

--- EXAMPLE (filter_by_property) ---
- Sub-Question: "From the movies found, identify the one(s) with a 'release_date' of '1993'."
- Candidate Triples:
- ('Jurassic Park', 'film.film.release_date', CVT:dated)
- ('Jurassic Park', 'film.film.country', 'USA')
- **Correct Output (selected relations):**
[
  "film.film.release_date"
]

--- YOUR TASK ---
From the candidate triples, select ONLY the essential relations.

**CONTEXT:**
- **Current Sub-Question:** "{task_description}"
- **Task Intent:** **"{task_intent}"**
- **Final Answer Type for this step:** "{answer_type}"

**Candidate Triples to Evaluate:**
{relations_with_triples_str}

**Your JSON Output (a list of essential relation strings):**
"""
    else:
        print(COLOR_PURPLE + "  -> 启用【固定宽度】剪枝模式。" + COLOR_END)
    
        if task_intent == 'find_entity':
            print(COLOR_PURPLE + "  -> 检测到任务意图: 'find_entity'。使用探索型Prompt。" + COLOR_END)
            relation_keywords = hint_obj.get('relation_contains', [])
            
            prompt = f"""You are a hyper-focused knowledge graph relation evaluator. Your task is to re-rank relations to discover **NEW entities**, using all available context.

    **CRITICAL RULES:**
    1.  **Analyze the Triple Structure**: `(head, relation, tail)`. Understand the direction.
    2.  **Use the `Relation Hint` wisely**: The hint provides useful keywords, but it may not be perfect. The best answer **MUST** come from the `Candidate Triples`.
    3.  **Match Intent & Direction**: Choose relations where the triple structure logically helps answer the sub-question.
    4.  **Strict JSON Output**: Return a JSON **list of the top {top_k_llm} relation name strings**, ranked from most to least relevant.
    5.  **CVT**:... (e.g., `CVT:dated`) represents an intermediate node in the knowledge graph.
    --- DIVERSE EXAMPLES ---

    **Example 1**
    - **Sub-Question:** "Q1: Find attractions in Downtown Sacramento."
    - **Final Answer Type for this step:** "attraction"
    - **Relation Hint:** ['attraction', 'place_to_visit', 'thing_to_do']
    - Candidate Triples:
    - ('Sacramento', 'location.location.contains', 'Tower Bridge')
    - ('Sacramento', 'travel.travel_destination.tourist_attractions', 'Folsom Lake')
    - ('Sacramento Film and Music Festival', 'film.film_festival.location', 'Sacramento')
    - **Correct Output (a ranked list of relations):**
    [
    "travel.travel_destination.tourist_attractions",
    "location.location.contains",
    "film.film_festival.location"
    ]

    **Example 2: Hint is general, requires combining relations**
    - Sub-Question: "Find countries that trade with China."
    - Relation Hint: ["trade", "export", "import"]
    - Candidate Triples:
    - (CVT:imports, 'location.imports_and_exports.exported_to', 'China')
    - ('China', 'location.imports_and_exports.imported_from', CVT:imports)
    - **Correct Output (a ranked list of relations):**
    [
    "location.imports_and_exports.exported_to",
    "location.imports_and_exports.imported_from"
    ]

    --- YOUR TASK ---
    Re-rank the relations from the provided candidate triples.

    **CONTEXT:**
    - **Current Sub-Question:** "{task_description}"
    - **Final Answer Type for this step:** "{answer_type}"
    - **Relation Hint:** {relation_keywords}
    **Candidate Triples to Evaluate (representing relations):**
    {relations_with_triples_str}

    **Your JSON Output:**
    """

        else:
            print(COLOR_PURPLE + "  -> 检测到任务意图: 'filter_by_property'。使用【新版-排序型】筛选Prompt。" + COLOR_END)

            property_value_match = re.search(r"of '([^']*)'|was '([^']*)'|is '([^']*)'|with a '([^']*)' of '([^']*)'", task_description)
            property_value = "the specified property"
            if property_value_match:

                property_value = next((g for g in property_value_match.groups() if g is not None), "the specified property")

            prompt = f"""You are a hyper-analytical knowledge graph relation evaluator. Your task is to re-rank relations based on their ability to **VERIFY a specific property** of a starting entity.

        **CRITICAL RULES:**
        1.  **PRIORITIZE THE VERIFYING RELATION**: The relation that most directly connects a starting entity to the `Property value to find` **MUST be ranked highest**.
        2.  **Analyze the Triple Structure**: `(head, relation, tail)`. The tail of the triple is the most important clue for filtering.
        3.  **Include Contextual Relations**: After the primary verifying relation, you can include other relations that might provide useful context, but rank them lower.
        4.  **Strict JSON Output**: Return a JSON **list of the top {top_k_llm} relation name strings**, ranked from most to least relevant.
        5.  **CVT**:... (e.g., `CVT:dated`) represents an intermediate node in the knowledge graph.

        --- DIVERSE EXAMPLES ---

        **Example 1: Prioritizing the exact date relation**
        - Sub-Question: "From the movies found, identify the one(s) with a 'release_date' of '1993'."
        - Property to find: "'1993'"
        - Candidate Triples:
        - ('Jurassic Park', 'film.film.release_date', CVT:dated)
        - ('Jurassic Park', 'film.film.country', 'USA')
        - ('Jurassic Park', 'film.film.genre', 'Science Fiction')
        - **Correct Output (a ranked list of relations):**
        [
        "film.film.release_date",
        "film.film.genre",
        "film.film.country"
        ]

        **Example 2: Prioritizing the exact language relation**
        - Sub-Question: "From the countries found, which one has the official language 'German Language'?"
        - Property to find: "'German Language'"
        - Candidate Triples:
        - ('Germany', 'location.country.official_language', 'German Language')
        - ('Germany', 'location.country.capital', 'Berlin')
        - ('Germany', 'location.location.containedby', 'Europe')
        - **Correct Output (a ranked list of relations):**
        [
        "location.country.official_language",
        "location.country.capital",
        "location.location.containedby"
        ]

        --- YOUR TASK ---
        Re-rank the relations from the candidate triples, prioritizing the one that verifies the required property.

        **CONTEXT:**
        - **Current Sub-Question:** "{task_description}"
        - **Property value to find:** **"{property_value}"**

        **Candidate Triples to Evaluate:**
        {relations_with_triples_str}

        **Your JSON Output (a ranked list of up to {top_k_llm} relation strings):**
        """

        if not prompt:
            print(COLOR_RED + f"错误: 未知的任务意图 '{task_intent}'，无法选择Prompt。" + COLOR_END)
            return initial_hop_graph



    response_raw, _ = run_llm(prompt=prompt, engine_instance=engine_instance, openai_api_keys=api_key)



    final_ranked_relations = []
    
    try:

        start_idx = response_raw.find('[')
        end_idx = response_raw.rfind(']') + 1
        if start_idx == -1 or end_idx == 0:

             raise ValueError("Response does not contain a valid JSON list.")
        
        json_str = response_raw[start_idx:end_idx].strip()
        ranked_list = json.loads(json_str)

        if not isinstance(ranked_list, list):

            raise TypeError("Parsed JSON is not a list as expected.")
        

        valid_candidates = set(relation_to_context.keys())
        final_ranked_relations = [rel for rel in ranked_list if rel in valid_candidates]
        print(COLOR_GREEN + f"  -> [5/6] LLM排序成功。返回的Top关系: {final_ranked_relations}" + COLOR_END)

    except (json.JSONDecodeError, ValueError, TypeError) as e:
        print(COLOR_YELLOW + f"  -> [5/6] ❌ 初步解析LLM排序响应失败: {e}。启动自愈..." + COLOR_END)
        print(COLOR_YELLOW + f"  -> 原始错误响应: {response_raw}" + COLOR_END)
        

        valid_candidates_list = list(relation_to_context.keys())
        
        recover_prompt = f"""You are a response correction assistant. Your task is to extract a valid, ranked list of relation strings from a previous, poorly formatted AI response.

**CONTEXT:**
- The original task was to re-rank a list of relations and return the top {top_k_llm} as a JSON list.
- The list of valid candidate relations from which the AI should have chosen is: {valid_candidates_list}
- The previous AI's (incorrectly formatted) response was:
---
{response_raw}
---

**YOUR TASK:**
Review the previous response. Extract the relation names it was trying to suggest and format them correctly as a JSON list.

**CRITICAL RULES:**
1.  Your output **MUST** be a valid JSON list of strings.
2.  The strings in the list **MUST** be from the provided list of valid candidates.
3.  Preserve the original order as much as possible.

**Your Correct JSON Output (a list of strings):**
"""
        repair_response, _ = run_llm(recover_prompt, engine_instance=engine_instance, openai_api_keys=api_key)
        
        try:

            start_idx = repair_response.find('[')
            end_idx = repair_response.rfind(']') + 1
            if start_idx != -1 and end_idx != 0:
                repaired_json_str = repair_response[start_idx:end_idx].strip()
                repaired_list = json.loads(repaired_json_str)
                if isinstance(repaired_list, list):
                    final_ranked_relations = [rel for rel in repaired_list if rel in valid_candidates_list]
                    print(COLOR_GREEN + f"  -> [5/6] ✅ 自愈成功！修复后的Top关系: {final_ranked_relations}" + COLOR_END)
        except Exception as repair_e:
            print(COLOR_RED + f"  -> [5/6] ❌ 自愈后解析仍然失败: {repair_e}" + COLOR_END)
    


    if not final_ranked_relations:
        return initial_hop_graph

    if not adaptive_width:
        top_relations_to_explore = final_ranked_relations[:top_n_rel]
        print(f"  -> [6/6] 将使用Top-{len(top_relations_to_explore)}关系进行双向探索并更新子图: {top_relations_to_explore}")
    else:
        top_relations_to_explore = final_ranked_relations
        print(f"  -> [6/6] 【自适应宽度】模式下，使用所有 {len(top_relations_to_explore)} 个筛选关系进行双向探索并更新子图: {top_relations_to_explore}")


    start_nodes = initial_hop_graph.subgraphs[0]
    for entity_id in start_entity_ids:
        if entity_id in start_nodes:
            for rel_name in top_relations_to_explore:

      
                if rel_name in fwd_relations_set:
                    start_nodes[entity_id].setdefault('forward', {})[rel_name] = []
                    print(f"    -> 为实体'{start_nodes[entity_id].get('name')}' 添加正向关系: {rel_name}")

                if rel_name in bwd_relations_set:
                    start_nodes[entity_id].setdefault('backward', {})[rel_name] = []
                    print(f"    -> 为实体'{start_nodes[entity_id].get('name')}' 添加反向关系: {rel_name}")
    
    return initial_hop_graph

def resolve_cvt_group_with_cached_consensus(
    cvt_list: list,
    source_relation: str,
    start_entity: dict,
    sub_question: dict,
    kg_module: 'KGInteractionModule',
    engine_instance: 'KGQueryEngine'
) -> list:
    if not cvt_list:
        return []

    sample_cvt_type = cvt_list[0]['name'].split('_')[0]
    cache_key = (source_relation, sample_cvt_type)
 
    cvt_placeholder_name = f"{sample_cvt_type}_cvt" 

    if cache_key in engine_instance.cvt_decision_cache:
        resolution_relation = engine_instance.cvt_decision_cache[cache_key]
        if not resolution_relation:
            return []
        print(COLOR_GREEN + f"  -> [CVT V12 缓存命中] 使用已缓存决策: '{resolution_relation}'" + COLOR_END)
    else:
  
        
        all_fwd_relations = set()
        all_bwd_relations = set()
        print(f"    -> 正在从 {len(cvt_list)} 个CVT中收集所有出口关系...")
        for cvt in cvt_list:
            cvt_rels = kg_module.get_relations_of_entity(cvt['id'])
            all_fwd_relations.update({r for r in cvt_rels.get('forward', []) if not abandon_rels(r)})
            all_bwd_relations.update({r for r in cvt_rels.get('backward', []) if not abandon_rels(r)})
        
        unique_exit_relations = sorted(list(all_fwd_relations.union(all_bwd_relations)))
        
        if not unique_exit_relations:
            print(COLOR_YELLOW + "    -> 警告: 所有CVT均无有效出口关系。" + COLOR_END)
            engine_instance.cvt_decision_cache[cache_key] = ""
            return []

        print(f"    -> 为 {len(unique_exit_relations)} 个唯一出口关系查找样本...")
        triples_for_llm = []
        valid_relation_candidates = set()
        start_entity_id = start_entity['id']
        start_entity_name = start_entity.get('name', start_entity_id)
        import random

        for rel in unique_exit_relations:
            found_sample = False
            for cvt in cvt_list:
           
                if rel in all_fwd_relations:
                    next_values = kg_module.get_entities_from_relation(cvt['id'], rel, is_forward=True)
                    if next_values:
                        val = random.choice(next_values)
                        is_entity = isinstance(val, str) and (val.startswith('m.') or val.startswith('g.'))
                        name = val
                        if is_entity:
                            name, _ = engine_instance.get_entity_name_with_cache(val)
                            if val == start_entity_id or name == start_entity_name: continue
                 
                        triple = f"('{cvt_placeholder_name}', '{rel}', '\"{val}\"')" if not is_entity else f"('{cvt_placeholder_name}', '{rel}', '{name}')"
                        triples_for_llm.append(triple)
                        valid_relation_candidates.add(rel)
                        found_sample = True
                        break
                if not found_sample and rel in all_bwd_relations:
                    prev_values = kg_module.get_entities_from_relation(cvt['id'], rel, is_forward=False)
                    if prev_values:
                        val = random.choice(prev_values)
                        is_entity = isinstance(val, str) and (val.startswith('m.') or val.startswith('g.'))
                        name = val
                        if is_entity:
                            name, _ = engine_instance.get_entity_name_with_cache(val)
                            if val == start_entity_id or name == start_entity_name: continue

                        triple = f"('{name}', '{rel}', '{cvt_placeholder_name}')"
                        triples_for_llm.append(triple)
                        valid_relation_candidates.add(rel)
                        found_sample = True
                        break
            if found_sample:
                continue

        if not triples_for_llm:
            print(COLOR_YELLOW + "    -> 警告: 无法为任何出口关系构建有效的三元组样本。")
            engine_instance.cvt_decision_cache[cache_key] = ""
            return []
        triples_str = "\n".join(sorted(triples_for_llm))
        task_description = sub_question.get('task', '')
        hint_obj = sub_question.get('hint', {})
        answer_type = hint_obj.get('answer_type', 'unknown')
        task_intent = hint_obj.get('task_intent', 'find_entity')

        prompt = f"""You are a specialized AI assistant that navigates knowledge graph intermediate nodes (CVTs). Your task is to select the single best **exit relation** from a CVT based on the **task intent**.

**CRITICAL RULES:**
1.  **DO NOT CHOOSE THE ARRIVING RELATION**: The relation you choose **MUST NOT** be the same as the relation we followed to get here. In this case, you **CANNOT** choose: `"{source_relation}"`. You must choose a path **leaving** the CVT from the list above.
2.  **ALWAYS OBEY THE TASK INTENT!**
    -   If `Task Intent` is **"find_entity"**: Choose the exit relation that leads to an entity that matches the `Final Answer Type`.
    -   If `Task Intent` is **"filter_by_property"**: Choose the exit relation that leads to the **property value** (e.g., a number, date, or amount) needed for filtering.
3.  **Output ONLY the chosen relation string.**

--- EXAMPLES ---
**Example 1: Intent is "find_entity", choose the ENTITY path, not the value path**
- Sub-question: "Find the country that China exports to."
- Task Intent: "find_entity"
- Final Answer Type: "country"
- Triples:
('trade_record_cvt', '...places_exported_to', 'Laos')
('trade_record_cvt', '...amount', '"23700000000.0"')
('trade_record_cvt', '...date', '"2006"')
- Reasoning:The intent is to **find a 'country' entity**. The relation `...places_exported_to` directly points to 'Laos', which is a country. `...amount` and `...date` point to property values, which are incorrect for this task.
- Correct Output: location.statistical_region.places_exported_to

**Example 2: Intent is "find_entity", prioritizing the correct ENTITY TYPE**
- Sub-question: "Find the actor who starred in the movie 'Titanic'."
- Task Intent: "find_entity"
- Final Answer Type: "actor"
- Triples:
('performance_cvt', '...performance.actor', 'Leonardo DiCaprio')
('performance_cvt', '...performance.film', 'Titanic')
- **Reasoning:** The intent is to find an **'actor'**. The relation `...performance.actor` directly points to 'Leonardo DiCaprio', which is an actor. The `...performance.film` relation points back to the movie, which is the wrong type.
- **Correct Output:** film.performance.actor

**Example 3: Intent is "filter_by_property"**
- Sub-question: "Find the country with an investment of X."
- Task Intent: "filter_by_property"
- Final Answer Type: "country"
- Triples:
('...', '...dated_money_value.amount', '"9420275577"')
('...', '...dated_money_value.source', 'World Bank')
- Reasoning: The intent is to filter by a property (investment amount). The '...amount' relation leads to the numerical value needed for this filtering task.
- Correct Output: measurement_unit.dated_money_value.amount
--- YOUR TASK ---
Based on the provided context below, select the single best exit relation from the available paths.

Example 4: Intent is "filter_by_property"
Sub-question: "Find the athlete who at some point won a 'Gold Medal'."
Task Intent: "filter_by_property"
Final Answer Type: "athlete"
Triples:
('olympic_record_cvt', '...medal_won.medal', 'Gold Medal')
('olympic_record_cvt', '...medal_won.year', '"2008"')
('olympic_record_cvt', '...medal_won.athlete', 'Michael Phelps')
Reasoning: The intent is to filter by the property 'Gold Medal'. The relation ...medal_won.medal directly leads to this property value. Even though the question contains a time-related word ("at some point"), the core filtering condition is the medal itself, not the year.
Correct Output: olympics.olympic_medal_honor.medal

**CONTEXT:**
- **Overall Sub-Question:** "{task_description}"
- **Task Intent:** **"{task_intent}"**
- **Final Answer Type for this step:** **"{answer_type}"**
- We started from '{start_entity_name}', followed '{source_relation}', and arrived at a group of CVTs.

**Available Exit Paths from the entire group of CVTs:**
{triples_str}

**Your Output (single relation string):**
"""
        response_raw, _ = run_llm(prompt=prompt, temperature=0, engine_instance=engine_instance, openai_api_keys=engine_instance.api_key)

        resolution_relation = ""
        decision_attempt1 = response_raw.strip().split('\n')[0].replace("`", "").strip()
        
        if decision_attempt1 in valid_relation_candidates:
            resolution_relation = decision_attempt1
        elif "ERROR:" in response_raw:
             print(COLOR_RED + "    -> 第一次LLM调用失败，无法进行自愈。")
        else:
 
            recover_prompt = f"""You are a response correction assistant. Your task is to extract the single, correct relation string from a previous, poorly formatted AI response.

**CONTEXT:**
- The original task was to select the best relation from a list of candidates.
- The available candidate relations were: {list(valid_relation_candidates)}
- The previous AI's response was:
---
{response_raw}
---

**YOUR TASK:**
Review the previous response and the list of valid candidates. Find the **one** candidate relation that the previous AI was trying to suggest.

**CRITICAL RULES:**
1.  You **MUST** choose one of the relations from the provided candidate list.
2.  Your output **MUST** be only that single, clean relation string, with no other text.

--- EXAMPLE ---
Example 1:
- Candidate Relations: ["award.award_honor.award_winner", "award.award_honor.ceremony"]
- Previous Response: "The best exit relation to find the artist is: award.award_honor.award_winner"
- Correct Output:
award.award_honor.award_winner

Example 2:
- Candidate Relations: ["location.administrative_division.capital", "location.administrative_division_capital_relationship.administrative_division"]
- Previous Response: "('administrative_cvt', 'location.administrative_division_capital_relationship.administrative_division', 'Distrito Nacional')"
- Correct Output:
location.administrative_division_capital_relationship.administrative_division

--- YOUR TASK ---
Extract the correct relation string now.

**Your Output (single relation string):**
"""
            
            repair_response_raw, _ = run_llm(prompt=recover_prompt, temperature=0, engine_instance=engine_instance, openai_api_keys=engine_instance.api_key)# <-- 使用元组解包
            decision_attempt2 = repair_response_raw.strip().split('\n')[0].replace("`", "").strip()
            if decision_attempt2 in valid_relation_candidates:
                resolution_relation = decision_attempt2
            elif "ERROR:" in repair_response_raw: 
                print(COLOR_RED + "    -> LLM自愈调用失败。")
            else:
  
                print(COLOR_RED + f"    -> [决策尝试 3/3] LLM自愈失败，最终响应 '{decision_attempt2}' 仍然无效。启动强制重试..." + COLOR_END)
                
                force_retry_prompt = f"""You are a highly obedient AI assistant. Your previous attempts to select a relation failed because you did not follow instructions.

    **YOUR ONLY TASK:**
    From the following list of valid relation candidates, you **MUST** select the single most relevant one for the sub-question.

    **Sub-Question:** "{task_description}"

    **List of VALID Candidate Relations:**
    {list(valid_relation_candidates)}

    **PREVIOUS FAILED ATTEMPTS (DO NOT REPEAT THESE MISTAKES):**
    1. Initial Response: "{response_raw}"
    2. Corrected Response: "{repair_response_raw}"

    **CRITICAL INSTRUCTION:**
    Your entire output MUST be ONE string, EXACTLY matching one of the items from the `List of VALID Candidate Relations`.

    **Your Output (single relation string):**
    """
                
                final_decision_raw, _ = run_llm(prompt=force_retry_prompt, temperature=0, engine_instance=engine_instance, openai_api_keys=engine_instance.api_key)
                final_decision = final_decision_raw.strip().split('\n')[0].replace("`", "").strip()
                
                if final_decision in valid_relation_candidates:
                    resolution_relation = final_decision
                else:
                    print(COLOR_RED + f"    -> 强制重试仍然失败。最终响应 '{final_decision}' 还是无效。")

    if resolution_relation:
        print(COLOR_GREEN + f"    -> ✅ [决策成功] 全局最优出口关系为: '{resolution_relation}'。已存入缓存。" + COLOR_END)
        engine_instance.cvt_decision_cache[cache_key] = resolution_relation
    else:
        print(COLOR_RED + "    -> ❌ [决策失败] 所有尝试均未能选择一个有效的关系。放弃解析此路径。" + COLOR_END)
        engine_instance.cvt_decision_cache[cache_key] = ""
        return []

    cvt_ids = [cvt['id'] for cvt in cvt_list]
    batch_results_fwd = kg_module.get_entities_from_relation_batch(cvt_ids, resolution_relation, is_forward=True)
    successful_fwd = sum(1 for res_list in batch_results_fwd.values() if res_list)
    batch_results_bwd = kg_module.get_entities_from_relation_batch(cvt_ids, resolution_relation, is_forward=False)
    successful_bwd = sum(1 for res_list in batch_results_bwd.values() if res_list)

    if successful_fwd >= successful_bwd:
        batch_results = batch_results_fwd
    else:
        batch_results = batch_results_bwd
  
    resolved_entities_with_alias = []
    start_entity_id = start_entity['id']
    start_entity_name = start_entity.get('name', start_entity_id)

    for cvt_id, final_ids in batch_results.items():
        if not final_ids: continue
        for final_id in final_ids:
            is_entity_id = final_id.startswith('m.') or final_id.startswith('g.')
            
            if is_entity_id:
                final_name, _ = engine_instance.get_entity_name_with_cache(final_id)
                if final_id != start_entity_id and final_name != start_entity_name:
                    resolved_entities_with_alias.append({'id': final_id, 'name': final_name})
            else:
                final_name = final_id
                virtual_id = f"literal_{start_entity_id}_{source_relation}_{final_name}"
                resolved_entities_with_alias.append({'id': virtual_id, 'name': final_name})
    
    if resolved_entities_with_alias:
        print(COLOR_GREEN + f"  -> [CVT V12 查询] 成功: 沿用共识决策 '{resolution_relation}', 查询到 {len(resolved_entities_with_alias)} 个实体/值。" + COLOR_END)
    else:
        print(COLOR_RED + f"  -> [CVT V12 查询] 失败: 沿用共识决策 '{resolution_relation}' 未查询到任何结果。" + COLOR_END)
        
    return resolved_entities_with_alias

def explore_all_entities(subgraph_with_relations: KnowledgeGraph, question: str, sub_question: dict, kg_module: 'KGInteractionModule', engine_instance: 'KGQueryEngine') -> KnowledgeGraph:

    if not subgraph_with_relations.subgraphs:
        return subgraph_with_relations
        
    start_nodes = subgraph_with_relations.subgraphs[0]
    task_description = sub_question.get('task', '')
    direct_entities_map = {}
    cvts_map = {}

    for entity_id, entity_data in start_nodes.items():
        start_entity_name = entity_data.get('name', entity_id)
        direct_entities_map[entity_id] = {"forward": {}, "backward": {}}
        cvts_map[entity_id] = {"forward": {}, "backward": {}}

        relations_to_explore = {
            "forward": list(entity_data.get("forward", {}).keys()),
            "backward": list(entity_data.get("backward", {}).keys())
        }
        
        for direction, rel_list in relations_to_explore.items():
            is_forward = direction == "forward"
            for rel in rel_list:
                direct_entities_map[entity_id][direction][rel] = []
                cvts_map[entity_id][direction][rel] = []

                candidate_values = kg_module.get_entities_from_relation(entity_id, rel, is_forward=is_forward)
                if not candidate_values: continue

                for value in candidate_values:
                    if isinstance(value, str) and (value.startswith('m.') or value.startswith('g.')):
                        name, is_cvt = engine_instance.get_entity_name_with_cache(value)
                        if value == entity_id or name == start_entity_name:
                            continue
                        
                        entity_obj = {'id': value, 'name': name, 'is_cvt': is_cvt}
                        if is_cvt:
                            cvts_map[entity_id][direction][rel].append(entity_obj)
                        else:
                            direct_entities_map[entity_id][direction][rel].append(entity_obj)
                    else:
                        virtual_id = f"literal_{entity_id}_{rel}_{value}"
                        direct_entities_map[entity_id][direction][rel].append({'id': virtual_id, 'name': str(value), 'is_cvt': False})
    total_cvts_in_this_step = 0
    for start_id, directions_data in cvts_map.items():
        for direction, rels_cvts in directions_data.items():
            for rel, cvt_list in rels_cvts.items():
                total_cvts_in_this_step += len(cvt_list)
    

    engine_instance.current_question_stats["explored_cvt_nodes"] += total_cvts_in_this_step
    engine_instance.current_question_stats["total_explored_nodes"] += total_cvts_in_this_step
    print(COLOR_PURPLE + f"  -> [CVT统计] 本轮探索发现了 {total_cvts_in_this_step} 个CVT节点。" + COLOR_END)
    has_cvts_to_resolve = any(
        rel_cvts for directions_data in cvts_map.values() 
        for rel_cvts in directions_data.values() if rel_cvts
    )
    if has_cvts_to_resolve:
        engine_instance.cvt_was_triggered_this_step = True
    resolved_from_cvts_map = {}
    for start_id, directions_data in cvts_map.items():
        resolved_from_cvts_map[start_id] = {"forward": {}, "backward": {}}
        start_entity_name = start_nodes[start_id].get('name', start_id)
        start_entity_obj = {'id': start_id, 'name': start_entity_name}
        
        for direction, rels_cvts in directions_data.items():
            for rel, cvt_list in rels_cvts.items():
                if not cvt_list: continue
                resolved_entities = resolve_cvt_group_with_cached_consensus(
                    cvt_list, rel, start_entity_obj, sub_question, kg_module, engine_instance
                )
                resolved_from_cvts_map[start_id][direction][rel] = resolved_entities
    all_new_entities_map = {} 
    
    for entity_id, entity_data in start_nodes.items():
        for direction in ["forward", "backward"]:
            if direction not in start_nodes[entity_id]:
                 start_nodes[entity_id][direction] = {}

            for rel in entity_data.get(direction, {}):

                direct_found = direct_entities_map.get(entity_id, {}).get(direction, {}).get(rel, [])
                resolved_from_cvt_raw = resolved_from_cvts_map.get(entity_id, {}).get(direction, {}).get(rel, [])
                pruned_direct_found = []
                if similarity_model and len(direct_found) > 70:
                    docs_to_rank = [e['name'] for e in direct_found]
                    name_to_entity_obj_map = {e['name']: e for e in direct_found}
                    top_names, _ = retrieve_top_docs(task_description, docs_to_rank, similarity_model, width=70)
                    pruned_direct_found = [name_to_entity_obj_map[name] for name in top_names if name in name_to_entity_obj_map]
                else:
                    pruned_direct_found = direct_found
                pruned_resolved_from_cvt = []
                if similarity_model and len(resolved_from_cvt_raw) > 200:
                    docs_to_rank = [e['name'] for e in resolved_from_cvt_raw]
                    name_to_entity_obj_map = {e['name']: e for e in resolved_from_cvt_raw}
                    top_names, _ = retrieve_top_docs(task_description, docs_to_rank, similarity_model, width=200) 
                    pruned_resolved_from_cvt = [name_to_entity_obj_map[name] for name in top_names if name in name_to_entity_obj_map]
                else:
                    pruned_resolved_from_cvt = resolved_from_cvt_raw
                resolved_from_cvt_with_path = []
                if pruned_resolved_from_cvt:
                    cvt_sample_list = cvts_map.get(entity_id, {}).get(direction, {}).get(rel, [])
                    resolution_relation = ""
                    if cvt_sample_list:
                        sample_cvt_type = cvt_sample_list[0].get('name', '').split('_')[0]
                        cache_key = (rel, sample_cvt_type)
                        resolution_relation = engine_instance.cvt_decision_cache.get(cache_key, "")
                    if resolution_relation:
                        for entity in pruned_resolved_from_cvt:
                            new_entity = entity.copy()
                            new_entity['cvt_path'] = resolution_relation 
                            resolved_from_cvt_with_path.append(new_entity)
                
                final_entities_for_relation = pruned_direct_found + resolved_from_cvt_with_path
                
                start_nodes[entity_id][direction][rel] = final_entities_for_relation
                
                for entity in final_entities_for_relation:
                    if not entity.get('id', '').startswith('literal_'):
                        all_new_entities_map[entity['id']] = {'name': entity['name']}

    if all_new_entities_map:
        new_hop_data = {}
        for eid, data in all_new_entities_map.items():
            new_hop_data[eid] = {
                'name': data['name'],
                'forward': {},
                'backward': {}
            }
        subgraph_with_relations.add_hop(new_hop_data)
        print(f"已将 {len(all_new_entities_map)} 个新实体（包括CVT解析结果和剪枝后结果）作为新一跳添加到子图中。")

    return subgraph_with_relations

def summarize_and_evaluate(dependency_entities: list, question: str, sub_question: dict, exploration_subgraph: KnowledgeGraph, api_key: str, engine_instance: 'KGQueryEngine') -> dict:

    beautiful_graph = beautify_subgraph_for_llm(exploration_subgraph, dependency_entities, sub_question)
    subgraph_str = json.dumps(beautiful_graph, indent=2, ensure_ascii=False)
    
    task_description = sub_question.get('task', '')
    hint_obj = sub_question.get('hint', {})
    answer_type = hint_obj.get('answer_type', 'unknown')
    task_intent = hint_obj.get('task_intent', 'find_entity')
    dependency_names_str = json.dumps([e['name'] for e in dependency_entities], ensure_ascii=False)
    
    prompt = "" 
    if task_intent == 'find_entity':
        prompt  = f"""You are a hyper-analytical reasoning engine. Your task is to analyze an explored subgraph to find **NEW entities** linked from the starting points.

**HOW TO READ THE SUBGRAPH:**
- **`forward`**:  Indicates a path `Starting Point --relation--> New Entity`.
- **`backward`**: Indicates a path `New Entity --relation--> Starting Point` (or `Starting Point <--relation-- New Entity`).

**CRITICAL RULES:**
1.  **SELECT, DO NOT CREATE**: Your `answer_entity_names` **MUST** be entity names explicitly listed in the provided triples.
2.  **FOCUS ON THE TASK**: Your goal is to find entities that answer the sub-question. Pay close attention to the relation names and the structure of the triples.
3.  **PREFER RECALL OVER PRECISION**: It is better to include all plausible answers than to miss a correct one.

**Strict JSON Output**: Your output MUST be a JSON object with keys "sufficient", "reasoning", and "answer_entity_names".

--- MASTER EXAMPLE ---
- Sub-Question: "Find all countries that are neighbors of France and also part of the European Union."
- Starting Point(s): ["France"]
- Expected Final Answer Type: "country"
- Explored Subgraph:
{{
  "France": {{
    "forward": {{
      "location.country.borders_with": ["Spain", "Germany", "Belgium", "Switzerland"],
      "location.country.member_of": ["European Union", "United Nations"]
    }},
    "backward": {{
      "location.country.borders_with": ["Italy", "Germany", "Luxembourg", "Spain"]
    }}
  }}
}}
- **Correct Reasoning:** The sub-question asks for "neighbors". The 'borders_with' relation is symmetrical, so I must take the UNION of both the forward and backward paths to get all neighbors: Spain, Germany, Belgium, Switzerland, Italy, Luxembourg. The sub-question also implies that the final answer should be part of the 'European Union', but this is a filtering step for a later stage. For this 'find_entity' task, my goal is to provide all plausible candidates based on the primary intent, which is finding neighbors. Therefore, I will return the full list of neighbors.
- **Correct Output:**
{{
  "sufficient": true,
  "reasoning": "The answer is the union of all countries from the symmetrical 'borders_with' relation in both forward and backward directions. This provides a complete candidate list of France's neighbors.",
  "answer_entity_names": ["Spain", "Germany", "Belgium", "Switzerland", "Italy", "Luxembourg"]
}}

--- YOUR TASK ---
Analyze the provided context and find the new entities that answer the sub-question.

**CONTEXT:**
- **Current Sub-Question:** "{task_description}"
- **Starting Point(s) for this step:** {dependency_names_str}
- **Expected Final Answer Type:** "{answer_type}"
- **Explored Subgraph (Evidence):**
{subgraph_str}

**Your JSON Output:**
"""
    else:
        prompt = f"""You are a hyper-precise reasoning engine. Your task is to **FILTER** the `Starting Point(s)` list based on a specific property value found in the subgraph.

**HOW TO READ THE SUBGRAPH:**
- **`forward`**:  Indicates a path `Starting Point --relation--> Property_Value`.
- **`backward`**: Indicates a path `Property_Value --relation--> Starting Point` (or `Starting Point <--relation-- Property_Value`).

**CRITICAL RULES:**
1.  **YOUR GOAL IS TO FILTER**: The final answer **MUST** be a subset of the `Starting Point(s)`.
2.  **EXACT MATCH**: For simple conditions, find a path where the `Property_Value` exactly matches the requirement.
3.  **SUPERLATIVE CONDITIONS**: For conditions like 'largest' or 'highest', extract all relevant numerical values, perform a comparison, and then select the starting entity that corresponds to the maximum value.

**Strict JSON Output**: Your output MUST be a JSON object with keys "sufficient", "reasoning", and "answer_entity_names".

--- MASTER EXAMPLE ---
- Sub-Question: "From the list of films ['Avatar', 'Titanic', 'Star Wars: The Force Awakens'], identify the one with the largest box office revenue."
- Starting Point(s): ["Avatar", "Titanic", "Star Wars: The Force Awakens"]
- Explored Subgraph:
{{
  "Titanic": {{ "forward": {{ "film.film.box_office_revenue": ["2257844554"] }} }},
  "Avatar": {{ "forward": {{ "film.film.box_office_revenue": ["2923706026"] }} }},
  "Star Wars: The Force Awakens": {{ "forward": {{ "film.film.box_office_revenue": ["2068223624"] }} }}
}}
- **Correct Reasoning:** The task is to find the film with the 'largest' revenue, which is a superlative condition. I must compare the box office revenues for all starting points: Avatar ($2,923,706,026), Titanic ($2,257,844,554), and Star Wars ($2,068,223,624). The maximum value corresponds to 'Avatar'.
- **Correct Output:**
{{
  "sufficient": true,
  "reasoning": "By comparing the box office revenues of the starting points, I found that 'Avatar' has the largest revenue ($2,923,706,026). Therefore, it is the correct answer.",
  "answer_entity_names": ["Avatar"]
}}

--- YOUR TASK ---
Analyze the provided context and filter the starting points to find the answer.

**CONTEXT:**
- **Current Sub-Question:** "{task_description}"
- **Starting Point(s) for this step:** {dependency_names_str}
- **Expected Final Answer Type:** "{answer_type}"
- **Explored Subgraph (Evidence):**
{subgraph_str}

**Your JSON Output:**
"""

    response, _ = run_llm(prompt=prompt, engine_instance=engine_instance, openai_api_keys=api_key,context="summarize")
    
    try:

        match = re.search(r"```json\s*(\{.*?\})\s*```", response, re.DOTALL)
        if match:
            json_str = match.group(1)
        else:
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            if start_idx != -1 and end_idx != 0:
                json_str = response[start_idx:end_idx]
            else:
                raise ValueError("Response does not contain a valid JSON object.")
        
        eval_result = json.loads(json_str)

        if eval_result.get("sufficient"):
            answer_names = eval_result.get("answer_entity_names", [])
            if not answer_names:
                return {"sufficient": False, "reasoning": "LLM claimed sufficient but returned no answer entities.", "answer_entities": [], "answer_path": []}


            name_to_id_map = {}
            all_subgraph_entity_names = []
            for level in exploration_subgraph.subgraphs:
                for eid, data in level.items():
                    if eid.startswith('literal_'): continue 
                    full_name = data.get('name', eid)
                    match = re.match(r'^(.*?)\s*\(', full_name)
                    pure_name = match.group(1).strip() if match else full_name.strip()
                    name_to_id_map[pure_name] = eid
                    name_to_id_map[full_name] = eid
                    all_subgraph_entity_names.append(pure_name)

            answer_entities = []
            unmapped_names = []
            for name in answer_names:
                if name in name_to_id_map:
                    entity_id = name_to_id_map[name]
                    answer_entities.append({'id': entity_id, 'name': name})
                else:
                    unmapped_names.append(name)
            if unmapped_names:
                candidate_names = list(set(name for eid, data in exploration_subgraph.subgraphs[-1].items() for name in [data.get('name', eid)]))    
                repair_prompt = f"""You are an answer-mapping assistant. An AI previously provided an answer that is not an exact entity from the knowledge graph context. Your task is to map this "hallucinated" answer to the most similar REAL entity from the provided list.

**CONTEXT:**
- Sub-Question: "{sub_question.get('task')}"
- The AI's (potentially incorrect) answer was: {unmapped_names}
- The list of REAL entities available in the knowledge graph subgraph is:
{candidate_names}

**YOUR TASK:**
From the list of REAL entities, select the one(s) that is/are the most semantically similar or logically equivalent to the AI's answer.

**CRITICAL RULES:**
1.  You **MUST** choose your answer(s) **EXACTLY** from the provided list of REAL entities.
2.  If you find a good match, return it in a JSON list.
3.  If you believe none of the real entities are a good match, return an empty list `[]`.

--- EXAMPLE ---
- Sub-Question: "Determine the year when the team last won the World Series."
- AI's Answer: ["2014"]
- REAL Entities: ["2010 World Series", "2012 World Series", "2014 World Series"]
- Correct Output:
["2014 World Series"]

--- YOUR TASK ---
**Your JSON Output (a list of strings):**
"""
                repair_response, _ = run_llm(repair_prompt, engine_instance=engine_instance, openai_api_keys=api_key)
                
                try:
                    repaired_names = json.loads(repair_response)
                    if isinstance(repaired_names, list):
                        for r_name in repaired_names:
                            if r_name in name_to_id_map:
                                entity_id = name_to_id_map[r_name]
                                answer_entities.append({'id': entity_id, 'name': r_name})
                except Exception as e:
            if not answer_entities:
                return {"sufficient": False, "reasoning": "Failed to map LLM's answer to any entity in the subgraph.", "answer_entities": [], "answer_path": []}

            eval_result["answer_entities"] = answer_entities
            if "answer_entity_names" in eval_result:
                del eval_result["answer_entity_names"]
            return eval_result
        else:
            return eval_result

    except Exception as e:
        print(COLOR_RED + f"解析LLM评估响应时出错: {e}" + COLOR_END)

    return {"sufficient": False, "reasoning": "Failed to parse LLM evaluation response.", "answer_entities": [], "answer_path": []}


def generate_final_answer(memory: Memory, api_key: str, engine_instance: 'KGQueryEngine'):
    
    path_str = memory.get_linear_summary()

    prompt = f"""You are a final-stage AI reasoning engine. Your task is to synthesize a definitive answer to an Original Question by analyzing a summary of exploration steps, and using your own knowledge as a fallback if necessary.

--- EXAMPLES ---

**Example 1: Deducing INTERSECTION from Parallel Success**
- Original Question: "What is the shared birthplace of the spouses of Barack Obama and Bill Clinton?"
- Reasoning Path Summary:
--- Reasoning for Topic Entity: Barack Obama ---
Step 1: Find the spouse of Barack Obama. -> Answer: ['Michelle Obama']
Step 2: Find the city of birth for the person from the previous step. -> Answer: ['Chicago']
--- Reasoning for Topic Entity: Bill Clinton ---
Step 3: Find the spouse of Bill Clinton. -> Answer: ['Hillary Clinton']
Step 4: Find the city of birth for the person from the previous step. -> Answer: ['Chicago']
- Correct Output:
{{
  "answer": "Chicago",
  "reason": "Based on the reasoning path, the birthplace of Barack Obama's spouse is 'Chicago', and the birthplace of Bill Clinton's spouse is also 'Chicago'. The shared birthplace is 'Chicago'."
}}

**Example 2: Using OWN KNOWLEDGE as a Fallback on Path Failure**
- Original Question: "What film, starring Harrison Ford, was directed by the creator of the Star Wars universe?"
- Reasoning Path Summary:
--- Reasoning for Topic Entity: Harrison Ford ---
Step 1: Find all films starring Harrison Ford. -> Answer: ['Star Wars: A New Hope', 'Indiana Jones: Raiders of the Lost Ark', 'Blade Runner']
--- Reasoning for Topic Entity: Star Wars ---
Step 2: Find the creator of the Star Wars universe. -> FAILED
- Correct Output:
{{
  "answer": "Star Wars: A New Hope",
  "reason": "The reasoning path successfully found films starring Harrison Ford, but failed to find the creator of Star Wars from the knowledge graph. Using my own knowledge, the creator is George Lucas. I also know George Lucas directed 'Star Wars: A New Hope'. Since this film is in Harrison Ford's film list, it is the correct answer."
}}

**CRITICAL RULES & TASKS:**
1.  **ANSWER AT ALL COSTS**: You MUST provide an answer. Do not say you cannot answer.
2.  **PRIORITIZE PATH SUMMARY**: First, try to synthesize the answer using only the evidence in the `Reasoning Path Summary`.
3.  **DEDUCE FINAL LOGIC**: The Original Question may imply a final logical step (e.g., intersection). You MUST deduce and perform this step on the results from the relevant steps.
4.  **USE YOUR OWN KNOWLEDGE AS A FALLBACK**: If a step's answer is empty (`[]`) or if the final logical step yields no result, you **MUST** use your own internal knowledge to fill the gap and provide the most plausible answer.
5.  **Strict JSON Output**: Your output MUST be a JSON object with `"answer"` and `"reason"`.
6.  **RETURN MULTIPLE ANSWERS IF LOGICAL**: If the reasoning path provides multiple valid answers (e.g., a person attended multiple colleges), and the original question does not imply a single answer (e.g., by using words like "the main" or "the final"), you **SHOULD** return all of them in a list. It is better to be comprehensive than to arbitrarily choose one.

**THE CARDINAL RULE: YOU MUST ALWAYS PROVIDE AN ANSWER.**

--- YOUR TASK ---
Provide the final JSON answer for the given context below.


**CONTEXT:**
- **Original Question:** "{memory.question}"
- **Reasoning Path Summary (how the answer was found):**
{path_str}

**Your JSON Output:**
"""
    response, _ = run_llm(prompt=prompt, engine_instance=engine_instance, openai_api_keys=api_key, print_in=True,print_out=True)

    try:
        start_idx = response.find('{')
        end_idx = response.rfind('}') + 1
        if start_idx != -1 and end_idx != 0:
            json_str = response[start_idx:end_idx].strip()
            if json_str.startswith("```json"):
                json_str = json_str[7:]
            if json_str.endswith("```"):
                json_str = json_str[:-3]
            final_answer_obj = json.loads(json_str)
            if "answer" in final_answer_obj and "reason" in final_answer_obj:
                return final_answer_obj
    except Exception as e:
        print(COLOR_RED + f"解析最终答案JSON时出错: {e}" + COLOR_END)
    
    return {"answer": "Error: Could not parse LLM's final response.", "reason": response}

def prepare_dataset(dataset_name):
    if dataset_name == '/data2/cy/PoG/data/cwq.json':
        question_string = 'question'
    elif dataset_name == '/data2/cy/PoG/data/cwq1.json':
        question_string = 'question'
    elif dataset_name == '/data2/cy/PoG/data/WebQSP.json':
        question_string = 'RawQuestion'
    elif dataset_name == '/data2/cy/PoG/data/WebQSP1.json':
        question_string = 'RawQuestion'
    elif dataset_name == '/data2/cy/PoG/data/grailqa.json':
        question_string = 'question'
    else:
        print("dataset not found, you should pick from {cwq, webqsp, grailqa}.")
        exit(-1)
    return  question_string


import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import numpy as np


file_write_lock = threading.Lock()

def process_single_question(item, question_string, args, adaptive_width): # <-- 增加参数

    engine = KGQueryEngine(api_key=args.api_key, sparql_endpoint=args.sparql_endpoint, adaptive_width=adaptive_width)
    
    question = item[question_string]
    topic_entity = item['topic_entity']
    

    result_obj = engine.execute_query(question=question, topic_entity=topic_entity)

    if result_obj and 'stats' in result_obj:
        llm_response_str = json.dumps(result_obj, ensure_ascii=False)
        stats = result_obj['stats']

        output_data = {
            question_string: question,
            "results": llm_response_str,
            "call_num": stats.get("llm_calls", 0),
            "total_token": stats.get("total_tokens", 0),
            "input_token": stats.get("total_input_tokens", 0),
            "output_token": stats.get("total_output_tokens", 0),
            "time": stats.get("duration", 0),
            "summarize_calls": stats.get("summarize_calls", 0),
            "summarize_token": stats.get("total_summarize_tokens", 0),
            "explored_normal_entities": stats.get("explored_normal_entities", 0),
            "explored_cvt_nodes": stats.get("explored_cvt_nodes", 0),
            "total_explored_nodes": stats.get("total_explored_nodes", 0),
            "depth": stats.get("effective_depth", 0)
        }
        

        with file_write_lock:
            with open(args.output_jsonl, 'a', encoding='utf-8') as f_out:
                f_out.write(json.dumps(output_data, ensure_ascii=False) + '\n')

            print(COLOR_BLUE + f"  -> 问题 '{question[:50]}...' 的结果已写入到 {args.output_jsonl}" + COLOR_END)
        
        return stats
        
    return None
