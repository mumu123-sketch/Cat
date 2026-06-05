from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer
import random
import numpy as np
import torch
from data import D3Dataset, SidDataset, RLTitle2SidDataset, RLSeqTitle2SidDataset, RLSid2TitleDataset, RLSidhis2TitleDataset
from torch.utils.data import ConcatDataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
from minionerec_trainer import ReReTrainer
from sasrec import SASRec
from fire import Fire
import pickle
import math
import json
from sklearn.metrics import ndcg_score
import re
import warnings
warnings.filterwarnings("ignore")
os.environ['WANDB_MODE'] = 'disabled'

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train(
    # model/data params
    model_path: str = "",
    seed: int = 42,
    train_file: str = "",
    eval_file: str = "",
    info_file: str = "",
    category: str = "",
    
    # wandb params
    wandb_project: str = "",
    wandb_run_name: str = "",
    
    # training hyperparams
    output_dir: str = "",
    train_batch_size: int = 32,
    eval_batch_size: int = 32,
    gradient_accumulation_steps: int = 1,
    temperature: float = 1.0,
    add_gt: bool = False,
    eval_step: float = 0.199,
    num_generations: int = 16,
    num_train_epochs: int = 1,
    max_steps: int = 4000,
    learning_rate: float = 1e-6,
    beta: float = 0.04,
    beam_search: bool = False,
    test_during_training: bool = True,
    dynamic_sampling: bool = False,
    mask_all_zero: bool = False,
    sync_ref_model: bool = False,
    test_beam: int = 20,
    reward_type: str = "rule",
    sample_train: bool = False,
    ada_path: str = "",
    cf_path: str = "",
    sid_index_path: str = "",
    item_meta_path: str = "",
    dapo: bool = False,
    gspo: bool = False,
    save_steps: int = 200, 
    optim: str = "adamw_torch", 
    save_total_limit: int = 3,
    save_strategy: str = "steps", 
    load_best_model_at_end: bool = False,
    gradient_checkpointing: bool = False,
    resume_from_checkpoint: str = None,
):
    torch.backends.cuda.enable_flash_sdp(False)  
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    set_seed(seed)
    
    category_dict = {"Industrial_and_Scientific": "industrial and scientific items", "Office_Products": "office products", "Toys_and_Games": "toys and games", "Sports": "sports and outdoors", "Books": "books"}
    print(category)
    
    
    with open(info_file, 'r') as f:
        info = f.readlines()
        # Extract semantic_id (first column) from the format: semantic_id \t item_title \t item_id
        item_name = [_.split('\t')[0].strip() for _ in info]
        item2id = {name: i for i, name in enumerate(item_name)}

    # Parse semantic IDs for HEPO
    def parse_sid(sid):
        # 同时兼容 <cat_1> 和 [cat_1] 格式
        return re.findall(r'[<\[].*?[>\]]', sid)

    item2id_parts = {}
    for name in item_name:
        parts = parse_sid(name)
        item2id_parts[name] = tuple(parts)
    
    # === 新增：极度暴力的字符串标准化工具 ===
    def normalize_prompt(p):
        # 抠掉所有可能的前缀、后缀和特殊符号
        p = p.replace("<s>", "").replace("</s>", "").replace("### User Input:", "").replace("### Response:", "")
        p = p.replace("User:", "").replace("Assistant:", "").replace("###", "")
        # 终极大招：去除所有空格、换行符和制表符，变成紧凑的一坨纯文本
        return "".join(p.split())

    # 把你原来的 prompt2history 转换成“无视格式”的超级字典
    # （这段代码放在 hepo_reward 函数定义的正上方即可）
    #norm_prompt2history = {normalize_prompt(k): v for k, v in prompt2history.items()}
    def hepo_reward(prompts, completions, **kwargs):
        history = [norm_prompt2history.get(normalize_prompt(p), "") for p in prompts]
        targets_full_sid = [history2target.get(elm, "") for elm in history]
        
        # 计算每个 prompt 生成了几个 completion (即 num_generations)
        repeat_factor = len(completions) // len(prompts)
        
        rewards = []
        for i, comp_full_sid in enumerate(completions):
            comp_full_sid = comp_full_sid.strip(" \n\"")
            
            # 使用整除对齐索引
            prompt_idx = i // repeat_factor
            target_full_sid = targets_full_sid[prompt_idx].strip(" \n\"")

            # --- 保留调试探针，看看这次是不是 ✅ 是 ---
            """if i == 0:
                print("\n" + "="*40)
                print(f"[HEPO DEBUG] Normalized Prompt 前 30 字符: {normalize_prompt(prompts[0])[:30]}...")
                print(f"[HEPO DEBUG] 是否匹配到 History: {'✅ 是' if history[0] else '❌ 否 (依然失败)'}")
                print(f"[HEPO DEBUG] Target SID: {target_full_sid}")
                print("="*40 + "\n")"""

            if target_full_sid not in item2id_parts:
                rewards.append(0.0)
                continue

            target_parts = item2id_parts[target_full_sid]
            comp_parts = parse_sid(comp_full_sid)
            
            reward = 0.0
            
            # Hierarchical Reward 层次化计算逻辑
            if len(comp_parts) > 0 and len(target_parts) > 0 and comp_parts[0] == target_parts[0]:
                reward = 0.2
                if len(comp_parts) > 1 and len(target_parts) > 1 and comp_parts[1] == target_parts[1]:
                    reward = 0.5
                    if len(comp_parts) > 2 and len(target_parts) > 2 and comp_parts[2] == target_parts[2]:
                        reward = 1.0
            
            rewards.append(reward)
            
        return rewards

    sample = -1
    train_datasets = []
    # train_data = D3Dataset(train_file, category=category_dict[category], sample=sample)
    # train_datasets.append(train_data)
    train_data1 = SidDataset(train_file, category=category_dict[category], sample=sample)
    train_datasets.append(train_data1)
    train_data2 = RLTitle2SidDataset(item_file=item_meta_path, index_file=sid_index_path, category=category_dict[category], sample=sample)
    train_datasets.append(train_data2)
    train_data3 = RLSeqTitle2SidDataset(train_file, category=category_dict[category], sample=sample)
    train_datasets.append(train_data3)
    # train_data4 = RLSid2TitleDataset(item_file=item_meta_path, index_file=sid_index_path, category=category_dict[category], sample=sample)
    # train_datasets.append(train_data4)
    # train_data5 = RLSidhis2TitleDataset(train_file, item_file=item_meta_path, index_file=sid_index_path, category=category_dict[category], sample=sample)
    # train_datasets.append(train_data5)
    # train_data6 = RLTitle2Sid_1LayerDataset(item_file=item_meta_path, index_file=sid_index_path, category=category_dict[category], sample=sample)
    # train_datasets.append(train_data6)
    # train_data7 = RLTitle2Sid_2LayerDataset(item_file=item_meta_path, index_file=sid_index_path, category=category_dict[category], sample=sample)
    # train_datasets.append(train_data7)
    train_data = ConcatDataset(train_datasets)
    # eval_data = D3Dataset(eval_file, category=category_dict[category], sample=sample)
    eval_data = SidDataset(eval_file, category=category_dict[category], sample=sample)
    
    # 显式指定 RL 训练所需的字段，忽略其他不一致的 metadata
    required_keys = ['prompt', 'completion']
    
    print(f"Force extracting keys: {required_keys}")
    
    # 使用更安全的提取方式，确保即便万一某个样本缺了键也不会直接崩溃
    train_dataset = Dataset.from_dict({
        k: [elm[k] for elm in train_data if k in elm] 
        for k in required_keys
    })

    train_dataset = train_dataset.shuffle(seed=seed) 
    if sample_train and "sft" in model_path:
        train_dataset = train_dataset.select(range(int(0.2 * len(train_dataset)), len(train_dataset)))
    eval_dataset = Dataset.from_dict({k : [elm[k] for elm in eval_data] for k in eval_data[0].keys()})
    eval_dataset = eval_dataset.shuffle(seed=seed)
    

    # prompt2history = {**train_data.prompt2history, **eval_data.prompt2history}
    # history2target = {**train_data.history2target, **eval_data.history2target}

    prompt2history = {}
    history2target = {}
    
    # Collect prompt2history and history2target from all train datasets
    for dataset in train_datasets:
        if hasattr(dataset, 'prompt2history'):
            prompt2history.update(dataset.prompt2history)
        if hasattr(dataset, 'history2target'):
            history2target.update(dataset.history2target)
    
    # Add eval_data mappings
    if hasattr(eval_data, 'prompt2history'):
        prompt2history.update(eval_data.prompt2history)
    if hasattr(eval_data, 'history2target'):
        history2target.update(eval_data.history2target)
    norm_prompt2history = {normalize_prompt(k): v for k, v in prompt2history.items()}

    print("train_dataset: ", train_dataset)
    print("eval_dataset: ", eval_dataset)

    llm_model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    device = llm_model.device
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    len_seq = 10
    item_num = len(item_name)
    print(f"item_num: {item_num}")

    if reward_type == "sasrec":
        model = SASRec(32, item_num, len_seq, 0.3, device)
        model.to(device)
        if cf_path and os.path.exists(cf_path):
            print(f"==> Loading CF weights from {cf_path}")
            model.load_state_dict(torch.load(cf_path))
        else:
            print(f"==> Warning: No CF weights loaded (cf_path: '{cf_path}'). Ensure your reward function doesn't strictly require it.")
        model.eval()
    if reward_type == "semantic":
        with open(ada_path, "rb") as f:
            item_ada_embd = pickle.load(f)
        item_ada_embd = torch.tensor(item_ada_embd).to(llm_model.device)

    print("Load item_ada_embd successfully.")

    ndcg_rewards = [-1.0/math.log2(i+2) for i in range(num_generations)]
    ndcg_rewards = [-elm/sum(ndcg_rewards) for elm in ndcg_rewards]


    def ndcg_rule_reward(prompts, completions):
        history = [prompt2history[prompt] for prompt in prompts]
        targets = [history2target[elm] for elm in history]
        repeat = num_generations
        rewards = []
        flag = False
        lis = []

        for i, completion in enumerate(completions):

            if completion.strip("\n\"") == targets[i].strip("\n\""):
                flag = True
                lis.append(0.0)
            else:
                lis.append(ndcg_rewards[i%num_generations])
            
            if (i+1)%num_generations == 0:
                if flag:
                    rewards.extend(lis)
                else:
                    rewards.extend([0.0] * repeat)
                flag = False
                lis = []
        
        return rewards

    def rule_reward(prompts, completions, **kwargs):
        history = [prompt2history[prompt] for prompt in prompts]
        targets = [history2target[elm] for elm in history]
        rewards = []

        for i, completion in enumerate(completions):

            if completion.strip("\n\" ") == targets[i].strip("\n\" "):
                rewards.append(1.0)
            else:
                rewards.append(0.0)
        return rewards

    def semantic_reward(prompts, completions):
        history = [prompt2history[prompt] for prompt in prompts]
        targets = [history2target[elm] for elm in history]
        target_ids = [item2id[elm.strip("\"\n")] for elm in targets]
        completions = [elm.strip("\"\n") for elm in completions]
        for i, completion in enumerate(completions):
            if completion not in item2id:
                print("==============================")
                print(prompts[i])
                print(f"Invalid item: {completion}")
                print("==============================")
        completion_ids = [item2id[elm] for elm in completions]
        rewards =  torch.cosine_similarity(item_ada_embd[target_ids], item_ada_embd[completion_ids], dim=-1)
        print(rewards)
        return rewards

    def cf_reward(prompts, completions, **kwargs):
        history = [prompt2history[prompt] for prompt in prompts]
        history_list = [elm.split("::") for elm in history]
        pred_ids = []
        for i, elm in enumerate(completions):
            elm = elm.strip("\n\"")
            if elm not in item_name:
                # print("========Invalid Item========")
                # print(f"Invalid item: {elm}")
                # print(f"Prompt: {prompts[i]}")
                # print("============================")
                pred_ids.append(random.randint(0, item_num-1))
            else:
                pred_ids.append(item2id[elm])
        
        len_lis = []
        history_ids = []
        for his in history_list:
            # Filter out items not in item2id mapping
            his = [item2id[elm] for elm in his if elm in item2id]
            # If all items filtered out, use a default item
            if len(his) == 0:
                his = [item_num]  # padding item
            len_lis.append(len(his))
            if len(his) < len_seq: 
                his = his + [item_num] * (len_seq - len(his))
            history_ids.append(his[:len_seq])  # truncate if too long
        
        seq = torch.LongTensor(history_ids).to(device)
        pred = torch.LongTensor(pred_ids).to(device)    
        
        with torch.no_grad():
            # 1. 得到的 predictions 形状是 [Batch_Size, item_num] (例如 [4, 3686])
            predictions = model.forward_eval(seq, torch.tensor(np.array(len_lis)).to(device))
            
            # 2. 检查维度并扩充
            # completions 的数量通常是 prompts 的整数倍 (GRPO 的 num_generations)
            if predictions.size(0) != pred.size(0):
                repeat_factor = pred.size(0) // predictions.size(0)
                # 使用 repeat_interleave 将 [4, 3686] 变成 [8, 3686]
                # 顺序会变成: P1, P1, P2, P2... 完美对应生成的 completions
                predictions = predictions.repeat_interleave(repeat_factor, dim=0)
            
            # 3. 现在 gather 的维度就匹配了 [8, 3686] 和 [8, 1]
            scores = torch.gather(predictions, 1, pred.view(-1, 1)).view(-1)
            
        return scores
    
    def diversity_reward(prompts, completions, **kwargs):
        """
        修正版：组内竞争奖励机制。
        只有首次生成的 Unique Item 和 Unique Category 才能获得奖励，重复生成直接扣分！
        """
        rewards = []
        group_size = num_generations
        
        for i in range(0, len(completions), group_size):
            group_completions = completions[i : i + group_size]
            
            seen_items = set()
            seen_cats = set()
            
            for comp in group_completions:
                reward = 0.0
                
                # 1. 物品唯一性奖惩 (强行拉升 Item Div)
                if comp not in seen_items:
                    reward += 0.05  # 原来是 0.2。现在降到 0.05，让模型知道：CF命中才是爹，多样性只是蝇头小利
                    seen_items.add(comp)
                else:
                    reward -= 0.2  #  扣分保持 -0.2 不变！只要敢做复读机，依然狠狠重罚！
                
                # 2. 类目覆盖度奖励 (强行拉升 Cat Div)
                cat_match = re.search(r'<cat_(\d+)>', comp)
                if cat_match:
                    cat = cat_match.group(1)
                    if cat not in seen_cats:
                        reward += 0.02  #  原来是 0.1。现降到 0.02，极其微小的附加分
                        seen_cats.add(cat)
                
                rewards.append(reward)
                
        return rewards

    if reward_type == "rule":
        reward_fun = rule_reward
    elif reward_type == "ranking":
        reward_fun = [rule_reward, ndcg_rule_reward]
    elif reward_type == "ranking_only":
        reward_fun = ndcg_rule_reward
    elif reward_type == "semantic":
        reward_fun = semantic_reward
    elif reward_type == "sasrec":
        # 结合了：推荐准确性(cf) + 层次匹配(hepo) + 组内多样性(diversity)
        reward_fun = [cf_reward, hepo_reward, rule_reward]
    
    os.environ['WANDB_PROJECT'] = wandb_project
    os.environ["WANDB_MODE"] = "offline"

    training_args = GRPOConfig(output_dir=output_dir,
                                optim="adamw_torch",
                                save_steps=save_steps,
                                save_total_limit=save_total_limit,
                                eval_strategy="steps",
                                max_steps=max_steps,
                                max_completion_length=128,
                                num_generations=num_generations,
                                temperature=temperature,
                                sync_ref_model=sync_ref_model,
                                per_device_eval_batch_size=eval_batch_size,
                                per_device_train_batch_size=train_batch_size,
                                gradient_accumulation_steps=gradient_accumulation_steps,  
                                eval_steps=eval_step, 
                                logging_steps=1, 
                                learning_rate=learning_rate,
                                beta=beta,
                                warmup_ratio=0.03,
                                max_grad_norm= 0.3,
                                num_train_epochs=num_train_epochs,
                                bf16=True,
                                lr_scheduler_type="cosine", 
                                save_strategy=save_strategy,
                                report_to="none",
                                run_name=wandb_run_name,
                                gradient_checkpointing=gradient_checkpointing,
                            )
    trainer = ReReTrainer(
        model=model_path,
        base_model=model_path,
        dapo=dapo,
        gspo=gspo,
        add_gt=add_gt,
        dynamic_sampling=dynamic_sampling,
        beam_search=beam_search,
        test_during_training=test_during_training,
        test_beam=test_beam,
        info_file=info_file,
        prompt2history=prompt2history,
        history2target=history2target,
        reward_funcs=reward_fun,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=training_args,
    )
    trainer.train()

    # 下面是你刚才改好的手动保存逻辑，保留它
    print("Training finished. Saving model manually...")
    final_path = os.path.join(output_dir, "final_checkpoint")
    os.makedirs(final_path, exist_ok=True)
    if trainer.accelerator.is_main_process:
        unwrapped_model = trainer.accelerator.unwrap_model(trainer.model)
        unwrapped_model.save_pretrained(final_path, is_main_process=True, save_function=trainer.accelerator.save, state_dict=trainer.accelerator.get_state_dict(trainer.model))
        tokenizer.save_pretrained(final_path)
        print(f"Final model saved to {final_path}")
    

if __name__ == "__main__":
    Fire(train)
