from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer
import random
import numpy as np
import torch
from data import D3Dataset, SidDataset, RLTitle2SidDataset, RLSeqTitle2SidDataset, RLSid2TitleDataset, RLSidhis2TitleDataset
from torch.utils.data import ConcatDataset
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
import pandas as pd # --- 新增：用于构建流行度字典 ---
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

# --- 新增：构建流行度字典的函数 ---
def build_novelty_dict(train_csv_path):
    print(f"Building Novelty Dictionary from {train_csv_path}...")
    try:
        df = pd.read_csv(train_csv_path)
        col_name = 'item_sid' if 'item_sid' in df.columns else 'item_id'
        pop_counts = df[col_name].value_counts().to_dict()
        max_pop = max(pop_counts.values()) if pop_counts else 1
        
        novelty_dict = {}
        for item, count in pop_counts.items():
            item_str = str(item).strip()
            # 对数归一化，范围 0~1
            novelty_score = 1.0 - (np.log(count) / np.log(max_pop)) if max_pop > 1 else 1.0
            novelty_dict[item_str] = float(novelty_score)
            
        print(f"Novelty Dict built! Total unique items: {len(novelty_dict)}")
        return novelty_dict
    except Exception as e:
        print(f"Warning: Failed to load training data for novelty dict. Error: {e}")
        return {}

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
    
    # --- 新增：在训练开始前构建全局 Novelty 字典 ---
    global_novelty_dict = build_novelty_dict(train_file)
    
    with open(info_file, 'r') as f:
        info = f.readlines()
        item_name = [_.split('\t')[0].strip() for _ in info]
        item2id = {name: i for i, name in enumerate(item_name)}

    def parse_sid(sid):
        return re.findall(r'[<\[].*?[>\]]', sid)

    item2id_parts = {}
    for name in item_name:
        parts = parse_sid(name)
        item2id_parts[name] = tuple(parts)
    
    def normalize_prompt(p):
        p = p.replace("<s>", "").replace("</s>", "").replace("### User Input:", "").replace("### Response:", "")
        p = p.replace("User:", "").replace("Assistant:", "").replace("###", "")
        return "".join(p.split())

    def hepo_reward(prompts, completions, **kwargs):
        history = [norm_prompt2history.get(normalize_prompt(p), "") for p in prompts]
        targets_full_sid = [history2target.get(elm, "") for elm in history]
        repeat_factor = len(completions) // len(prompts)
        
        rewards = []
        for i, comp_full_sid in enumerate(completions):
            comp_full_sid = comp_full_sid.strip(" \n\"")
            prompt_idx = i // repeat_factor
            target_full_sid = targets_full_sid[prompt_idx].strip(" \n\"")

            if target_full_sid not in item2id_parts:
                rewards.append(0.0)
                continue

            target_parts = item2id_parts[target_full_sid]
            comp_parts = parse_sid(comp_full_sid)
            
            reward = 0.0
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
    train_data1 = SidDataset(train_file, category=category_dict[category], sample=sample)
    train_datasets.append(train_data1)
    train_data2 = RLTitle2SidDataset(item_file=item_meta_path, index_file=sid_index_path, category=category_dict[category], sample=sample)
    train_datasets.append(train_data2)
    train_data3 = RLSeqTitle2SidDataset(train_file, category=category_dict[category], sample=sample)
    train_datasets.append(train_data3)
    
    train_data = ConcatDataset(train_datasets)
    eval_data = SidDataset(eval_file, category=category_dict[category], sample=sample)
    
    required_keys = ['prompt', 'completion']
    print(f"Force extracting keys: {required_keys}")
    
    train_dataset = Dataset.from_dict({
        k: [elm[k] for elm in train_data if k in elm] 
        for k in required_keys
    })

    train_dataset = train_dataset.shuffle(seed=seed) 
    if sample_train and "sft" in model_path:
        train_dataset = train_dataset.select(range(int(0.2 * len(train_dataset)), len(train_dataset)))
    eval_dataset = Dataset.from_dict({k : [elm[k] for elm in eval_data] for k in eval_data[0].keys()})
    eval_dataset = eval_dataset.shuffle(seed=seed)
    
    prompt2history = {}
    history2target = {}
    
    for dataset in train_datasets:
        if hasattr(dataset, 'prompt2history'):
            prompt2history.update(dataset.prompt2history)
        if hasattr(dataset, 'history2target'):
            history2target.update(dataset.history2target)
    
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

    # --- 修复 1：把 "novel" 加进条件，确保 CF 模型能被加载 ---
    if reward_type in ["sasrec", "rule_cf", "novel"]:
        # --- 修复 2：把 model 彻底改名 cf_model，防止作用域冲突 ---
        cf_model = SASRec(32, item_num, len_seq, 0.3, device)
        cf_model.to(device)
        if cf_path and os.path.exists(cf_path):
            print(f"==> Loading CF weights from {cf_path}")
            cf_model.load_state_dict(torch.load(cf_path))
        else:
            print(f"==> Warning: No CF weights loaded (cf_path: '{cf_path}').")
        cf_model.eval()
        
    if reward_type == "semantic":
        with open(ada_path, "rb") as f:
            item_ada_embd = pickle.load(f)
        item_ada_embd = torch.tensor(item_ada_embd).to(llm_model.device)

    print("Load item_ada_embd successfully.")

    ndcg_rewards = [-1.0/math.log2(i+2) for i in range(num_generations)]
    ndcg_rewards = [-elm/sum(ndcg_rewards) for elm in ndcg_rewards]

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

    def cf_reward(prompts, completions, **kwargs):
        history = [prompt2history[prompt] for prompt in prompts]
        history_list = [elm.split("::") for elm in history]
        pred_ids = []
        for i, elm in enumerate(completions):
            elm = elm.strip("\n\"")
            if elm not in item_name:
                pred_ids.append(random.randint(0, item_num-1))
            else:
                pred_ids.append(item2id[elm])
        
        len_lis = []
        history_ids = []
        for his in history_list:
            his = [item2id[elm] for elm in his if elm in item2id]
            if len(his) == 0:
                his = [item_num]  # padding item
            len_lis.append(len(his))
            if len(his) < len_seq: 
                his = his + [item_num] * (len_seq - len(his))
            history_ids.append(his[:len_seq])  # truncate if too long
        
        seq = torch.LongTensor(history_ids).to(device)
        pred = torch.LongTensor(pred_ids).to(device)    
        
        with torch.no_grad():
            # --- 修复 3：这里调用的是 cf_model ---
            predictions = cf_model.forward_eval(seq, torch.tensor(np.array(len_lis)).to(device))
            
            if predictions.size(0) != pred.size(0):
                repeat_factor = pred.size(0) // predictions.size(0)
                predictions = predictions.repeat_interleave(repeat_factor, dim=0)
            
            scores = torch.gather(predictions, 1, pred.view(-1, 1)).view(-1)
            
        return scores

    def novelty_reward_func(completions, **kwargs):
        """
        非对称激进新颖性惩罚机制 (Asymmetric Radical Novelty Reward)
        目的：强行拉升多样性与覆盖率，倒逼模型走出爆款舒适区
        """
        rewards = []
        for comp in completions:
            generated_id = comp.strip("\n\" ")
            
            if generated_id in global_novelty_dict:
                # 原始得分：0(极度烂俗爆款) -> 1.0(极度罕见冷门)
                base_score = global_novelty_dict[generated_id]
                
                # 1. 对头部爆款下重手（倒扣分）
                # 假设 base_score < 0.2 代表极其热门的爆款
                if base_score < 0.2:
                    score = -0.2  # 哪怕你预测对了(Rule=1)，我也要扣你0.2分！
                    
                # 2. 对深水区长尾物品重奖
                # 假设 base_score > 0.8 代表极度冷门
                elif base_score > 0.8:
                    score = base_score * 0.3  # 权重拉高到 0.3
                    
                # 3. 中间温水区的普通商品，微弱引导
                else:
                    score = base_score * 0.05
            else:
                # 4. 幻觉核打击（极其重要！）
                # 一旦模型发现冷门分很高，它会尝试乱编 ID，必须用高负分压死这种试探
                score = -1.0 
                
            rewards.append(score)
            
        return rewards

    def diversity_reward(prompts, completions, **kwargs):
        rewards = []
        group_size = num_generations
        for i in range(0, len(completions), group_size):
            group_completions = completions[i : i + group_size]
            seen_items = set()
            seen_cats = set()
            for comp in group_completions:
                reward = 0.0
                if comp not in seen_items:
                    reward += 0.05  
                    seen_items.add(comp)
                else:
                    reward -= 0.2  
                
                cat_match = re.search(r'<cat_(\d+)>', comp)
                if cat_match:
                    cat = cat_match.group(1)
                    if cat not in seen_cats:
                        reward += 0.02  
                        seen_cats.add(cat)
                rewards.append(reward)
        return rewards

    if reward_type == "rule":
        reward_fun = rule_reward
    elif reward_type == "rule_cf":
        reward_fun = [rule_reward, cf_reward]
    elif reward_type == "novel":
        # Rule主导(1.0) + CF引导(余弦值) + HEPO护栏(1.0/0.5/0.2) + Novelty微调(0~0.1)
        reward_fun = [cf_reward, hepo_reward, rule_reward, novelty_reward_func]
    elif reward_type == "sasrec":
        reward_fun = [cf_reward, hepo_reward, rule_reward]
    
    os.environ['WANDB_PROJECT'] = wandb_project
    os.environ["WANDB_MODE"] = "offline"

    training_args = GRPOConfig(
        output_dir=output_dir,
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
    trainer.train(resume_from_checkpoint=True)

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