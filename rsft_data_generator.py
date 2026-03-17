# rsft_data_generator.py
import os
import json
import argparse
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torchvision import transforms
from torch.backends import cudnn
from transformers import set_seed
from tqdm import tqdm

from flow_matching.data.navsim import resize_pad
from flow_matching.path import MixtureDiscreteSoftmaxProbPath
from flow_matching.solver import MixtureDiscreteSoftmaxEulerSolver
from fudoki.eval_loop import CFGScaledModel
from fudoki.janus.models import VLChatProcessor
from fudoki.model import instantiate_model
from infer import extract_number_pairs # 复用官方的提取函数

VOCABULARY_SIZE_TXT = 102400
VOCABULARY_SIZE_IMG = 16384
IMG_LEN = 576

# 调用之前写的重卡评估函数，输入是轨迹坐标点列表，输出是一个惩罚分数（越低越好）
def evaluate_truck_trajectory(waypoint_pairs, dt=0.5):
    """
    计算轨迹的物理惩罚分。分数越低（惩罚越小）越好！
    waypoint_pairs: [(x1,y1), (x2,y2), ..., (x8,y8)]
    """
    if len(waypoint_pairs) < 8:
        return 9999.0 # 没生成完整的直接给最高惩罚

    # 1. 把提取出来的坐标列表，转换为形状为 [1, 8, 2] 的张量，适配你的算法
    trajectory = torch.tensor([waypoint_pairs], dtype=torch.float32)
    
    # 2. 你的核心算法逻辑（原封不动）
    x = trajectory[:, :, 0]
    y = trajectory[:, :, 1]
    
    dx = x[:, 1:] - x[:, :-1]
    dy = y[:, 1:] - y[:, :-1]
    
    distances = torch.sqrt(dx**2 + dy**2)
    velocities = distances / dt
    
    accelerations = (velocities[:, 1:] - velocities[:, :-1]) / dt
    jerks = (accelerations[:, 1:] - accelerations[:, :-1]) / dt
    
    # 节能惩罚：极其严厉地惩罚不平顺的加速度和急动度
    energy_penalty = torch.sum(accelerations**2, dim=1) * 0.5 + torch.sum(jerks**2, dim=1) * 2.0
    
    # 安全惩罚
    safety_penalty = 0.0 
    
    total_loss = energy_penalty + safety_penalty
    
    # 3. 返回标量数值
    return total_loss.item()


def _extract_embedding_weight(embed_obj):
    if isinstance(embed_obj, torch.Tensor):
        return embed_obj
    if hasattr(embed_obj, "weight"):
        return embed_obj.weight.data
    if isinstance(embed_obj, dict):
        for key in ("weight", "embedding.weight", "model.embed_tokens.weight"):
            if key in embed_obj and isinstance(embed_obj[key], torch.Tensor):
                return embed_obj[key]
        for value in embed_obj.values():
            if isinstance(value, torch.Tensor):
                return value
    raise TypeError(f"Unsupported embedding object type: {type(embed_obj)}")


def _resolve_scene_id(image_path, scene_id):
    if scene_id:
        return scene_id
    image_name = os.path.basename(image_path)
    stem, _ = os.path.splitext(image_name)
    return stem or image_name


def main():
    parser = argparse.ArgumentParser(description="Generate RSFT Dataset for Heavy Truck")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_candidates", type=int, default=16, help="每次脑补的轨迹数量 (Batch Size)")
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--processor_path", type=str, required=True)
    parser.add_argument("--text_embedding_path", type=str, required=True)
    parser.add_argument("--image_embedding_path", type=str, required=True)
    parser.add_argument("--image_path", type=str, required=True, help="测试图片路径")
    parser.add_argument("--chunk_size", type=int, default=1, help="每次采样的子批大小，显存不足时可保持为 1")
    parser.add_argument("--discrete_fm_steps", type=int, default=20, help="离散 Flow Matching 采样步数，越大越稳定")
    parser.add_argument("--max_new_tokens", type=int, default=96, help="Assistant 最大生成 token 数")
    parser.add_argument("--output_jsonl", type=str, default="truck_rsft_dataset.jsonl")
    parser.add_argument("--scene_id", type=str, default=None, help="可选场景 ID；未提供时从 image_path 文件名推断")
    args = parser.parse_args()

    # 初始化单卡/多卡环境 (为了简化数据生成，建议先单卡跑)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if "WORLD_SIZE" in os.environ:
        dist.init_process_group("nccl", rank=int(os.environ.get("RANK", 0)), world_size=int(os.environ.get("WORLD_SIZE", 1)))
    torch.cuda.set_device(local_rank)
    set_seed(args.seed)
    cudnn.benchmark = True
    device = torch.device(f"cuda:{local_rank}")

    print("🚀 初始化重卡 RSFT 生成引擎...")
    vl_chat_processor = VLChatProcessor.from_pretrained(args.processor_path)
    num_tokens = [f"{x:.2f}" for x in np.linspace(-100, 100, 20001)]

    # 贴上版本兼容补丁
    from fudoki.janus.models import MultiModalityCausalLM
    if not hasattr(MultiModalityCausalLM, "all_tied_weights_keys"):
        MultiModalityCausalLM.all_tied_weights_keys = {}

    model = instantiate_model(args.checkpoint_path).to(device, dtype=torch.float32)
    model.eval()

    # 🌟 1. 加载官方词表权重并检查兼容性
    # 🔓 解除 PyTorch 2.6 的安全锁
    embed_obj = torch.load(args.text_embedding_path, map_location="cpu", weights_only=False)
    embed_weights = _extract_embedding_weight(embed_obj)

    if embed_weights.ndim != 2:
        raise ValueError("Expected a 2D embedding weight tensor from text_embedding_path.")

    model_embed_dim = model.language_model.get_input_embeddings().weight.shape[1]
    source_embed_dim = embed_weights.shape[1]
    scene_id_value = _resolve_scene_id(args.image_path, args.scene_id)

    num_tokens_length = len(num_tokens)
    vl_chat_processor.tokenizer.add_tokens(num_tokens)
    model.language_model.resize_token_embeddings(VOCABULARY_SIZE_TXT + num_tokens_length)

    if source_embed_dim > model_embed_dim:
        adapted_embed_weights = embed_weights[:, :model_embed_dim]
        print(
            "⚠️ text_embedding 隐藏维度大于 checkpoint，"
            f"将截断后注入 (source_dim={source_embed_dim}, target_dim={model_embed_dim})"
        )
    elif source_embed_dim < model_embed_dim:
        pad_width = model_embed_dim - source_embed_dim
        pad_tensor = torch.zeros(embed_weights.shape[0], pad_width, dtype=embed_weights.dtype)
        adapted_embed_weights = torch.cat([embed_weights, pad_tensor], dim=1)
        print(
            "⚠️ text_embedding 隐藏维度小于 checkpoint，"
            f"将补零后注入 (source_dim={source_embed_dim}, target_dim={model_embed_dim})"
        )
    else:
        adapted_embed_weights = embed_weights

    input_embedding_weight = model.language_model.get_input_embeddings().weight.data
    print(
        "📥 正在将官方坐标词表权重注入大模型... "
        f"(source={tuple(embed_weights.shape)} -> adapted={tuple(adapted_embed_weights.shape)} -> target={tuple(input_embedding_weight.shape)})"
    )

    vocab_to_copy = min(adapted_embed_weights.shape[0], input_embedding_weight.shape[0])
    source_weight = adapted_embed_weights.to(device=device, dtype=input_embedding_weight.dtype)

    with torch.no_grad():
        input_embedding_weight[:vocab_to_copy] = source_weight[:vocab_to_copy]

        if hasattr(model.language_model, "lm_head"):
            lm_head_weight = model.language_model.lm_head.weight.data
            lm_vocab_to_copy = min(vocab_to_copy, lm_head_weight.shape[0])
            lm_head_weight[:lm_vocab_to_copy] = source_weight[:lm_vocab_to_copy]

    vocab_size_txt = model.language_model.get_input_embeddings().weight.shape[0]

    cfg_weighted_model = CFGScaledModel(model=model, g_or_u='understanding')
    
    with torch.no_grad():
        path_txt = MixtureDiscreteSoftmaxProbPath(mode='text', embedding_path=args.text_embedding_path)
        path_txt.set_embedding(model.language_model.get_input_embeddings())
        path_img = MixtureDiscreteSoftmaxProbPath(mode='image', embedding_path=args.image_embedding_path)
        
        solver = MixtureDiscreteSoftmaxEulerSolver(
            model=cfg_weighted_model, path_txt=path_txt, path_img=path_img,
            vocabulary_size_txt=vocab_size_txt,
            vocabulary_size_img=VOCABULARY_SIZE_IMG,
        )

        # 1. 准备图片
        img = Image.open(args.image_path).convert("RGB")
        transform = transforms.Compose([
            transforms.Lambda(resize_pad), transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        ])
        img_tensor = transform(img).unsqueeze(0).to(device) # [1, C, H, W]

        # 2. 准备 Prompt
        prompt_content = (
            "Here is front views of a driving vehicle:\n<image_placeholder>\n"
            "The navigation information is: straight\n"
            "The current position is (0.00,0.00)\n"
            "Current velocity is: (8.34,0.18)  and current accelerate is: (-0.83,0.28)\n"
            "Predict the optimal driving action for the next 4 seconds with 8 new waypoints.\n"
            "Return ONLY 16 comma-separated numbers in this exact format:\n"
            "x1,y1,x2,y2,x3,y3,x4,y4,x5,y5,x6,y6,x7,y7,x8,y8\n"
            "Do not output words, brackets, or any extra symbols."
        )
        conversation = [{"role": "User", "content": prompt_content}, {"role": "Assistant", "content": ""}]
        sft_format = vl_chat_processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conversation, sft_format=vl_chat_processor.sft_format, system_prompt=vl_chat_processor.system_prompt,
        )

        # Tokenize (此处复用了你 infer.py 中非常标准的逻辑)
        input_ids = vl_chat_processor.tokenizer.encode(sft_format)
        input_ids = torch.LongTensor(input_ids)
        image_indices = (input_ids == vl_chat_processor.image_id).nonzero()
        input_ids, _ = vl_chat_processor.add_image_token(image_indices=image_indices, input_ids=input_ids)
        
        txt_max_length, img_len = 500, IMG_LEN
        rows_to_pad = txt_max_length + img_len - input_ids.shape[0]
        input_ids = torch.concat([input_ids, torch.LongTensor([vl_chat_processor.pad_id]).repeat(rows_to_pad)], dim=0)
        attention_mask = torch.ones((input_ids.shape[0]), dtype=torch.bool)
        
        image_expanded_token_mask = (input_ids == vl_chat_processor.image_id).to(dtype=int)
        input_ids[torch.where(image_expanded_token_mask == 1)[0]] = 0

        split_token = vl_chat_processor.tokenizer.encode("Assistant:", add_special_tokens=False)
        text_expanded_token_mask = torch.zeros_like(image_expanded_token_mask)
        start_index = -1
        for j in range(len(input_ids) - len(split_token) + 1):
            if input_ids[j:j + len(split_token)].numpy().tolist() == split_token:
                start_index = j
                break
        if start_index == -1:
            raise ValueError("Split token 'Assistant:' not found in input_ids")

        generation_start = start_index + len(split_token)
        generation_end = min(generation_start + max(1, args.max_new_tokens), input_ids.shape[0])
        text_expanded_token_mask[generation_start:generation_end] = 1

        total_candidates = args.num_candidates
        chunk_size = max(1, min(args.chunk_size, total_candidates))
        print(f"🧠 正在脑补 {total_candidates} 条不同的行驶轨迹 (Flow Matching 解码中，分批大小={chunk_size})...")

        sentences = []
        generated = 0
        while generated < total_candidates:
            current_batch = min(chunk_size, total_candidates - generated)
            data_info = {
                'text_token_mask': text_expanded_token_mask.unsqueeze(0).repeat(current_batch, 1).to(device),
                'image_token_mask': image_expanded_token_mask.unsqueeze(0).repeat(current_batch, 1).to(device),
                'generation_or_understanding_mask': torch.zeros((current_batch, 1), dtype=torch.int, device=device),
                'attention_mask': attention_mask.unsqueeze(0).repeat(current_batch, 1).to(device),
                'understanding_img': img_tensor.repeat(current_batch, 1, 1, 1).unsqueeze(1),
                'has_understanding_img': torch.ones((current_batch, 1), dtype=torch.int, device=device)
            }
            input_ids_batch = input_ids.unsqueeze(0).repeat(current_batch, 1).to(device)

            x_0_txt = torch.randint(vocab_size_txt, input_ids_batch.shape, dtype=torch.long, device=device)
            x_init = x_0_txt * data_info['text_token_mask'] + input_ids_batch * (1 - data_info['text_token_mask'])

            synthetic_samples = solver.sample(
                x_init=x_init, step_size=1.0 / max(1, args.discrete_fm_steps), verbose=False, return_intermediates=False,
                div_free=0, dtype_categorical=torch.float32, datainfo=data_info, cfg_scale=0,
            )
            generated_ids = synthetic_samples[:, generation_start:generation_end]
            sentences.extend(vl_chat_processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=False))
            generated += current_batch
        
        # 3. 开始用重卡函数“海选”最优轨迹
        best_score = float('inf')
        best_sentence = ""
        best_waypoints = []
        
        print("\n📊 轨迹打分排行榜 (惩罚分越低越好):")
        for i, sentence in enumerate(sentences):
            waypoints, _ = extract_number_pairs(sentence, k=8)
            score = evaluate_truck_trajectory(waypoints)
            print(f"轨迹 {i+1}: 分数={score:.2f} | 提取点数={len(waypoints)} | {sentence[:50]}...")
            
            if score < best_score and len(waypoints) == 8:
                best_score = score
                best_waypoints = waypoints
                best_sentence = ",".join(f"{x:.2f},{y:.2f}" for x, y in waypoints)

        # 4. 保存最好的轨迹，作为微调的 Ground Truth
        if best_sentence:
            print(f"\n🏆 获胜轨迹 (分数 {best_score:.2f}): {best_sentence}")
            
            dataset_entry = {
                "scene_id": scene_id_value,
                "image": args.image_path,
                "prompt": prompt_content,
                "response": best_sentence, # 这是重卡物理法则认证的最优解（规范化 8 点坐标）
                "waypoints": best_waypoints,
                "reward_score": best_score
            }
            
            with open(args.output_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps(dataset_entry, ensure_ascii=False) + "\n")
            print(f"💾 已将此最优数据保存至 {args.output_jsonl}")
        else:
            print("❌ 本轮没有生成任何合法的 8 点轨迹。")

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()

if __name__ == "__main__":
    main()