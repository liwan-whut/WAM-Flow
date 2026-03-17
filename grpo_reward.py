import torch
import re

def truck_reward_func(completions, **kwargs):
    """
    专为 WAM-Flow GRPO 微调设计的重卡奖励函数。
    completions: TRL 框架传进来的字符串列表，包含了大模型生成的多个候选轨迹序列文本。
    返回: 对应的奖励值列表 (float)
    """
    rewards = []
    dt = 0.5 # WAM-Flow 默认的航点时间间隔 (0.5秒)
    
    for text in completions:
        # 处理 TRL 可能传入的嵌套列表格式
        if isinstance(text, list):
            text = text[-1]['content']
            
        try:
            # 1. 正则解析：将大模型生成的字符串 (如 "3.98,0.03,7.71...") 提取为浮点数列表
            nums = [float(x) for x in re.findall(r'-?\d+\.\d+|-?\d+', text)]
            
            # 2. 格式约束：如果模型胡言乱语（没有生成正好 16 个数字=8个点坐标），直接给致命惩罚
            if len(nums) != 16:
                rewards.append(-1000.0)
                continue
            
            # 3. 构造物理张量 [1, 8, 2]
            trajectory = torch.tensor(nums).reshape(1, 8, 2)
            
            # --- 植入你的重卡物理评估引擎 ---
            x = trajectory[:, :, 0]
            y = trajectory[:, :, 1]
            dx = x[:, 1:] - x[:, :-1]
            dy = y[:, 1:] - y[:, :-1]
            
            distances = torch.sqrt(dx**2 + dy**2)
            velocities = distances / dt
            accelerations = (velocities[:, 1:] - velocities[:, :-1]) / dt
            jerks = (accelerations[:, 1:] - accelerations[:, :-1]) / dt
            
            # 计算重卡的费油与震荡惩罚
            energy_penalty = torch.sum(accelerations**2, dim=1) * 0.5 + torch.sum(jerks**2, dim=1) * 2.0
            
            # 4. 惩罚转奖励：强化学习求最大值，所以加负号
            reward = -energy_penalty.item()
            
            # 稍微限制一下下界，防止早期的疯狂轨迹导致梯度爆炸
            reward = max(reward, -1000.0) 
            
            rewards.append(reward)
            
        except Exception as e:
            # 解析失败（模型生成的不是数字文本），同样给致命惩罚
            rewards.append(-1000.0)
            
    return rewards


if __name__ == "__main__":
    # 模拟 GRPO 训练时，大模型吐出的三条不同文本（completions）
    simulated_outputs = [
        # 1. 之前 496 惩罚的“抽风”直道轨迹
        "3.98,0.03,7.71,0.15,11.16,0.24,14.76,0.37,18.16,0.43,22.42,0.63,26.07,0.87,29.55,0.87",
        
        # 2. 我们人为构造的“完美匀速直道”轨迹 (每个点 x 严格相差 4.0，y 为 0)
        "4.0,0.0, 8.0,0.0, 12.0,0.0, 16.0,0.0, 20.0,0.0, 24.0,0.0, 28.0,0.0, 32.0,0.0",
        
        # 3. 模型乱生成的废话文本（Hallucination）
        "The weather is very nice today."
    ]
    
    print("🚦 正在测试 GRPO 奖励模型...")
    test_rewards = truck_reward_func(simulated_outputs)
    
    print(f"原始抽风轨迹的奖励分: {test_rewards[0]:.2f}")
    print(f"完美匀速轨迹的奖励分: {test_rewards[1]:.2f}")
    print(f"乱码废话轨迹的奖励分: {test_rewards[2]:.2f}")