import torch

def calculate_truck_penalty(trajectory, dt=0.5):
    """
    计算重卡轨迹的安全与节能惩罚项
    trajectory: 预测的轨迹张量，形状为 [batch_size, num_waypoints, 2]
    dt: 航点之间的时间间隔（秒）
    """
    # 提取 x 和 y 坐标
    x = trajectory[:, :, 0]
    y = trajectory[:, :, 1]
    
    # 1. 计算相邻点之间的位移差 (delta x, delta y)
    dx = x[:, 1:] - x[:, :-1]
    dy = y[:, 1:] - y[:, :-1]
    
    # 2. 计算速度 v (距离 / 时间)
    distances = torch.sqrt(dx**2 + dy**2)
    velocities = distances / dt
    
    # 3. 计算加速度 a (速度的变化率)
    accelerations = (velocities[:, 1:] - velocities[:, :-1]) / dt
    
    # 4. 计算急动度 Jerk (加速度的变化率)
    jerks = (accelerations[:, 1:] - accelerations[:, :-1]) / dt
    
    # --- 构建惩罚函数 (论文核心公式) ---
    # 节能惩罚：极其严厉地惩罚不平顺的加速度和急动度
    energy_penalty = torch.sum(accelerations**2, dim=1) * 0.5 + torch.sum(jerks**2, dim=1) * 2.0
    
    # 安全惩罚：这里可以加入横向曲率计算（防止重卡转弯半径过小导致挂车折叠），此处先以占位符展示
    safety_penalty = 0.0 
    
    total_loss = energy_penalty + safety_penalty
    
    return {
        "velocities": velocities,
        "accelerations": accelerations,
        "jerks": jerks,
        "energy_penalty": energy_penalty,
        "total_loss": total_loss
    }

if __name__ == "__main__":
    # 把你刚才推理成功输出的 8 个坐标点拿过来测试（模拟 Batch Size = 1）
    dummy_trajectory = torch.tensor([[
        [3.98, 0.03],
        [7.71, 0.15],
        [11.16, 0.24],
        [14.76, 0.37],
        [18.16, 0.43],
        [22.42, 0.63],
        [26.07, 0.87],
        [29.55, 0.87]
    ]])
    
    results = calculate_truck_penalty(dummy_trajectory)
    
    print(" 重卡轨迹评估报告")
    print(f"生成的加速度序列:\n {results['accelerations'].numpy()}")
    print(f"生成的急动度(Jerk)序列:\n {results['jerks'].numpy()}")
    print(f"该轨迹的节能惩罚值(越大越费油): {results['energy_penalty'].item():.4f}")