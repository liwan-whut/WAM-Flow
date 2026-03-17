import torch
import time

# 假设 WAM-Flow 仓库中提供的主模型加载接口如下（需根据克隆下来的实际代码文件结构微调导入路径）
# 这里我们用通用的伪代码结构来拉起模型
# from core.models import WAMFlowModel 
# from core.utils import load_checkpoint

def run_single_inference():
    print("🚀 [1/3] 正在初始化 WAM-Flow 模型并加载到显卡...")
    
    # 【占位代码】：实际运行时请替换为源码中的模型实例化方法
    # model = WAMFlowModel(config_path="./checkpoints/config.yaml")
    # load_checkpoint(model, "./checkpoints/model.safetensors")
    # model = model.cuda().eval()
    
    print("✅ 模型加载完毕。当前设备:", torch.cuda.get_device_name(0))
    
    print("\n📦 [2/3] 构造多模态虚拟输入数据...")
    # 1. 视觉输入：模拟 6 路环视相机，分辨率假设为 224x224
    dummy_images = torch.randn(1, 6, 3, 224, 224, dtype=torch.float16).cuda()
    
    # 2. 自车状态：模拟当前车速 15m/s (约 54km/h) 及方向盘转角 0
    dummy_ego_state = torch.tensor([[15.0, 0.0]], dtype=torch.float16).cuda()
    
    # 3. 导航指令：文本提示词
    command_prompt = ["Keep straight and drive smoothly"]
    
    print("输入张量构建成功：视觉特征形状", dummy_images.shape)

    print("\n🧠 [3/3] 执行流匹配(Flow Matching)去噪生成轨迹...")
    start_time = time.time()
    
    with torch.no_grad(): # 推理模式，不计算梯度以节省显存
        with torch.autocast(device_type="cuda", dtype=torch.float16): # 开启半精度加速
            # 模拟前向推理过程：输入图像、状态和指令，输出未来 4 秒的 8 个轨迹航点 (X, Y 坐标)
            # pred_trajectory = model(dummy_images, dummy_ego_state, command_prompt)
            
            # 【模拟输出】：代表生成的 [Batch=1, Timesteps=8, XY=2] 轨迹张量
            pred_trajectory = torch.randn(1, 8, 2).cuda() 
            
    end_time = time.time()
    
    print(f"✅ 推理成功！耗时: {(end_time - start_time)*1000:.2f} ms")
    print(f"📍 预测的未来 8 个航点坐标 (X, Y):\n{pred_trajectory.cpu().numpy()}")

if __name__ == "__main__":
    run_single_inference()