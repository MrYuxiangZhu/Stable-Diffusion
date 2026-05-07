#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stable Diffusion 1.0 推理脚本（手写版）

本脚本从头手写了 Stable Diffusion 的完整推理流程，是教学性质的实现。
与直接调用 pipe(prompt=...) 的封装版不同，这里显式展示了每个组件的工作原理。

核心步骤：
1. 加载模型组件：tokenizer、text_encoder、unet、vae、scheduler
2. 对提示词进行文本编码
3. 初始化 latent 空间的随机噪声
4. 循环执行去噪操作（DDIM调度）
5. 应用 Classifier-Free Guidance 引导生成
6. 使用 VAE 解码 latent 为最终图像
"""

# =============================================================================
# 导入标准库和第三方库
# =============================================================================

from pathlib import Path  # Pathlib 提供的面向对象的路径操作，比 os.path 更现代化

# 核心深度学习框架
import torch  # PyTorch：用于张量运算、模型加载、GPU加速等核心计算

# Hugging Face Diffusers 库：提供预训练的扩散模型组件
from diffusers import (
    AutoencoderKL,       # VAE（变分自编码器）：用于 latent 空间和图像空间的相互转换
    DDIMScheduler,        # DDIM 调度器：控制去噪过程的噪声调度策略
    UNet2DConditionModel # UNet 模型：扩散模型的核心，负责预测噪声
)

from PIL import Image  # PIL：Python Imaging Library，用于图像的保存和基本处理

# Hugging Face Transformers 库：提供预训练的 CLIP 模型组件
from transformers import (
    CLIPTextModel,  # CLIP 文本编码器：将文本提示词转换为向量表示
    CLIPTokenizer   # CLIP 分词器：将文本分割成 token（词元）序列
)


# =============================================================================
# 辅助函数
# =============================================================================

def validate_size(height: int, width: int) -> None:
    """
    验证输出图像的尺寸是否满足 Stable Diffusion 的要求。
    
    Stable Diffusion 的 VAE 采用基于 8 倍下采样的编码方式，
    因此输入/输出图像的尺寸必须能被 8 整除，否则会在 latent 空间转换时出错。
    
    参数:
        height: 输出图像高度（像素）
        width: 输出图像宽度（像素）
        
    异常:
        ValueError: 当 height 或 width 不能被 8 整除时抛出
    """
    # 检查尺寸是否能被 8 整除（VAE 的下采样倍数）
    if height % 8 != 0 or width % 8 != 0:
        raise ValueError("height and width must both be multiples of 8.")
    
    # 如果尺寸小于 512，给出警告提示（可能影响生成质量）
    if height < 512 or width < 512:
        print("Warning: image sizes smaller than 512 may reduce output quality.")


def get_device_and_dtype() -> tuple[str, torch.dtype]:
    """
    自动检测可用的计算设备并返回对应的数据类型。
    
    CUDA（GPU）环境使用 float16（半精度）可以显著减少显存占用，
    而 CPU 环境只能使用 float32（单精度），因为大多数 CPU 不支持半精度运算。
    
    返回:
        tuple[str, torch.dtype]: 
            - device: "cuda" 或 "cpu"
            - dtype: torch.float16 或 torch.float32
    """
    if torch.cuda.is_available():
        # GPU 可用：使用 CUDA 设备 + 半精度（减少 50% 显存占用）
        return "cuda", torch.float16
    # 无 GPU：使用 CPU + 单精度（CPU 不支持半精度）
    return "cpu", torch.float32


# =============================================================================
# 模型加载函数
# =============================================================================

def load_models(
    model_id: str,          # Hugging Face 模型 ID（如 "CompVis/stable-diffusion-v1-4"）
    device: str,             # 计算设备（"cuda" 或 "cpu"）
    dtype: torch.dtype       # 数据精度（float16 或 float32）
) -> tuple[CLIPTokenizer, CLIPTextModel, AutoencoderKL, UNet2DConditionModel, DDIMScheduler]:
    """
    加载 Stable Diffusion 的所有核心模型组件。
    
    Stable Diffusion 由以下组件构成：
    - CLIPTokenizer: 将文本分词为 token
    - CLIPTextModel: 将 token 编码为文本嵌入向量
    - AutoencoderKL (VAE): 在像素空间和 latent 空间之间转换
    - UNet2DConditionModel: 核心扩散模型，预测噪声
    - DDIMScheduler: 调度去噪过程中的时间步
    
    参数:
        model_id: Hugging Face 上的模型标识符
        device: 模型将被加载到的设备
        dtype: 模型权重的数据精度
        
    返回:
        包含所有模型组件的元组
    """
    # 1. 加载分词器：将文本转换为 token ID 序列
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    
    # 2. 加载文本编码器：将 token 序列转换为文本嵌入向量（77 × 768 维）
    #    torch_dtype 参数指定加载后的权重精度
    text_encoder = CLIPTextModel.from_pretrained(
        model_id,
        subfolder="text_encoder",
        torch_dtype=dtype,
    ).to(device)  # 将模型移动到指定设备（GPU 或 CPU）
    
    # 3. 加载 VAE（变分自编码器）：
    #    - 编码器：将图像压缩到 latent 空间（8倍下采样）
    #    - 解码器：将 latent 恢复为图像
    vae = AutoencoderKL.from_pretrained(
        model_id,
        subfolder="vae",
        torch_dtype=dtype,
    ).to(device)
    
    # 4. 加载 UNet 模型：
    #    核心扩散模型，输入是带噪声的 latent + 文本条件，输出是预测的噪声
    unet = UNet2DConditionModel.from_pretrained(
        model_id,
        subfolder="unet",
        torch_dtype=dtype,
    ).to(device)
    
    # 5. 加载 DDIM 调度器：
    #    DDIM (Denoising Diffusion Implicit Models) 是一种更高效的去噪方法，
    #    可以用更少的步数达到较好的效果
    scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")
    
    # 如果使用 GPU，开启 VAE 的切片模式以节省显存
    # 切片模式会将输入分成多个小块分别处理，减少峰值显存占用
    if device == "cuda":
        vae.enable_slicing()
    
    return tokenizer, text_encoder, vae, unet, scheduler


# =============================================================================
# 文本编码函数
# =============================================================================

def encode_prompt(
    tokenizer: CLIPTokenizer,        # 分词器
    text_encoder: CLIPTextModel,      # 文本编码器
    prompt: str,                      # 正向提示词（想要的内容）
    negative_prompt: str,             # 负向提示词（不想要的内容）
    num_images: int,                  # 要生成的图片数量
    device: str,                      # 计算设备
    do_classifier_free_guidance: bool # 是否启用 Classifier-Free Guidance
) -> torch.Tensor:
    """
    将文本提示词编码为文本嵌入向量。
    
    Classifier-Free Guidance (CFG) 是一种引导生成的技术：
    - 编码正向提示词得到正向嵌入
    - 编码负向提示词得到负向嵌入
    - 最终嵌入 = 负向嵌入 + guidance_scale × (正向嵌入 - 负向嵌入)
    
    这种方法可以在不训练额外分类器的情况下引导模型生成期望的内容。
    
    参数:
        tokenizer: 分词器，用于将文本转换为 token ID
        text_encoder: 文本编码器，将 token 转换为向量
        prompt: 用户想要生成内容的描述
        negative_prompt: 用户不想要的内容描述
        num_images: 需要生成的图片数量（文本会被复制相应次数）
        device: 计算设备
        do_classifier_free_guidance: 是否启用 CFG
        
    返回:
        文本嵌入向量，形状为 (num_images, seq_len, embed_dim)
        如果启用 CFG，长度会翻倍（前半是负向，后半是正向）
    """
    # 1. 准备正向提示词列表（每个图片一个提示词）
    prompts = [prompt] * num_images
    
    # 2. 使用分词器将文本转换为 token ID
    text_inputs = tokenizer(
        prompts,
        padding="max_length",           # 填充到最大长度（通常是77个token）
        max_length=tokenizer.model_max_length,  # CLIP 的最大长度是 77
        truncation=True,                 # 如果超过最大长度则截断
        return_tensors="pt",             # 返回 PyTorch 张量
    )
    
    # 3. 使用文本编码器将 token 编码为嵌入向量
    # 输入：token ID 序列 (batch_size, 77)
    # 输出：嵌入向量 (batch_size, 77, 768)
    prompt_embeds = text_encoder(text_inputs.input_ids.to(device))[0]
    
    # 如果不启用 CFG，直接返回正向嵌入
    if not do_classifier_free_guidance:
        return prompt_embeds
    
    # 4. 启用 CFG：同样编码负向提示词
    negative_prompts = [negative_prompt] * num_images
    negative_inputs = tokenizer(
        negative_prompts,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    
    # 5. 编码负向提示词得到负向嵌入
    negative_embeds = text_encoder(negative_inputs.input_ids.to(device))[0]
    
    # 6. 在 batch 维度上拼接负向和正向嵌入
    # 输出形状：(2 * num_images, 77, 768)
    # 前 num_images 个是负向嵌入，后 num_images 个是正向嵌入
    return torch.cat([negative_embeds, prompt_embeds], dim=0)


# =============================================================================
# Latent 初始化函数
# =============================================================================

def prepare_latents(
    unet: UNet2DConditionModel,     # UNet 模型（用于获取 in_channels 配置）
    scheduler: DDIMScheduler,       # 调度器（用于获取初始噪声sigma）
    num_images: int,                # 要生成的图片数量
    height: int,                    # 输出图像高度
    width: int,                     # 输出图像宽度
    dtype: torch.dtype,            # 数据精度
    device: str,                    # 计算设备
    generator: torch.Generator,     # 随机数生成器（用于可复现性）
) -> torch.Tensor:
    """
    准备初始的随机噪声 latent。
    
    Stable Diffusion 的工作流程是在 latent 空间（压缩后的空间）中操作的。
    VAE 将 512×512 的图像压缩到 64×64 的 latent 空间（8倍下采样），
    这样可以大大减少计算量和显存需求。
    
    初始 latent 是纯噪声，然后在去噪循环中逐渐变成有意义的图像。
    
    参数:
        unet: UNet 模型，提供 in_channels 配置
        scheduler: DDIM 调度器，提供 init_noise_sigma
        num_images: 要生成的图片数量
        height: 输出图像高度
        width: 输出图像宽度
        dtype: 数据精度
        device: 计算设备
        generator: 随机数生成器（保证结果可复现）
        
    返回:
        初始化的 latent 张量，形状为 (num_images, in_channels, latent_h, latent_w)
        latent 尺寸是图像尺寸的 1/8（例如 512×512 → 64×64）
    """
    # 计算 latent 空间的尺寸（图像尺寸 / 8）
    # 这是因为 VAE 编码器做了 8 倍下采样
    latent_height = height // 8
    latent_width = width // 8
    
    # 生成标准正态分布的随机噪声
    # 形状：(batch_size, channels, height, width)
    # - unet.config.in_channels: 通常是 4（SD 1.x）
    # - 使用 generator 保证随机性可复现
    latents = torch.randn(
        (num_images, unet.config.in_channels, latent_height, latent_width),
        generator=generator,  # 随机数生成器，用于可复现性
        device=device,        # 在指定设备上创建
        dtype=dtype,          # 使用指定精度
    )
    
    # 根据调度器的要求缩放初始噪声
    # 不同调度器可能对噪声的尺度有不同的要求
    # DDIMScheduler 通常会返回 1.0，所以这里实际上不改变噪声幅度
    return latents * scheduler.init_noise_sigma


# =============================================================================
# 去噪循环函数
# =============================================================================

def run_denoising_loop(
    unet: UNet2DConditionModel,      # UNet 模型（预测噪声）
    scheduler: DDIMScheduler,        # DDIM 调度器（控制去噪步骤）
    latents: torch.Tensor,           # 当前状态的 latent
    prompt_embeds: torch.Tensor,     # 文本嵌入向量
    guidance_scale: float,           # CFG 引导强度（>1.0 启用 CFG）
) -> torch.Tensor:
    """
    执行完整的去噪循环，逐步将噪声 latent 转换为图像 latent。
    
    DDIM 去噪过程：
    1. 从纯噪声开始（t=T）
    2. 逐步减少噪声（t 从大到小）
    3. 最终得到清晰的图像 latent（t=0）
    
    每一步：
    - UNet 预测当前步的噪声
    - 调度器根据预测的噪声计算下一步的 latent
    
    参数:
        unet: UNet 模型，用于预测噪声
        scheduler: DDIM 调度器，控制时间步和去噪逻辑
        latents: 当前状态的 latent（初始是纯噪声）
        prompt_embeds: 文本嵌入（包含负向和正向的拼接）
        guidance_scale: CFG 强度，>1.0 时启用引导
        
    返回:
        去噪完成后的 latent 张量
    """
    # 判断是否启用 Classifier-Free Guidance
    do_classifier_free_guidance = guidance_scale > 1.0
    
    # 遍历调度器定义的所有时间步
    # scheduler.timesteps 是一个从大到小的序列，如 [981, 961, 941, ...]
    for timestep in scheduler.timesteps:
        # ===== 准备 UNet 输入 =====
        
        # 如果启用 CFG，需要在 batch 维度复制 latent
        # 因为 prompt_embeds 包含了负向和正向，需要分别处理
        # 复制后：(2 * batch_size, channels, height, width)
        latent_model_input = (
            torch.cat([latents] * 2) if do_classifier_free_guidance else latents
        )
        
        # 调度器对输入进行缩放（某些调度器需要）
        # 不同调度器可能有不同的预处理步骤
        latent_model_input = scheduler.scale_model_input(latent_model_input, timestep)
        
        # ===== UNet 噪声预测 =====
        
        # UNet 接收：
        # - latent_model_input: 当前带噪声的 latent
        # - timestep: 当前时间步
        # - encoder_hidden_states: 文本嵌入（条件信息）
        # 输出：预测的噪声
        noise_pred = unet(
            latent_model_input,
            timestep,
            encoder_hidden_states=prompt_embeds,  # 文本条件
        ).sample  # 提取预测的噪声样本
        
        # ===== 应用 Classifier-Free Guidance =====
        
        if do_classifier_free_guidance:
            # 将预测的噪声按 batch 维度分割为两部分
            # 前半是负向预测，后半是正向预测
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            
            # CFG 公式：uncond + scale × (text - uncond)
            # 效果是增强正向提示词的影响，抑制负向提示词的影响
            noise_pred = noise_pred_uncond + guidance_scale * (
                noise_pred_text - noise_pred_uncond
            )
        
        # ===== 调度器更新 latent =====
        
        # 调度器根据预测的噪声执行一步去噪
        # 返回下一步的 latent
        latents = scheduler.step(noise_pred, timestep, latents).prev_sample
    
    return latents  # 返回去噪完成后的 latent


# =============================================================================
# Latent 解码函数
# =============================================================================

def decode_latents(vae: AutoencoderKL, latents: torch.Tensor) -> list[Image.Image]:
    """
    将去噪完成后的 latent 解码为实际的图像。
    
    VAE 的解码器将 latent 空间转换回像素空间：
    - 输入：64×64 的 latent
    - 输出：512×512 的图像（8倍上采样）
    
    解码后的像素值需要归一化到 [0, 1] 范围，
    最后转换为 PIL Image 格式以便保存。
    
    参数:
        vae: VAE 解码器
        latents: 去噪完成后的 latent（已在 latent 空间）
        
    返回:
        PIL Image 对象列表
    """
    # 1. 缩放 latent 以匹配 VAE 的期望输入范围
    # VAE 使用缩放因子来处理 latent 空间的方差
    latents = latents / vae.config.scaling_factor
    
    # 2. 使用 VAE 解码器将 latent 转换为图像
    image = vae.decode(latents).sample
    
    # 3. 归一化图像到 [0, 1] 范围
    # VAE 输出的范围通常是 [-1, 1]，需要转换到 [0, 1]
    image = (image / 2 + 0.5).clamp(0, 1)
    
    # 4. 转换为 numpy 数组（格式：NCHW → NHWC）
    # - detach(): 分离计算图，避免梯度跟踪
    # - cpu(): 移动到 CPU（PIL 不支持 CUDA 张量）
    # - permute(0, 2, 3, 1): 通道从 CHW 转为 HWC
    # - float(): 确保是 float32 类型
    # - numpy(): 转换为 numpy 数组
    image = image.detach().cpu().permute(0, 2, 3, 1).float().numpy()
    
    # 5. 转换为 PIL Image 列表
    images = []
    for image_array in image:
        # 将 [0, 1] 的浮点数转换为 [0, 255] 的整数
        # uint8 是 PNG/JPEG 等常见图像格式使用的格式
        pil_image = Image.fromarray((image_array * 255).round().astype("uint8"))
        images.append(pil_image)
    
    return images


# =============================================================================
# 主函数
# =============================================================================

def main() -> None:
    """
    Stable Diffusion 推理流程的主函数。
    
    完整的生成流程：
    1. 设置超参数（模型、提示词、尺寸等）
    2. 验证参数
    3. 创建输出目录
    4. 检测设备并设置精度
    5. 加载所有模型组件
    6. 编码提示词
    7. 准备初始噪声
    8. 执行去噪循环
    9. 解码 latent 为图像
    10. 保存图像
    """
    # ===== 1. 超参数设置 =====
    
    # Hugging Face 模型 ID
    # CompVis/stable-diffusion-v1-4: 官方发布的第一个公开版本
    # 其他可选：runwayml/stable-diffusion-v1-5（需要登录同意协议）
    model_id = "CompVis/stable-diffusion-v1-4"
    
    # 生成内容的文字描述（英文效果最好）
    prompt = "a photo of an astronaut riding a horse on mars"
    
    # 不希望出现的内容描述
    negative_prompt = "blurry, low quality, distorted, deformed"
    
    # 输出图像尺寸（必须能被 8 整除）
    height = 512  # 图像高度
    width = 512   # 图像宽度
    
    # 采样参数
    steps = 30          # 去噪步数，越多越慢但通常质量更好
    guidance_scale = 7.5  # CFG 强度，7-8.5 是常用范围
    
    # 生成控制
    num_images = 1  # 一次生成的图片数量
    seed = 1         # 随机种子，用于结果复现
    
    # 输出设置
    output_dir = "outputs"  # 输出目录
    
    # ===== 2. 验证参数 =====
    validate_size(height, width)
    
    # ===== 3. 创建输出目录 =====
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    
    # ===== 4. 设备检测和精度设置 =====
    device, dtype = get_device_and_dtype()
    
    # 创建随机数生成器并设置种子（保证结果可复现）
    generator = torch.Generator(device=device).manual_seed(seed)
    
    # ===== 5. 加载模型组件 =====
    tokenizer, text_encoder, vae, unet, scheduler = load_models(
        model_id, device, dtype
    )
    
    # 设置去噪步数（调度器会根据这个生成时间步序列）
    scheduler.set_timesteps(steps, device=device)
    
    # ===== 6. 编码提示词 =====
    # 判断是否启用 CFG
    do_classifier_free_guidance = guidance_scale > 1.0
    
    # 将文本编码为嵌入向量
    prompt_embeds = encode_prompt(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_images=num_images,
        device=device,
        do_classifier_free_guidance=do_classifier_free_guidance,
    )
    
    # ===== 7. 准备初始 latent =====
    latents = prepare_latents(
        unet=unet,
        scheduler=scheduler,
        num_images=num_images,
        height=height,
        width=width,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    
    # ===== 8-9. 执行去噪和解码 =====
    # 使用 inference_mode() 禁用梯度计算，节省显存
    with torch.inference_mode():
        # 去噪循环：将噪声 latent 转换为清晰图像 latent
        latents = run_denoising_loop(
            unet=unet,
            scheduler=scheduler,
            latents=latents,
            prompt_embeds=prompt_embeds,
            guidance_scale=guidance_scale,
        )
        
        # 解码 latent 为 PIL Image
        images = decode_latents(vae, latents)
    
    # ===== 10. 保存图像 =====
    for index, image in enumerate(images, start=1):
        # 生成文件名：generated_01.png, generated_02.png, ...
        image_path = output_dir_path / f"generated_{index:02d}.png"
        
        # 保存为 PNG 格式
        image.save(image_path)
        
        # 打印保存路径
        print(f"Saved image to: {image_path}")


# =============================================================================
# 程序入口
# =============================================================================

if __name__ == "__main__":
    # 当直接运行此脚本时执行 main() 函数
    # 当作为模块导入时不执行（其他脚本 import 时）
    main()
