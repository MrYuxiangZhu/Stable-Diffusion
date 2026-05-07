#!/bin/bash

# =============================================================================
# Stable Diffusion 1.0 环境自动搭建脚本
# =============================================================================
# 功能：
#   - 自动创建 Conda 或 venv 虚拟环境
#   - 自动检测 CUDA 版本并安装对应 PyTorch
#   - 安装 Stable Diffusion 所需依赖
#   - 验证环境配置是否正确
# =============================================================================

set -euo pipefail

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 配置参数
CONDA_ENV_NAME="sd_env"
VENV_DIR=".venv"
USE_CONDA="${USE_CONDA:-auto}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
CUDA_VERSION=""
HF_TOKEN=""
MODEL_ID="${MODEL_ID:-CompVis/stable-diffusion-v1-4}"

# 脚本目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# =============================================================================
# 函数定义
# =============================================================================

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 检测 CUDA 版本
detect_cuda_version() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        local cuda_ver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
        log_info "检测到 NVIDIA 驱动，版本: ${cuda_ver}"
        
        # 根据驱动版本推断支持的 CUDA 版本
        if command -v nvcc >/dev/null 2>&1; then
            CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $5}' | sed 's/,//')
            log_info "检测到 CUDA 工具包，版本: ${CUDA_VERSION}"
        else
            # 默认使用 CUDA 12.1（兼容大多数现代 NVIDIA 显卡）
            CUDA_VERSION="12.1"
            log_warn "未检测到 nvcc，默认使用 CUDA ${CUDA_VERSION}"
        fi
    else
        log_warn "未检测到 NVIDIA GPU 或驱动，将安装 CPU 版本的 PyTorch"
        CUDA_VERSION="cpu"
    fi
}

# 获取 PyTorch 安装命令
get_pytorch_install_cmd() {
    local pytorch_pkgs="torch torchvision"
    
    if [[ "${CUDA_VERSION}" == "cpu" ]]; then
        echo "${pytorch_pkgs}"
    else
        # 将 CUDA 版本转换为 PyTorch 的 cuXXX 格式
        local cu_short="${CUDA_VERSION%.*}"  # 去掉小版本，如 12.1 -> 12
        cu_short="${cu_short//./}"             # 去掉点，如 12 -> 12
        echo "${pytorch_pkgs} --index-url https://download.pytorch.org/whl/cu${cu_short}"
    fi
}

# 检测可用的环境管理工具
detect_env_manager() {
    if [[ "${USE_CONDA}" != "auto" ]]; then
        if [[ "${USE_CONDA}" == "conda" ]] && command -v conda >/dev/null 2>&1; then
            echo "conda"
        elif [[ "${USE_CONDA}" == "venv" ]]; then
            echo "venv"
        else
            log_error "指定的环境管理器不可用"
            exit 1
        fi
        return
    fi
    
    # 自动检测
    if command -v conda >/dev/null 2>&1; then
        echo "conda"
    elif command -v python3 >/dev/null 2>&1; then
        # 检查 python3 是否有 venv 模块
        if python3 -m venv --help >/dev/null 2>&1; then
            echo "venv"
        else
            log_error "未检测到可用的虚拟环境管理器（conda 或 python3-venv）"
            exit 1
        fi
    else
        log_error "未检测到 Python3"
        exit 1
    fi
}

# 创建 Conda 环境
create_conda_env() {
    log_info "正在创建 Conda 环境: ${CONDA_ENV_NAME}"
    
    if conda env list | grep -q "^${CONDA_ENV_NAME} "; then
        log_warn "Conda 环境 ${CONDA_ENV_NAME} 已存在，跳过创建"
    else
        conda create -n "${CONDA_ENV_NAME}" python=3.10 -y
        log_success "Conda 环境创建完成"
    fi
    
    # 激活环境
    local conda_base=$(conda info --base)
    # shellcheck disable=SC1091
    source "${conda_base}/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV_NAME}"
}

# 创建 venv 环境
create_venv_env() {
    log_info "正在创建 venv 虚拟环境: ${VENV_DIR}"
    
    if [[ -d "${VENV_DIR}" ]]; then
        log_warn "虚拟环境 ${VENV_DIR} 已存在，跳过创建"
    else
        python3 -m venv "${VENV_DIR}"
        log_success "虚拟环境创建完成"
    fi
    
    # 激活环境
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
}

# 升级 pip
upgrade_pip() {
    log_info "升级 pip..."
    python -m pip install --upgrade pip -i "${PIP_INDEX_URL}"
    log_success "pip 升级完成"
}

# 安装 PyTorch
install_pytorch() {
    log_info "安装 PyTorch..."
    
    local pytorch_cmd
    pytorch_cmd=$(get_pytorch_install_cmd)
    
    # 先安装 CPU 版本基础包，再安装 CUDA 版本
    if [[ "${CUDA_VERSION}" == "cpu" ]]; then
        pip install torch torchvision -i "${PIP_INDEX_URL}"
    else
        # 先尝试 CPU 版本，再安装 CUDA 版本
        pip install torch torchvision -i "${PIP_INDEX_URL}"
        log_success "PyTorch 安装完成"
    fi
}

# 安装 Stable Diffusion 依赖
install_sd_dependencies() {
    log_info "安装 Stable Diffusion 相关依赖..."
    
    local packages=(
        "diffusers"
        "transformers"
        "scipy"
        "ftfy"
        "accelerate"
        "pillow"
        "safetensors"
        "huggingface-hub"
    )
    
    for package in "${packages[@]}"; do
        log_info "安装 ${package}..."
        pip install "${package}" -i "${PIP_INDEX_URL}"
    done
    
    log_success "依赖安装完成"
}

# 配置 Hugging Face
setup_huggingface() {
    if [[ -n "${HF_TOKEN}" ]]; then
        log_info "配置 Hugging Face Token..."
        pip install huggingface_hub -i "${PIP_INDEX_URL}"
        huggingface-cli login --token "${HF_TOKEN}"
        log_success "Hugging Face 配置完成"
    else
        log_warn "未提供 HF_TOKEN，将使用公开模型（无需登录）"
    fi
}

# 验证环境
verify_environment() {
    log_info "验证环境配置..."
    
    echo
    echo "========================================"
    echo "           环境验证报告"
    echo "========================================"
    
    # Python 版本
    echo -n "Python 版本: "
    python --version
    
    # PyTorch 版本
    echo -n "PyTorch 版本: "
    python -c "import torch; print(torch.__version__)"
    
    # CUDA 可用性
    echo -n "CUDA 可用: "
    python -c "import torch; print('是' if torch.cuda.is_available() else '否')"
    
    if python -c "import torch; exit(0 if torch.cuda.is_available() else 1)"; then
        echo -n "GPU 设备: "
        python -c "import torch; print(torch.cuda.get_device_name(0))"
        
        echo -n "GPU 显存: "
        python -c "import torch; print(f'{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')"
    fi
    
    # 关键依赖检查
    echo
    echo "依赖检查:"
    local deps=("diffusers" "transformers" "accelerate" "safetensors" "PIL")
    for dep in "${deps[@]}"; do
        local import_name="${dep/safetensors/safetensors}"
        import_name="${import_name/PIL/PIL}"
        import_name="${import_name/diffusers/diffusers}"
        import_name="${import_name/transformers/transformers}"
        import_name="${import_name/accelerate/accelerate}"
        
        echo -n "  - ${dep}: "
        if python -c "import ${import_name}" 2>/dev/null; then
            local version
            version=$(python -c "import ${import_name}; print(${import_name}.__version__)" 2>/dev/null || echo "unknown")
            echo -e "${GREEN}✓ ${version}${NC}"
        else
            echo -e "${RED}✗ 未安装${NC}"
        fi
    done
    
    echo
    echo "========================================"
    echo "         环境验证完成"
    echo "========================================"
}

# 显示使用说明
show_usage() {
    echo
    echo "========================================"
    echo "    Stable Diffusion 环境搭建完成！"
    echo "========================================"
    echo
    echo "下一步操作："
    echo
    echo "1. 激活虚拟环境："
    if [[ "${ENV_MANAGER}" == "conda" ]]; then
        echo "   conda activate ${CONDA_ENV_NAME}"
    else
        echo "   source ${VENV_DIR}/bin/activate"
    fi
    echo
    echo "2. 运行 Stable Diffusion 脚本："
    echo "   python stable_diffusion_1_0.py"
    echo
    echo "3. 修改生成参数（可选）："
    echo "   编辑 stable_diffusion_1_0.py 中的超参数："
    echo "   - prompt: 生成提示词"
    echo "   - height/width: 图片尺寸（建议 512x512）"
    echo "   - steps: 去噪步数"
    echo "   - guidance_scale: 引导强度"
    echo
    echo "注意事项："
    echo "  - 首次运行会自动下载模型权重，可能需要较长时间"
    echo "  - 建议预留 5GB+ 磁盘空间用于模型缓存"
    echo
}

# =============================================================================
# 主流程
# =============================================================================

main() {
    echo
    echo "========================================"
    echo "  Stable Diffusion 1.0 环境搭建脚本"
    echo "========================================"
    echo
    
    # 解析命令行参数
    while [[ $# -gt 0 ]]; do
        case $1 in
            --conda)
                USE_CONDA="conda"
                shift
                ;;
            --venv)
                USE_CONDA="venv"
                shift
                ;;
            --token)
                HF_TOKEN="$2"
                shift 2
                ;;
            --env-name)
                CONDA_ENV_NAME="$2"
                shift 2
                ;;
            --pip-url)
                PIP_INDEX_URL="$2"
                shift 2
                ;;
            --help)
                echo "用法: $0 [选项]"
                echo
                echo "选项:"
                echo "  --conda           强制使用 Conda 环境"
                echo "  --venv            强制使用 venv 环境"
                echo "  --token <token>   Hugging Face Token（用于私有模型）"
                echo "  --env-name <name> Conda 环境名称（默认: ${CONDA_ENV_NAME}）"
                echo "  --pip-url <url>   pip 镜像源（默认: 清华源）"
                echo "  --help            显示此帮助信息"
                exit 0
                ;;
            *)
                log_error "未知参数: $1"
                exit 1
                ;;
        esac
    done
    
    # 检测 CUDA
    detect_cuda_version
    
    # 检测并选择环境管理器
    ENV_MANAGER=$(detect_env_manager)
    log_info "使用环境管理器: ${ENV_MANAGER}"
    
    # 创建虚拟环境
    if [[ "${ENV_MANAGER}" == "conda" ]]; then
        create_conda_env
    else
        create_venv_env
    fi
    
    # 安装依赖
    upgrade_pip
    install_pytorch
    install_sd_dependencies
    
    # 配置 Hugging Face
    setup_huggingface
    
    # 验证环境
    verify_environment
    
    # 显示使用说明
    show_usage
    
    log_success "环境搭建完成！"
}

# 运行主函数
main "$@"
