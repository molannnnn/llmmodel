import os
from huggingface_hub import snapshot_download

# 全局配置 复用你模型下载的缓存与镜像
os.environ["HF_HOME"] = r"D:\models\hf\.cache"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 多线程加速下载
os.environ["HF_HUB_DOWNLOAD_THREADS"] = "16"
# 关闭Windows软链接警告
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# 数据集仓库与本地保存目录
repo_id = "HuggingFaceH4/ultrachat_200k"
save_dir = r"D:\python_project\0318_llm-main\data\ultrachat_200k"

if __name__ == "__main__":
    print(f"===== 开始下载训练数据集：{repo_id} =====")
    print(f"本地存放路径：{save_dir}")

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",  # 数据集专属参数，模型下载不需要
        local_dir=save_dir,
        force_download=False
    )

    print("===== 数据集完整下载完成 =====")
    print(f"训练脚本直接读取路径：./data/ultrachat_200k")
