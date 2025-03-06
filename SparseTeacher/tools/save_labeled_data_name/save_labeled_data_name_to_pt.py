import os
import torch

def save_image_names_to_pt(folder_path, output_file):
    """
    读取文件夹下所有图像文件的名称，保存到 set 中并保存为 .pt 文件

    :param folder_path: 要读取的文件夹路径
    :param output_file: 保存 .pt 文件的路径
    """
    # 支持的图像扩展名
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

    # 遍历文件夹，收集所有图像文件名
    image_names = set()
    for root, _, files in os.walk(folder_path):
        for file in files:
            if os.path.splitext(file)[1].lower() in valid_extensions:
                image_names.add(file)

    # 保存到 .pt 文件
    torch.save(image_names, output_file)
    print(f"Saved {len(image_names)} image names to {output_file}")

def load_image_names_from_pt(pt_file):
    """
    从 .pt 文件中加载图像文件名的 set

    :param pt_file: .pt 文件路径
    :return: 包含图像文件名的 set
    """
    if not os.path.exists(pt_file):
        raise FileNotFoundError(f"{pt_file} does not exist")
    image_names = torch.load(pt_file)
    print(f"Loaded {len(image_names)} image names from {pt_file}")
    return image_names

# 示例使用
if __name__ == "__main__":
    # 设置路径
    folder_path = "/workspace/Dataset/DOTAv1_Split/sparse/image_annotation_split_percent5/labeled_image"  # 替换为你的图像文件夹路径
    output_file = "/workspace/animax/MCL/tools/save_labeled_data_name/labeled_image_names_percent5.pt"  # 替换为你的输出文件名

    # 保存图像文件名到 .pt 文件
    save_image_names_to_pt(folder_path, output_file)

    # 加载 .pt 文件并测试
    image_names = load_image_names_from_pt(output_file)
    print("Example image names:", list(image_names)[:5])  # 打印前 5 个文件名
    if 'P0757__1024__0___0.png' in image_names:
        print('True')
