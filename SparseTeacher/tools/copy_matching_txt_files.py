import os
import shutil

def copy_matching_txt_files(folder_a, folder_b, folder_c):
    """
    将文件夹B中与文件夹A同名的txt文件复制到文件夹C中。
    
    :param folder_a: 文件夹A的路径
    :param folder_b: 文件夹B的路径
    :param folder_c: 文件夹C的路径
    """
    # 创建目标文件夹C（如果不存在）
    os.makedirs(folder_c, exist_ok=True)

    # 获取文件夹A中的所有txt文件名（不包括扩展名）
    a_txt_files = {os.path.splitext(file)[0] for file in os.listdir(folder_a) if file.endswith('.txt')}

    # 遍历文件夹B中的所有txt文件
    for file in os.listdir(folder_b):
        if file.endswith('.txt'):
            # 提取文件名（不包括扩展名）
            file_name = os.path.splitext(file)[0]
            # 如果文件名包含文件夹A中的某个文件名，则复制到文件夹C
            if any(a_name in file_name for a_name in a_txt_files):
                src_path = os.path.join(folder_b, file)
                dst_path = os.path.join(folder_c, file)
                shutil.copy(src_path, dst_path)
                print(f"Copied: {src_path} -> {dst_path}")

# 示例使用
folder_a = "/workspace/Dataset/DOTAv1_Split/sparse/image_annotation_split_percent5/unlabeled_annotation"  # 替换为文件夹A的路径
folder_b = "/workspace/Dataset/DOTAv1_Split/split_ss_dota/trainval/annfiles_obb"  # 替换为文件夹B的路径
folder_c = "/workspace/Dataset/DOTAv1_Split/sparse/image_annotation_split_percent5/unlabeled_annotation_with_label"  # 替换为目标文件夹C的路径

copy_matching_txt_files(folder_a, folder_b, folder_c)
