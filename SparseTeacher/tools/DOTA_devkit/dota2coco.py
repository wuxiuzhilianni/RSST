import dota_utils as util
import os
import cv2
import json
from PIL import Image
from tqdm import tqdm
import argparse

wordname_15 = ['plane', 'baseball-diamond', 'bridge', 'ground-track-field', 'small-vehicle', 'large-vehicle', 'ship', 'tennis-court',
               'basketball-court', 'storage-tank',  'soccer-ball-field', 'roundabout', 'harbor', 'swimming-pool', 'helicopter']

wordname_16 = ['plane', 'baseball-diamond', 'bridge', 'ground-track-field', 'small-vehicle', 'large-vehicle', 'ship', 'tennis-court',
               'basketball-court', 'storage-tank',  'soccer-ball-field', 'roundabout', 'harbor', 'swimming-pool', 'helicopter', 'container-crane']

def DOTA2COCOTrain(srcpath, destfile, imagefilename, labelfilename, cls_names, difficult='-1'):
    imageparent = os.path.join(srcpath, imagefilename)
    labelparent = os.path.join(srcpath, labelfilename)

    data_dict = {'images': [], 'categories': [], 'annotations': []}
    
    # 初始化一个字典来记录每个类别的annotation数量
    category_annotation_count = {name: 0 for name in cls_names}

    for idex, name in enumerate(cls_names):
        single_cat = {'id': idex + 1, 'name': name, 'supercategory': name}
        data_dict['categories'].append(single_cat)

    inst_count = 1
    image_id = 1
    filenames = util.GetFileFromThisRootDir(labelparent)
    
    with open(destfile, 'w') as f_out:
        # tqdm progress bar for processing files
        for file in tqdm(filenames, desc="Processing train files"):
            basename = util.custombasename(file)
            imagepath = os.path.join(imageparent, basename + '.png')
            img = cv2.imread(imagepath)
            height, width, c = img.shape

            single_image = {'file_name': basename + '.png', 'id': image_id, 'width': width, 'height': height}
            data_dict['images'].append(single_image)

            # annotations
            objects = util.parse_dota_poly2(file)
            for obj in objects:
                if obj['difficult'] == difficult:
                    print('difficult: ', difficult)
                    continue
                category_id = cls_names.index(obj['name']) + 1
                single_obj = {'area': obj['area'], 'category_id': category_id, 'segmentation': [obj['poly']], 'iscrowd': 0}
                xmin, ymin, xmax, ymax = min(obj['poly'][0::2]), min(obj['poly'][1::2]), max(obj['poly'][0::2]), max(obj['poly'][1::2])
                width, height = xmax - xmin, ymax - ymin
                single_obj['bbox'] = xmin, ymin, width, height
                single_obj['image_id'] = image_id
                data_dict['annotations'].append(single_obj)
                single_obj['id'] = inst_count
                inst_count += 1

                # 统计每个类别的annotation数量
                category_annotation_count[obj['name']] += 1

            image_id += 1
        
        json.dump(data_dict, f_out)

    # 打印每个类别的annotation数量
    for category, count in category_annotation_count.items():
        print(f"Category: {category}, Annotation Count: {count}")


def DOTA2COCOTest(srcpath, destfile, imagefilename, cls_names):
    imageparent = os.path.join(srcpath, imagefilename)
    data_dict = {'images': [], 'categories': []}

    for idex, name in enumerate(cls_names):
        single_cat = {'id': idex + 1, 'name': name, 'supercategory': name}
        data_dict['categories'].append(single_cat)

    image_id = 1
    filenames = util.GetFileFromThisRootDir(imageparent)

    with open(destfile, 'w') as f_out:
        # tqdm progress bar for processing files
        for file in tqdm(filenames, desc="Processing test files"):
            basename = util.custombasename(file)
            imagepath = os.path.join(imageparent, basename + '.png')
            img = Image.open(imagepath)
            height = img.height
            width = img.width

            single_image = {'file_name': basename + '.png', 'id': image_id, 'width': width, 'height': height}
            data_dict['images'].append(single_image)

            image_id += 1
        
        json.dump(data_dict, f_out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="DOTA to COCO format converter")
    parser.add_argument('--imagefilename', type=str, default='images', help="Path to the images folder")
    parser.add_argument('--labelfilename', type=str, default='annfiles_hbb', help="Path to the annotations folder (for training)")
    parser.add_argument('--srcfile', type=str, default='/opt/data/private/LiaoWei/MCL/data/split_ss_dota/val', help="Source folder path")
    parser.add_argument('--destfile', type=str, default='/opt/data/private/LiaoWei/MCL/data/split_ss_dota/val/annotations.json', help="Path to the output COCO file")
    parser.add_argument('--classnames', type=str, default='wordname_15', choices=['wordname_15', 'wordname_16'], help="Class names set")
    args = parser.parse_args()

    if args.classnames == 'wordname_15':
        cls_names = wordname_15
    else:
        cls_names = wordname_16

    DOTA2COCOTrain(args.srcfile, args.destfile, args.imagefilename, args.labelfilename, cls_names)
    # DOTA2COCOTest(args.srcfile, args.destfile, args.imagefilename, cls_names)
