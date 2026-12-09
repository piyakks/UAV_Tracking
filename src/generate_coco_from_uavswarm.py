"""
Convert UAVSwarm-dataset (MOT-format gt.txt) into TrackFormer MOT-style COCO json.

The json files shipped in UAVSwarm-dataset/annotations cannot be used directly:
they lack seq_length / first_frame_image_id, use 1-based frame_id, and TrackFormer
looks for images in <mot_path>/<split>, which does not exist for their split names.

Images are not copied. Each split folder holds links to only its own sequences
in UAVSwarm-dataset/train; file_name is relative to it (e.g. UAVSwarm-01/img1/000001.jpg).

Output:
    UAVSwarm-dataset/annotations/uavswarm_train.json
    UAVSwarm-dataset/annotations/uavswarm_val.json
    UAVSwarm-dataset/uavswarm_train/<seq> -> train/<seq>   (30 seqs)
    UAVSwarm-dataset/uavswarm_val/<seq>   -> train/<seq>   (6 seqs)

Usage:
    python src/generate_coco_from_uavswarm.py
"""
import argparse
import configparser
import json
import os
import subprocess
from collections import defaultdict

DATA_ROOT = 'UAVSwarm-dataset'

# Whole sequences held out for validation, chosen to cover different resolutions:
# 446x270, 812x428, 863x407, 1279x606, 1919x870, 625x292.
VAL_SEQS = ['UAVSwarm-07', 'UAVSwarm-17', 'UAVSwarm-29',
            'UAVSwarm-37', 'UAVSwarm-43', 'UAVSwarm-55']

# 30 fps source; keep every FRAME_STEP-th frame.
FRAME_STEP = 2


def read_seqinfo(seq_dir):
    cfg = configparser.ConfigParser()
    cfg.read(os.path.join(seq_dir, 'seqinfo.ini'))
    s = cfg['Sequence']
    return {
        'length': int(s['seqLength']),
        'width': int(s['imWidth']),
        'height': int(s['imHeight']),
        'im_dir': s.get('imDir', 'img1'),
        'im_ext': s.get('imExt', '.jpg'),
    }


def read_gt(gt_file):
    """{frame (1-based): [(track_id, x, y, w, h, visibility), ...]}"""
    gt = defaultdict(list)
    with open(gt_file) as f:
        for line in f:
            vals = line.strip().split(',')
            if len(vals) < 6:
                continue
            frame, track_id = int(float(vals[0])), int(float(vals[1]))
            x, y, w, h = map(float, vals[2:6])
            conf = float(vals[6]) if len(vals) > 6 else 1.0
            vis = float(vals[8]) if len(vals) > 8 else 1.0
            if conf == 0:
                continue
            gt[frame].append((track_id, x, y, w, h, vis))
    return gt


def clip_box(x, y, w, h, width, height):
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    return x1, y1, x2 - x1, y2 - y1


def build_split(seqs, src_dir, frame_step):
    out = {
        'type': 'instances',
        'images': [],
        'annotations': [],
        'categories': [{'supercategory': 'uav', 'name': 'uav', 'id': 1}],
        'sequences': seqs,
        'frame_range': {'start': 0.0, 'end': 1.0},
    }
    img_id, ann_id = 0, 0
    num_dropped = 0

    for seq in seqs:
        seq_dir = os.path.join(src_dir, seq)
        info = read_seqinfo(seq_dir)
        gt = read_gt(os.path.join(seq_dir, 'gt', 'gt.txt'))

        frames = list(range(1, info['length'] + 1, frame_step))
        first_id = img_id

        for i, frame in enumerate(frames):
            file_name = f"{seq}/{info['im_dir']}/{frame:06d}{info['im_ext']}"
            assert os.path.exists(os.path.join(src_dir, file_name)), file_name

            out['images'].append({
                'file_name': file_name,
                'id': img_id,
                'frame_id': i,                    # 0-based, contiguous after subsampling
                'seq_length': len(frames),
                'first_frame_image_id': first_id,
                'width': info['width'],
                'height': info['height'],
            })

            for track_id, x, y, w, h, vis in gt.get(frame, []):
                x, y, w, h = clip_box(x, y, w, h, info['width'], info['height'])
                if w <= 1 or h <= 1:
                    num_dropped += 1
                    continue
                out['annotations'].append({
                    'id': ann_id,
                    'image_id': img_id,
                    'category_id': 1,
                    'bbox': [x, y, w, h],
                    'area': w * h,
                    'iscrowd': 0,
                    'ignore': 0,
                    'visibility': vis,
                    'track_id': track_id,
                    'seq': seq,
                })
                ann_id += 1

            img_id += 1

    return out, num_dropped


def _to_windows_path(path):
    path = os.path.abspath(path)
    if path.startswith('/mnt/') and len(path) > 6:
        return f"{path[5].upper()}:\\" + path[7:].replace('/', '\\')
    return None


def link_split_dir(root, split, seqs):
    """<root>/<split>/<seq> -> <root>/train/<seq>, only for the split's own sequences.

    On WSL (/mnt/<drive>) a Windows junction is used so Windows tools can open it
    too; otherwise a regular symlink.
    """
    split_dir = os.path.join(root, split)
    os.makedirs(split_dir, exist_ok=True)
    for seq in seqs:
        link = os.path.join(split_dir, seq)
        if os.path.lexists(link):
            continue
        target = os.path.join(root, 'train', seq)
        win_link, win_target = _to_windows_path(link), _to_windows_path(target)
        if win_link and win_target:
            subprocess.run(['cmd.exe', '/c', 'mklink', '/J', win_link, win_target],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.symlink(os.path.abspath(target), link, target_is_directory=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default=DATA_ROOT)
    parser.add_argument('--frame_step', type=int, default=FRAME_STEP)
    args = parser.parse_args()

    src_dir = os.path.join(args.data_root, 'train')
    all_seqs = sorted(d for d in os.listdir(src_dir)
                      if os.path.isdir(os.path.join(src_dir, d)))
    missing = [s for s in VAL_SEQS if s not in all_seqs]
    assert not missing, f'val sequences not found: {missing}'

    splits = {
        'uavswarm_train': [s for s in all_seqs if s not in VAL_SEQS],
        'uavswarm_val': list(VAL_SEQS),
    }

    ann_dir = os.path.join(args.data_root, 'annotations')
    os.makedirs(ann_dir, exist_ok=True)

    for split, seqs in splits.items():
        data, num_dropped = build_split(seqs, src_dir, args.frame_step)
        with open(os.path.join(ann_dir, f'{split}.json'), 'w') as f:
            json.dump(data, f)
        link_split_dir(args.data_root, split, seqs)

        num_tracks = len({(a['seq'], a['track_id']) for a in data['annotations']})
        print(f"{split}: {len(seqs)} seqs, {len(data['images'])} images, "
              f"{len(data['annotations'])} boxes, {num_tracks} tracks, "
              f"{num_dropped} degenerate boxes dropped")


if __name__ == '__main__':
    main()
