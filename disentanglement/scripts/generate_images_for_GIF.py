import os
import sys
import subprocess

RENDER_SCRIPT = 'disentanglement/views_generator/prepare_images_for_gif.py'

avatar_id = [
        
        302,
        306,
        210,
        140,
        253,
        264,
        304,
        460,
        '047',
        104,
        218,
        ]

modifications_list = {
    '165': ['beard'],
    '140': ['eyes', 'eyebrows'],
    '047': ['beard', 'eyes', 'moustache'],
    '218': ['beard', 'eyes', 'eyebrows', 'moustache'],
}
py = sys.executable or "python"
def run(cmd, env=None):
    return subprocess.run(cmd, env=env).returncode

t0 = 0
t1 = 360
ROOT_FOLDER = 'disentanglement/data/GIF/'
for current_avatar in avatar_id:
    AVATAR_PATH = os.path.join(ROOT_FOLDER, str(current_avatar))
    for segment_id in modifications_list:
        # print(segment_id, ' ', avatar_id, ' ', type(segment_id),'  ', type(avatar_id) )
        if str(segment_id) == str(current_avatar):
            continue
        for segment_type in modifications_list[segment_id]:
            PATH_TO_PLY_ = f'disentanglement/data/transfer_segment/{current_avatar}/avatar/experiments/{segment_id}_{segment_type}'
            folders_inside = os.listdir(PATH_TO_PLY_)
            if len(folders_inside) > 1:
                raise ValueError('More then one folder isnide: ', PATH_TO_PLY_)
            target_path = os.path.join(PATH_TO_PLY_, str(folders_inside[0]), 'merged_avatar.ply')
            if not os.path.isfile(target_path):
                raise ValueError('Not merged_avatars.ply inside', target_path)
            OUTPUT_PATH = os.path.join(ROOT_FOLDER,str(current_avatar), f'{str(segment_type)}_{str(segment_id)}')
            cmd = [
                        py, RENDER_SCRIPT,
                        "--point_path", target_path,
                        "--out_dir", OUTPUT_PATH,
                        "--t0", str(t0),
                        '--t1', str(t1)
                    ]
            rc = run(cmd)
    PATH_TO_ORIGINAL = f'disentanglement/data/transfer_segment/{current_avatar}/avatar/local/point_cloud.ply'
    OUTPUT_PATH_ORIGINAL = os.path.join(ROOT_FOLDER, str(current_avatar), 'original')
    cmd2= [
                        py, RENDER_SCRIPT,
                        "--point_path", PATH_TO_ORIGINAL,
                        "--out_dir", OUTPUT_PATH_ORIGINAL,
                        "--t0", str(t0),
                        '--t1', str(t1)


                    ]
    rc = run(cmd2)



