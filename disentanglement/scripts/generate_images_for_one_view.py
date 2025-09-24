import os
import sys
import subprocess

RENDER_SCRIPT = 'disentanglement/views_generator/generete_samples_one_view.py'

avatar_id = [
        
        253,
        264,
        302,
        304,
        306,
        460,
        140,
        '047',
        104,
        210,
        218,
        ]

modifications_list = {
    '165': ['beard'],
    '140': ['eyes', 'eyebrows'],
    '047': ['beard', 'eyes', 'moustache'],
    '218': ['beard', 'eyes', 'eyebrows', 'moustache'],
}
py = sys.executable or "python"
COUNT = 20
def run(cmd, env=None):
    return subprocess.run(cmd, env=env).returncode

ROOT_FOLDER = 'disentanglement/data/for_metrics/one_view_timestamps/'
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
            OUTPUT_PATH = os.path.join(ROOT_FOLDER,str(current_avatar), str(segment_type), str(segment_id))
            cmd = [
                        py, RENDER_SCRIPT,
                        "--point_path", target_path,
                        "--out_dir", OUTPUT_PATH,
                        "--count", str(COUNT),
                    ]
            rc = run(cmd)
    PATH_TO_ORIGINAL = f'disentanglement/data/transfer_segment/{current_avatar}/avatar/local/point_cloud.ply'
    OUTPUT_PATH_ORIGINAL = os.path.join(ROOT_FOLDER, str(current_avatar), 'original')
    cmd2= [
                        py, RENDER_SCRIPT,
                        "--point_path", PATH_TO_ORIGINAL,
                        "--out_dir", OUTPUT_PATH_ORIGINAL,
                        "--count", str(COUNT),

                    ]
    rc = run(cmd2)



