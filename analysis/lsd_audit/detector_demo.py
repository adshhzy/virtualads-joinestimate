"""Visual replay of the original SoccerLSD detector on local sample images/video."""
import os

import cv2
import numpy as np
from tqdm import tqdm
if __package__ and __package__.count(".") >= 2:
    from ...joinestimate.soccer_lsd import SoccerLSD
else:
    from joinestimate.soccer_lsd import SoccerLSD


def main0():
    # configuration
    video_path      = '../data/suchao/save_20min_1080p_sdr_fps25.mp4'
    data_dict_path  = "./result_data_dict"
    out_video_path  = 'out_lsd.mp4'

    video_time_period = [18, 130]

    # load video
    video_cap = cv2.VideoCapture(video_path)
    fps = video_cap.get(cv2.CAP_PROP_FPS)
    test_video_time_period = [int(video_time_period[0] * fps), int(video_time_period[1] * fps)]

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')     # 文件为 .mp4
    out = cv2.VideoWriter(out_video_path, fourcc, fps, (1920, 1080))

    logo_mask_crop = cv2.imread('../data/suchao/logo_mask_crop.png')/255.
    lmc_h, lmc_w = logo_mask_crop.shape[:2]

    for i in range(test_video_time_period[0]):
        _, _ = video_cap.read()

    # LSD
    soccer_line_detector = SoccerLSD()

    # loop
    os.makedirs('pointcloud', exist_ok=True)
    frame_index = 0
    data_dict_path_list = sorted(os.listdir(data_dict_path))
    for i in tqdm(range(int((video_time_period[1] - video_time_period[0]) * fps))):
        frame_index += 1

        # load frame
        res, frame = video_cap.read()
        if not res: break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        ad_frame = frame.copy()

        # process
        data_dict_name = f'{frame_index:05d}.npy'
        if data_dict_name in data_dict_path_list:
            data_dict = np.load(os.path.join(data_dict_path, data_dict_name), allow_pickle=True).item()

            print(data_dict.keys())
            print(type(data_dict['mask_coor_list']))
            print(type(data_dict['channel_logo_mask']))
            # print(data_dict['mask_coor_list'][0])

            if 'K' in data_dict.keys():
                K, w2c, dist_coeffs = data_dict['K'], data_dict['w2c'], data_dict['dist_coeffs']

                # pointcloud, color = SoccerLSD.image2pointcloud(ad_frame, K, w2c, dist_coeffs)
                # trimesh.PointCloud(vertices=pointcloud, colors=color).export(f'pointcloud/{data_dict_name}.ply')

                paired_lines_dict = soccer_line_detector(ad_frame, K, w2c, dist_coeffs)
                for line_name, line_dict in paired_lines_dict.items():

                    if line_dict['2d_pts'] is not None:
                        # ad_frame = soccer_line_detector.draw_lines(ad_frame, line_dict['2d_line_ori'], color=(0,0,255))
                        #
                        # ad_frame = soccer_line_detector.draw_lines(ad_frame, line_dict['2d_line'])

                        # ad_frame = soccer_line_detector.draw_points(ad_frame, line_dict['2d_pts'], radius=2)
                        ad_frame = soccer_line_detector.draw_points(ad_frame, line_dict['2d_pts_ori'], color=(0,0,255), radius=2)


                cv2.imshow('LSD Results', cv2.cvtColor(ad_frame, cv2.COLOR_RGB2BGR))
                cv2.waitKey(10)

        out.write(ad_frame.astype(np.uint8))

    video_cap.release()
    out.release()


def main1():
    soccer_line_detector = SoccerLSD()
    folder_path = r'E:\Xftp_copy\clean6'
    frame_name = '00132_3027.png' # 00065_1563   00147_6068  00118_5751  00100_5676  00046_1861 00150_2917  00094_2698  00127_5871  00004_5108  00111_4632  00104_2632 00139_5915  00109_5732 00063_2112
    frame = cv2.imread(os.path.join(folder_path, 'warmup_frames_ori', frame_name))  # 00065_1563   00147_6068  00118_5751  00100_5676  00046_1861 00150_2917
    data_dict = np.load(os.path.join(folder_path, 'warmup_frames_dir_ransac', f'{frame_name[0:5]}.npy'), allow_pickle=True).item()

    # folder_path = 'E:\Xftp_copy\direct6'
    # frame = cv2.imread(os.path.join(folder_path, 'warmup_frames_ori', '00110_2929.png'))  # 00065_1563   00147_6068
    # data_dict = np.load(os.path.join(folder_path, 'warmup_frames_dir', f'00110.npy'), allow_pickle=True).item()

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    K, w2c, dist_coeffs = data_dict['K'], data_dict['w2c'], data_dict['dist_coeffs']

    paired_lines_dict = soccer_line_detector(frame, K, w2c, dist_coeffs)
    for line_name, line_dict in paired_lines_dict.items():
        # line2d_lst = line_dict['2d_line']
        # line2d_pts_lst = line_dict['2d_pts']

        if line_dict['2d_pts'] is not None:
            # ad_frame = soccer_line_detector.draw_lines(frame, line_dict['2d_line_ori'], color=(0, 0, 255))

            # ad_frame = soccer_line_detector.draw_lines(frame, line_dict['2d_pts'])

            ad_frame = soccer_line_detector.draw_points(frame, line_dict['2d_pts'], radius=2)
            ad_frame = soccer_line_detector.draw_points(ad_frame, line_dict['2d_pts_ori'], color=(0, 0, 255), radius=2)
            ad_frame = soccer_line_detector.draw_points(ad_frame, line_dict['selected_points'], color=(0, 255, 0), radius=1)
            #
            # ad_frame = soccer_line_detector.draw_lines(ad_frame, line_dict['prj_line'], color=(0, 255, 0))

    cv2.imshow('LSD Results', cv2.cvtColor(ad_frame, cv2.COLOR_RGB2BGR))
    cv2.waitKey(0)


if __name__ == "__main__":
    main1()
