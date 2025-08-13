import os, argparse
from dataset_api import Hot3dDataProvider
from data_loaders.loader_object_library import load_object_library
from data_loaders.mano_layer import MANOHandModel
from tqdm import tqdm
from projectaria_tools.core import data_provider, calibration
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
import cv2
from scipy.spatial import cKDTree
import trimesh
from data_loaders.loader_object_library import ObjectLibrary
from data_loaders.loader_hand_poses import LEFT_HAND_INDEX, RIGHT_HAND_INDEX
from collections import defaultdict
import json

IMAGE_WIDTH = 512
IMAGE_HEIGHT = 512

CONTACT_PERCENTAGE = 0.05

HAND_UIDS = [LEFT_HAND_INDEX, RIGHT_HAND_INDEX]

def load_mesh_from_glb(filepath: str):
    """
    Loads a .glb (binary glTF) file using trimesh and returns:
      - vertices as an (N, 3) float32 NumPy array
      - faces as an (M, 3) int32 NumPy array
    If the .glb has multiple mesh parts, they will be combined.
    """
    # Trimesh tries to determine if the file is a single mesh or a scene.
    # If it's a scene, you can combine all sub-meshes into one.
    scene_or_mesh = trimesh.load(filepath)

    # If the file loads as a single mesh, you can access .vertices/.faces directly.
    if isinstance(scene_or_mesh, trimesh.Trimesh):
        mesh = scene_or_mesh
        return mesh.vertices, mesh.faces, mesh.face_normals

    # Otherwise, if it's a scene (multiple nodes), you can combine them:
    elif isinstance(scene_or_mesh, trimesh.Scene):
        # Merge all geometries into one Trimesh
        mesh = scene_or_mesh.to_geometry()
        # mesh = trimesh.util.concatenate(
        #     [g for g in scene_or_mesh.geometry.values()]
        # )
        return mesh.vertices, mesh.faces, mesh.face_normals

    else:
        raise ValueError(f"Unrecognized mesh format for file: {filepath}")
    

def transform_vertices(vertices: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """
    Applies a 4x4 transformation matrix to a set of Nx3 vertices.
    Returns a new Nx3 set of transformed vertices (in homogeneous coordinates).
    """
    
    if vertices.shape[1] != 3:
        raise ValueError("Expected vertices of shape (N, 3).")
    if transform.shape != (4, 4):
        raise ValueError("Transform must be a 4x4 matrix.")

    # Convert Nx3 -> Nx4 by adding 1 in the w-coordinate
    ones = np.ones((vertices.shape[0], 1), dtype=vertices.dtype)
    homogeneous_vertices = np.hstack((vertices, ones))  # shape: (N, 4)

    # Apply transform, then convert back to Nx3
    transformed = (transform @ homogeneous_vertices.T).T  # shape: (N, 4)
    return transformed[:, :3] / transformed[:, 3, np.newaxis]  # normalize by w if not 1

def have_contact(vertices1: np.ndarray, vertices2: np.ndarray, thres: float = 0.02) -> bool:
    """
    Return True if the minimum distance between any vertex in vertices1
    and any vertex in vertices2 is less than 'thres'.

    Parameters
    ----------
    vertices1 : (N, 3) float
        Set of 3D points (e.g. vertices of mesh 1)
    vertices2 : (M, 3) float
        Set of 3D points (e.g. vertices of mesh 2)
    thres : float
        Threshold for 'contact'. If the minimum distance is below this,
        we consider it a contact.

    Returns
    -------
    bool
        True if min distance < thres, else False.
    """
    if len(vertices1) == 0 or len(vertices2) == 0:
        return False

    # Build a KD-tree for vertices2
    tree = cKDTree(vertices2)

    # For each point in vertices1, find the distance to the nearest neighbor in vertices2
    distances, _ = tree.query(vertices1, k=1)
    min_dist = distances.min() if len(distances) > 0 else float('inf')

    fraction_in_contact = np.mean(distances < thres)

    return fraction_in_contact

def rotate_and_enclose_aabb(
    x1: float, y1: float, 
    x2: float, y2: float, 
    angle_deg: float, 
    image_width: float, 
    image_height: float
):
    """
    Rotate an axis-aligned bounding box by `angle_deg` (degrees) around the image center,
    then return the enclosing axis-aligned bounding box in (x_min, y_min, x_max, y_max) format.

    Parameters
    ----------
    x1, y1 : float
        Top-left corner of the original bounding box
    x2, y2 : float
        Bottom-right corner of the original bounding box
    angle_deg : float
        Rotation angle in degrees
    image_width, image_height : float
        Dimensions of the image (for calculating center pivot)

    Returns
    -------
    x_min, y_min, x_max, y_max : float
        Coordinates of the new axis-aligned bounding box that fully encloses
        the rotated rectangle.
    """
    # 1) Collect the original corners in clockwise or counterclockwise order
    corners = np.array([
        [x1, y1],  # top-left
        [x2, y1],  # top-right
        [x2, y2],  # bottom-right
        [x1, y2],  # bottom-left
    ], dtype=float)

    # 2) Compute the rotation around the image center
    cx, cy = image_width / 2.0, image_height / 2.0
    theta = np.deg2rad(angle_deg)  # convert to radians

    # Translate corners so pivot is at origin (0,0)
    translated = corners - np.array([cx, cy])

    # Build the 2x2 rotation matrix
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    rot_mat = np.array([
        [cos_t, -sin_t],
        [sin_t,  cos_t]
    ])

    # Rotate
    rotated_translated = translated @ rot_mat.T

    # Translate back
    rotated_corners = rotated_translated + np.array([cx, cy])

    # 3) Compute the axis-aligned bounding box of the rotated corners
    x_coords = rotated_corners[:, 0]
    y_coords = rotated_corners[:, 1]

    x_min = x_coords.min()
    x_max = x_coords.max()
    y_min = y_coords.min()
    y_max = y_coords.max()

    return x_min, y_min, x_max, y_max


def reproject_bbox(box, calib1, calib2):
    x1, y1, x2, y2 = box

    # If the bounding box extends outside the image, clamp it
    # x1_clamped = max(0, min(x1, IMAGE_WIDTH - 1))
    # y1_clamped = max(0, min(y1, IMAGE_HEIGHT - 1))
    # x2_clamped = max(0, min(x2, IMAGE_WIDTH - 1))
    # y2_clamped = max(0, min(y2, IMAGE_HEIGHT - 1))

    # if x1_clamped >= x2_clamped or y1_clamped >= y2_clamped:
    #     # If clamping invalidates the box, skip
    #     return None


    points1 = np.array([x1, y1])
    points2 = np.array([x2, y2])

    points1_h = calib1.unproject(points1)
    points2_h = calib1.unproject(points2)

    if (points1_h is None) or (points2_h is None):
        return None


    points1_proj = calib2.project(points1_h)
    points2_proj = calib2.project(points2_h)

    x1, y1, x2, y2 = rotate_and_enclose_aabb(x1=points1_proj[0],
                                                y1=points1_proj[1],
                                                x2=points2_proj[0],
                                                y2=points2_proj[1],
                                                angle_deg=90,
                                                image_width=IMAGE_WIDTH,
                                                image_height=IMAGE_HEIGHT,
                                                )
    
    return x1, y1, x2, y2

def bbox_norm(x1, y1, x2, y2, width, height):

    return (x1/width, y1/height, x2/width, y2/height)


def main(args):

    
    # hot3d_dataset_path = args.dataset_root
    
    # sequence_path = os.path.join(hot3d_dataset_path, "P0003_c701bd11")
    sequence_path = args.seq_path
    hot3d_dataset_path = os.path.dirname(sequence_path)
    object_library_path = os.path.join(hot3d_dataset_path, "assets")
    mano_hand_model_path = args.mano_model_path
    image_save_path = os.path.join(sequence_path, 'images')
    rgb_save_path = os.path.join(sequence_path, 'images', 'rgb')
    
    rgb_box_save_path = os.path.join(sequence_path, 'images', 'rgb_box')
    hand_object_json_save_path = os.path.join(sequence_path, 'hand_object_contact.json')

    save_slam = args.save_slam

    os.makedirs(rgb_save_path, exist_ok=True)


    if args.save_viz:
        os.makedirs(rgb_box_save_path, exist_ok=True)

    if save_slam:
        slam_save_path = os.path.join(sequence_path, 'images', 'slam')
        os.makedirs(slam_save_path, exist_ok=True)


    if not os.path.exists(sequence_path) or not os.path.exists(object_library_path):
        print("Invalid input sequence or library path.")
        print("Please do update the path to VALID values for your system.")
        raise
    #
    # Init the object library
    #
    object_library = load_object_library(object_library_folderpath=object_library_path)

    #
    # Init the HANDs model
    # If None, the UmeTrack HANDs model will be used
    #
    mano_hand_model = None
    if mano_hand_model_path is not None:
        mano_hand_model = MANOHandModel(mano_hand_model_path)

    #
    # Initialize hot3d data provider
    #
    hot3d_data_provider = Hot3dDataProvider(
        sequence_folder=sequence_path,
        object_library=object_library,
        mano_hand_model=mano_hand_model,
    )
    print(f"data_provider statistics: {hot3d_data_provider.get_data_statistics()}")

    
    # Retrieve some statistics about the "IMAGE" VRS recording
    #

    # Getting the device data provider (alias)
    device_data_provider = hot3d_data_provider.device_data_provider

    # Object bbox provider
    object_box2d_data_provider = hot3d_data_provider.object_box2d_data_provider

    object_pose_data_provider = hot3d_data_provider.object_pose_data_provider

    hand_data_provider = hot3d_data_provider.mano_hand_data_provider if hot3d_data_provider.mano_hand_data_provider is not None else hot3d_data_provider.umetrack_hand_data_provider
    hand_box2d_data_provider = hot3d_data_provider.hand_box2d_data_provider


    object_uids = list(object_box2d_data_provider.object_uids) # list of available object_uid used to map them to [0, 1, 2, ...] indices
    object_box2d_colors = None
    if object_box2d_data_provider is not None:
        color_map = plt.get_cmap("viridis")
        object_box2d_colors = color_map(
            np.linspace(0, 1, len(object_uids))
        )
    else:
        print("This section expect to have valid bounding box data")

    # Retrieve the list of image stream supported by this sequence
    # It will return the RGB and SLAM Left/Right image streams
    image_stream_ids = device_data_provider.get_image_stream_ids()
    # Retrieve a list of timestamps for the sequence (in nanoseconds)
    timestamps = device_data_provider.get_sequence_timestamps()

    # calib = provider.get_device_calibration().get_camera_calib(camera_label)
    calib = device_data_provider.get_camera_calibration(image_stream_ids[0])
    pinhole = calibration.get_linear_camera_calibration(IMAGE_WIDTH, IMAGE_HEIGHT, 150)
    pinhole_slam = calibration.get_linear_camera_calibration(512, 384, 150)


    # raw_image = provider.get_image_data_by_index(stream_id, 0)[0].to_numpy_array()


    print(f"Sequence: {os.path.basename(os.path.normpath(sequence_path))}")
    print(f"Device type is {hot3d_data_provider.get_device_type()}")
    print(f"Image stream ids: {image_stream_ids}")
    print(f"Number of timestamp for this sequence: {len(timestamps)}")
    print(
        f"Duration of the sequence: {(timestamps[-1] - timestamps[0]) / 1e9} (seconds)"
    )  # Timestamps are in nanoseconds

    object_vert_face_cache = dict()
    # Init a rerun context to visualize the sequence file images
    # rr.init("Device images")
    # rec = rr.memory_recording()

    # How to iterate over timestamps using a slice to show one timestamp every 200
    timestamps_slice = slice(None, None, 2)

    save_list = []
    
    # Loop over the timestamps of the sequence and visualize corresponding data
    for timestamp_ns in tqdm(timestamps[timestamps_slice]):

        ############### Get Hand Meshes ##########################
        hand_poses_with_dt = None
        if hand_data_provider is None:
            continue
            
        hand_poses_with_dt = hand_data_provider.get_pose_at_timestamp(
            timestamp_ns=timestamp_ns,
            time_query_options=TimeQueryOptions.CLOSEST,
            time_domain=TimeDomain.TIME_CODE,
        )

        if hand_poses_with_dt is None:
            continue
        
    
        hand_pose_collection = hand_poses_with_dt.pose3d_collection

        hand_mesh_vertices_list = []
        is_left_list = []

        for hand_pose_data in hand_pose_collection.poses.values():
            # Retrieve the handedness of the hand (i.e Left or Right)
            handedness_label = hand_pose_data.handedness_label()
            
            
            hand_mesh_vertices = hand_data_provider.get_hand_mesh_vertices(hand_pose_data)
            # hand_triangles, hand_vertex_normals = hand_data_provider.get_hand_mesh_faces_and_normals(hand_pose_data)
            hand_mesh_vertices_list.append(hand_mesh_vertices)  
            is_left_list.append(hand_pose_data.is_left_hand())

        ############################################################

        ###################### Get Object Poses #########################

        object_poses_with_dt = (
            object_pose_data_provider.get_pose_at_timestamp(
                timestamp_ns=timestamp_ns,
                time_query_options=TimeQueryOptions.CLOSEST,
                time_domain=TimeDomain.TIME_CODE,
            )
        )
        if object_poses_with_dt is None:
            continue

        objects_pose3d_collection = object_poses_with_dt.pose3d_collection

        # Keep a mapping to know what object has been seen, and which one has not
        # object_uids = object_pose_data_provider.object_uids_with_poses

        object_uids_with_contact = defaultdict(list)
        hand_uids_with_contact = defaultdict(list)

        for (
            object_uid,
            object_pose3d,
        ) in objects_pose3d_collection.poses.items():

            object_name = object_library.object_id_to_name_dict[object_uid]
            object_name = object_name + "_" + str(object_uid)
            object_cad_asset_filepath = ObjectLibrary.get_cad_asset_path(
                object_library_folderpath=object_library.asset_folder_name,
                object_id=object_uid,
            )

            ##################### Load Object Mesh from .glb ###################
            if str(object_uid) not in object_vert_face_cache:

                object_vertices, object_faces, object_normals = load_mesh_from_glb(object_cad_asset_filepath)
                # object_vertices /= 1000.0
                object_vert_face_cache[str(object_uid)] = (object_vertices, object_faces, object_normals)
            
            else:
                object_vertices, object_faces, object_normals = object_vert_face_cache[str(object_uid)]


            ############# Transform to world space ##################            
            object_vertices_transform = transform_vertices(object_vertices, 
                                                            object_pose3d.T_world_object.to_matrix())
            

            ############# Estimate Contact between each hands and the object #######################
            for hand_i, hand_mesh_vertices in enumerate(hand_mesh_vertices_list):
                contact_ratio = have_contact(hand_mesh_vertices, object_vertices_transform)
                if  contact_ratio >= CONTACT_PERCENTAGE:

                    if is_left_list[hand_i]:
                        object_uids_with_contact[str(object_uid)].append('left_hand')
                        hand_uids_with_contact[str(LEFT_HAND_INDEX)].append(object_name)
                    else: 
                        object_uids_with_contact[str(object_uid)].append('right_hand')
                        hand_uids_with_contact[str(RIGHT_HAND_INDEX)].append(object_name)

        hand_object_infos = []


        for i, stream_id in enumerate(image_stream_ids):
            # Retrieve the image stream label as string
            image_stream_label = device_data_provider.get_image_stream_label(stream_id)
            # print(image_stream_label)
            # Retrieve the image data for a given timestamp
            raw_image_data = device_data_provider.get_image(timestamp_ns, stream_id)

            calib = device_data_provider.get_camera_calibration(stream_id)
            


            if image_stream_label == 'camera-rgb':
                
                image_data = calibration.distort_by_calibration(raw_image_data, pinhole, calib[1])
                image_data = np.rot90(image_data, k=-1)


                image_data_fixed = np.ascontiguousarray(image_data, dtype=np.uint8)

                # pinhole_cw90 = calibration.rotate_camera_calib_cw90deg(pinhole)
                if args.save_rgb:
                    if not os.path.exists(os.path.join(rgb_save_path, f"{timestamp_ns}.png")):
                        pil_img = Image.fromarray(image_data)
                        pil_img.save(os.path.join(rgb_save_path, f"{timestamp_ns}.png"))

                # Retrieve Object 2d bbox data for this timestamp and specific stream_id
                box2d_collection_with_dt = (
                    object_box2d_data_provider.get_bbox_at_timestamp(
                        stream_id=stream_id,
                        timestamp_ns=timestamp_ns,
                        time_query_options=TimeQueryOptions.CLOSEST,
                        time_domain=TimeDomain.TIME_CODE,
                    )
                )


                if (
                    box2d_collection_with_dt is None
                    and box2d_collection_with_dt.box2d_collection or None
                ):
                    continue

            

                
                object_uids_at_query_timestamp = (
                    box2d_collection_with_dt.box2d_collection.object_uid_list
                )

                # for object_uid in object_uids_with_contact:
                for object_uid in object_uids_at_query_timestamp:
                
                    try:
                        object_name = object_library.object_id_to_name_dict[object_uid]
                        axis_aligned_box2d = box2d_collection_with_dt.box2d_collection.box2ds[object_uid]
                    except:
                        continue

                    bbox = axis_aligned_box2d.box2d
                    visibility_ratio = axis_aligned_box2d.visibility_ratio
                    if bbox is None:
                        continue

                    if bbox.left < 0 or bbox.top < 0:
                        # skip or clamp
                        continue
                    
                    # Compute the bottom-right corner
                    x1 = bbox.left
                    y1 = bbox.top
                    x2 = x1 + bbox.width
                    y2 = y1 + bbox.height

                    color = object_box2d_colors[object_uids.index(object_uid)]

                    color = (int(color[2] * 255), int(color[1] * 255), int(color[0] * 255))


                    reproj_box = reproject_bbox(box=[x1, y1, x2, y2],
                                               calib1=calib[1],
                                               calib2=pinhole,
                                               )
                    
                    if reproj_box is None : continue

                    if args.save_viz:
                        cv2.rectangle(
                            img=image_data_fixed,
                            pt1=(int(reproj_box[0]), int(reproj_box[1])),
                            pt2=(int(reproj_box[2]), int(reproj_box[3])),
                            color=color,
                            thickness=2
                        )

                    hand_object_infos.append(
                            {'object_uid': object_uid,
                             'object_name': object_name,
                             'visibility': visibility_ratio,
                             'bbox': list(bbox_norm(*reproj_box, width=IMAGE_WIDTH, height=IMAGE_HEIGHT)),
                             'contact': object_uids_with_contact[str(object_uid)],
                            }
                    )

                hand_box2d_collection_with_dt = (
                    hand_box2d_data_provider.get_bbox_at_timestamp(
                        stream_id=stream_id,
                        timestamp_ns=timestamp_ns,
                        time_query_options=TimeQueryOptions.CLOSEST,
                        time_domain=TimeDomain.TIME_CODE,
                    )
                )
                
                if hand_box2d_collection_with_dt is None:
                    continue
                if (
                    hand_box2d_collection_with_dt is None
                    and hand_box2d_collection_with_dt.box2d_collection or None
                ):
                    continue
                
                for hand_uid in HAND_UIDS:
                    hand_name = "left_hand" if hand_uid == LEFT_HAND_INDEX else "right_hand"
                    try:
                        axis_aligned_box2d = hand_box2d_collection_with_dt.box2d_collection.box2ds[hand_uid]
                        visibility_ratio = axis_aligned_box2d.visibility_ratio
                    except: 
                        continue
                    bbox = axis_aligned_box2d.box2d

                    if bbox is None:
                        continue
                  
                    x1 = bbox.left
                    y1 = bbox.top
                    x2 = x1 + bbox.width
                    y2 = y1 + bbox.height  

                    reproj_box = reproject_bbox(box=[x1, y1, x2, y2],
                                               calib1=calib[1],
                                               calib2=pinhole,
                                               )
                    
                    if reproj_box is None: continue

                    if args.save_viz:
                        if hand_uid == LEFT_HAND_INDEX:
                            cv2.rectangle(
                                img=image_data_fixed,
                                pt1=(int(reproj_box[0]), int(reproj_box[1])),
                                pt2=(int(reproj_box[2]), int(reproj_box[3])),
                                color=(0,255,0),
                                thickness=2
                            )
                        if hand_uid == RIGHT_HAND_INDEX:
                            cv2.rectangle(
                                img=image_data_fixed,
                                pt1=(int(reproj_box[0]), int(reproj_box[1])),
                                pt2=(int(reproj_box[2]), int(reproj_box[3])),
                                color=(255,0,0),
                                thickness=2
                            )
                    hand_object_infos.append(
                        {
                            'object_uid': hand_uid,
                            'object_name': hand_name,
                            'visibility': visibility_ratio,
                            'bbox': list(bbox_norm(*reproj_box,  width=IMAGE_WIDTH, height=IMAGE_HEIGHT)),
                            'contact': hand_uids_with_contact[str(hand_uid)],
                        }
                    )

                 
                if args.save_viz:   
               
                    # raw_image_data = np.rot90(raw_image_data, k=-1)
                    pil_img = Image.fromarray(image_data_fixed)
                    pil_img.save(os.path.join(rgb_box_save_path, f"{timestamp_ns}-{image_stream_label}-bbox.png"))
                   
            elif save_slam:
                image_data = calibration.distort_by_calibration(image_data, pinhole_slam, calib[1])
                image_data = np.rot90(image_data, k=-1)
                pil_img = Image.fromarray(image_data)
                pil_img.save(os.path.join(slam_save_path, f"{timestamp_ns}-{image_stream_label}.png"))
            # Visualize the image data (it's a numpy array)
            # log_image(label=f"img/{image_stream_label}", image=image_data)

        save_list.append(
            {
                'ts' : timestamp_ns,
                'hand_object_data': hand_object_infos
            }
        )
    
    
    with open(hand_object_json_save_path, 'w') as f:
        json.dump(save_list, f)

    print(f'Complete! Data stored to {hand_object_json_save_path}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Process and save 3D hand dataset information.'
    )
    
    parser.add_argument('--seq_path', type=str, required=True,
                        help='Path to the sequence folder (e.g., /path/to/sequence).')
    
    parser.add_argument('--mano_model_path', type=str, required=True,
                        help='Path to the MANO hand model (e.g., /path/to/mano/model).')
    
    parser.add_argument('--save_rgb', action='store_true')
    
    parser.add_argument('--save_slam', action='store_true',
                        help='Flag indicating whether to save SLAM results.')
    
    parser.add_argument('--save_viz', action='store_true', 
                        help='Indicate whether to plot the boxes and save the plotted figures')
    
    args = parser.parse_args()
    
    main(args)