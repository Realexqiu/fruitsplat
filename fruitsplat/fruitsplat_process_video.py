# Copyright 2022 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Processes a video to a nerfstudio compatible dataset and generate both YOLO and SAM2 masks."""

import shutil
from dataclasses import dataclass
from typing import Literal, Optional, Union
import contextlib
import os

import tyro
from typing_extensions import Annotated

from nerfstudio.process_data import equirect_utils, process_data_utils, colmap_utils
from nerfstudio.process_data.colmap_converter_to_nerfstudio_dataset import ColmapConverterToNerfstudioDataset
from nerfstudio.process_data.process_data_utils import CAMERA_MODELS
from nerfstudio.utils.rich_utils import CONSOLE, status
from nerfstudio.utils.scripts import run_command
from packaging.version import Version
from ultralytics import YOLO
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import torch
import cv2
import numpy as np
from pathlib import Path


def filter_red_region(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Filter mask to keep only red regions (removes green leaves) and fill holes.

    Args:
        image_rgb: RGB image as numpy array
        mask: Binary mask from SAM2

    Returns:
        Refined binary mask containing only red regions with holes filled
    """
    # Convert to HSV color space for better color filtering
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)

    # Define red color ranges in HSV
    # Red wraps around in HSV, so we need two ranges
    # Lower red range (0-10 degrees)
    lower_red1 = np.array([0, 40, 40])
    upper_red1 = np.array([10, 255, 255])

    # Upper red range (170-180 degrees)
    lower_red2 = np.array([170, 40, 40])
    upper_red2 = np.array([180, 255, 255])

    # Create masks for both red ranges
    red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    # Combine red masks
    red_mask = cv2.bitwise_or(red_mask1, red_mask2)

    # Combine SAM2 mask with color filter (keep only red regions within SAM2 mask)
    refined_mask = cv2.bitwise_and(mask, red_mask)

    # Apply morphological operations to clean up the mask
    kernel = np.ones((5, 5), np.uint8)
    refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_CLOSE, kernel)
    refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_OPEN, kernel)

    # Fill holes in the mask using contour-based approach
    # Find contours
    contours, _ = cv2.findContours(refined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) > 0:
        # Find the largest contour (main strawberry body)
        largest_contour = max(contours, key=cv2.contourArea)

        # Create a new mask and fill the largest contour (this fills all holes)
        filled_mask = np.zeros_like(refined_mask)
        cv2.drawContours(filled_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)

        return filled_mask

    return refined_mask


@dataclass
class VideoToNerfstudioDatasetFruitsplatSAM2(ColmapConverterToNerfstudioDataset):
    """Process videos into a nerfstudio dataset.

    This script does the following:

    1. Converts the video into images and downscales them.
    2. Calculates the camera poses for each image using `COLMAP <https://colmap.github.io/>`_.
    3. Applies YOLO segmentation model to images and outputs corresponding bruise masks
    4. Applies SAM2 with point-based prompting to get strawberry masks (interactive UI)
    """

    num_frames_target: int = 300
    """Target number of frames to use per video, results may not be exact."""
    percent_radius_crop: float = 1.0
    """Create circle crop mask. The radius is the percent of the image diagonal."""
    matching_method: Literal["exhaustive", "sequential", "vocab_tree"] = "sequential"
    """Feature matching method to use. Vocab tree is recommended for a balance of speed
    and accuracy. Exhaustive is slower but more accurate. Sequential is faster but
    should only be used for videos."""
    random_seed: Optional[int] = None
    """Random seed to select video frames for training set"""
    eval_random_seed: Optional[int] = None
    """Random seed to select video frames for eval set"""
    skip_sam: bool = False
    """If True, skips SAM2 mask generation"""
    skip_yolo: bool = False
    """If True, skips yolo mask generation"""
    filter_red_only: bool = True
    """If True, applies color filtering to keep only red parts of strawberry (removes leaves)"""

    def main(self) -> None:
        """Process video into a nerfstudio dataset."""
        summary_log = []
        summary_log_eval = []
        # Convert video to images
        if self.camera_type == "equirectangular":
            # create temp images folder to store the equirect and perspective images
            temp_image_dir = self.output_dir / "temp_images"
            temp_image_dir.mkdir(parents=True, exist_ok=True)
            summary_log, num_extracted_frames = process_data_utils.convert_video_to_images(
                self.data,
                image_dir=temp_image_dir,
                num_frames_target=self.num_frames_target,
                num_downscales=0,
                crop_factor=(0.0, 0.0, 0.0, 0.0),
                verbose=self.verbose,
                random_seed=self.random_seed,
            )
        else:
            # If we're not dealing with equirects we can downscale in one step.
            summary_log, num_extracted_frames = process_data_utils.convert_video_to_images(
                self.data,
                image_dir=self.image_dir,
                num_frames_target=self.num_frames_target,
                num_downscales=self.num_downscales,
                crop_factor=self.crop_factor,
                verbose=self.verbose,
                image_prefix="frame_train_" if self.eval_data is not None else "frame_",
                keep_image_dir=False,
                random_seed=self.random_seed,
            )
            if self.eval_data is not None:
                summary_log_eval, num_extracted_frames_eval = process_data_utils.convert_video_to_images(
                    self.eval_data,
                    image_dir=self.image_dir,
                    num_frames_target=self.num_frames_target,
                    num_downscales=self.num_downscales,
                    crop_factor=self.crop_factor,
                    verbose=self.verbose,
                    image_prefix="frame_eval_",
                    keep_image_dir=True,
                    random_seed=self.eval_random_seed,
                )
                summary_log += summary_log_eval
                num_extracted_frames += num_extracted_frames_eval

        # Generate planar projections if equirectangular
        if self.camera_type == "equirectangular":
            if self.eval_data is not None:
                raise ValueError("Cannot use eval_data with camera_type equirectangular.")

            perspective_image_size = equirect_utils.compute_resolution_from_equirect(
                self.output_dir / "temp_images", self.images_per_equirect
            )

            equirect_utils.generate_planar_projections_from_equirectangular(
                self.output_dir / "temp_images",
                perspective_image_size,
                self.images_per_equirect,
                crop_factor=self.crop_factor,
            )

            # copy the perspective images to the image directory
            process_data_utils.copy_images(
                self.output_dir / "temp_images" / "planar_projections",
                image_dir=self.output_dir / "images",
                verbose=False,
            )

            # remove the temp_images folder
            shutil.rmtree(self.output_dir / "temp_images", ignore_errors=True)

            self.camera_type = "perspective"

            # # Downscale images
            summary_log.append(process_data_utils.downscale_images(self.image_dir, self.num_downscales, verbose=self.verbose))

        # Create mask
        mask_path = process_data_utils.save_mask(
            image_dir=self.image_dir,
            num_downscales=self.num_downscales,
            crop_factor=(0.0, 0.0, 0.0, 0.0),
            percent_radius=self.percent_radius_crop,
        )
        if mask_path is not None:
            summary_log.append(f"Saved mask to {mask_path}")

        # Run Colmap
        if not self.skip_colmap:
            self._run_colmap(mask_path)

            # Export depth maps
            image_id_to_depth_path, log_tmp = self._export_depth()
            summary_log += log_tmp

            summary_log += self._save_transforms(num_extracted_frames, image_id_to_depth_path, mask_path)
        else:
            CONSOLE.log("[bold green]: Colmap Generation Skipped:")

        ## YOLO Segmentation -----------------------------------------------------------------------------------------
        if not self.skip_yolo:
            CONSOLE.log("[bold green]: YOLO Mask Generation Started:")
            # Path to best weights for YOLO segmentation model
            yolo_weights = (Path(__file__).parent.parent / 'fruitsplat' / 'models' / 'fruitsplat_yolo.pt').resolve()

            # Apply YOLO segmentation model to each image
            bruise_counter = 0
            yolo_model = YOLO(yolo_weights)
            yolo_mask_dir = self.output_dir / "yolo_masks"
            yolo_mask_dir.mkdir(parents=True, exist_ok=True)

            # Iterate through each image in the image directory
            for image_path in self.image_dir.iterdir():
                if image_path.suffix not in [".jpg", ".png"]:
                    continue

                # Run YOLO model on image
                bruise_confidence = 0.8
                yolo_results = yolo_model(str(image_path), verbose=False, conf=bruise_confidence)
                yolo_pred = yolo_results[0]

                # Load the original image
                img = cv2.imread(str(image_path))

                # Create black and white image to save binary mask
                yolo_binary_mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)

                # Save mask if YOLO model detected any bruises
                if yolo_pred.masks is not None:

                    # Extract the mask (pred.masks.data contains the binary masks)
                    yolo_masks_list = yolo_pred.masks.data.cpu().numpy()  # Convert to numpy array if needed

                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR (OpenCV) to RGB (matplotlib)

                    # Iterate through each mask in masks list to combine into one mask file (if multiple bruises detected)
                    for yolo_mask in yolo_masks_list:
                        yolo_mask_resized = cv2.resize(yolo_mask, (img.shape[1], img.shape[0]))  # Ensure mask matches image size
                        yolo_binary_mask[yolo_mask_resized > 0.5] = 255

                    bruise_counter += 1

                # Save combined binary mask
                yolo_combined_mask_path = yolo_mask_dir / f"{image_path.stem}_bruise_mask.png"
                cv2.imwrite(str(yolo_combined_mask_path), yolo_binary_mask)

            CONSOLE.log("[bold green]:tada: :tada: :tada: All DONE :tada: :tada: :tada:")
            CONSOLE.log("[bold green]:tada: :tada: :tada: YOLO masks successfully generated! :tada: :tada: :tada:")
            CONSOLE.log(f"[bold blue]Found bruises in {bruise_counter} out of {num_extracted_frames} images")
        else:
            CONSOLE.log("[bold green]: YOLO Mask Generation Skipped:")

        ## SAM2 Mask Segmentation with Point-Based UI
        if not self.skip_sam:
            CONSOLE.log("[bold green]: SAM2 Mask Generation Started:")
            # SAM2 Parameters:
            SAM2_CHECKPOINT = str((Path(__file__).parent.parent / 'fruitsplat' / 'models' / 'sam2.1_hiera_base_plus.pt').resolve())
            SAM2_MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"  # This will be looked up in the SAM2 package
            DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

            # Directories (assuming these directories already exist)
            sam_mask_dir = self.output_dir / "sam2_masks"  # Output folder for masks
            sam_mask_dir.mkdir(parents=True, exist_ok=True)

            # Build SAM2 image predictor
            sam2_model = build_sam2(SAM2_MODEL_CONFIG, SAM2_CHECKPOINT, device=DEVICE)
            sam2_predictor = SAM2ImagePredictor(sam2_model)

            # Get all image paths
            image_paths = sorted([p for p in self.image_dir.iterdir() if p.suffix.lower() in [".jpg", ".png", ".jpeg"]])

            if len(image_paths) == 0:
                CONSOLE.log("[bold red]No images found in the image directory!")
                return

            # Interactive point selection on first frame
            CONSOLE.log("[bold yellow]Please select a point on the strawberry in the first frame...")
            CONSOLE.log("[bold yellow]Instructions:")
            CONSOLE.log("  - Left click: Select point on strawberry (positive)")
            CONSOLE.log("  - Right click: Select background point (negative)")
            CONSOLE.log("  - Press 'r': Reset points")
            CONSOLE.log("  - Press 'c': Confirm and continue")
            CONSOLE.log("  - Press 'q': Quit")

            first_image_path = image_paths[0]
            first_image = cv2.imread(str(first_image_path))
            first_image_rgb = cv2.cvtColor(first_image, cv2.COLOR_BGR2RGB)

            # Get point selection from user
            point_coords, point_labels, confirmed_mask = self._interactive_point_selection(
                first_image_rgb, sam2_predictor, first_image_path.name, self.filter_red_only
            )

            if point_coords is None or not confirmed_mask:
                CONSOLE.log("[bold red]Mask selection cancelled. Skipping SAM2 generation.")
                return

            # Create strawberry counter
            strawberry_counter = 0

            # Apply SAM2 to all frames using the confirmed point
            CONSOLE.log(f"[bold green]Applying mask to all {len(image_paths)} frames...")
            for idx, image_path in enumerate(image_paths):
                # Load image
                image = cv2.imread(str(image_path))
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                h, w, _ = image_rgb.shape

                # Set image for SAM2 predictor
                with torch.inference_mode(), torch.autocast(DEVICE, dtype=torch.bfloat16):
                    sam2_predictor.set_image(image_rgb)

                    # Run SAM2 to get mask for the given point
                    masks, scores, logits = sam2_predictor.predict(
                        point_coords=point_coords,
                        point_labels=point_labels,
                        multimask_output=True
                    )

                # Select best mask (highest score)
                best_mask_idx = np.argmax(scores)
                final_mask = masks[best_mask_idx]

                # Convert to binary mask
                binary_mask = (final_mask > 0.5).astype(np.uint8) * 255

                # Apply color filtering to keep only red regions (remove green leaves)
                if self.filter_red_only:
                    binary_mask = filter_red_region(image_rgb, binary_mask)

                if np.count_nonzero(binary_mask) > 0:
                    strawberry_counter += 1

                # Save the binary mask
                sam_output_mask_path = sam_mask_dir / f"{image_path.stem}_strawberry_mask.png"
                cv2.imwrite(str(sam_output_mask_path), binary_mask)

                # Progress indicator
                if (idx + 1) % 10 == 0:
                    CONSOLE.log(f"[bold blue]Processed {idx + 1}/{len(image_paths)} frames...")

            CONSOLE.log("[bold green]:tada: :tada: :tada: All DONE :tada: :tada: :tada:")
            CONSOLE.log("[bold green]:tada: :tada: :tada: SAM2 masks successfully generated! :tada: :tada: :tada:")
            CONSOLE.log(f"[bold blue] {strawberry_counter} frames out of {len(image_paths)} with strawberries found.")
        else:
            CONSOLE.log("[bold green]: SAM2 Mask Generation Skipped:")

        for summary in summary_log:
            CONSOLE.log(summary)

    def _run_colmap(self, mask_path: Optional[Path] = None):
        """Override parent's _run_colmap to disable multiple COLMAP models.

        This ensures only sparse/0 is created instead of sparse/0 and sparse/1,
        which can cause issues with splat training.

        Args:
            mask_path: Path to the camera mask. Defaults to None.
        """
        self.absolute_colmap_path.mkdir(parents=True, exist_ok=True)

        # Get COLMAP version
        colmap_version = colmap_utils.get_colmap_version(self.colmap_cmd)

        # Delete existing database to start fresh
        colmap_database_path = self.absolute_colmap_path / "database.db"
        colmap_database_path.unlink(missing_ok=True)

        # Determine image directory
        if self.skip_image_processing:
            image_dir = self.data
        else:
            image_dir = self.image_dir

        # Feature extraction
        feature_extractor_cmd = [
            f"{self.colmap_cmd} feature_extractor",
            f"--database_path {self.absolute_colmap_path / 'database.db'}",
            f"--image_path {image_dir}",
            "--ImageReader.single_camera 1",
            f"--ImageReader.camera_model {CAMERA_MODELS[self.camera_type].value}",
            f"--SiftExtraction.use_gpu {int(self.gpu)}",
        ]
        if mask_path is not None:
            feature_extractor_cmd.append(f"--ImageReader.camera_mask_path {mask_path}")
        feature_extractor_cmd = " ".join(feature_extractor_cmd)

        with status(msg="[bold yellow]Running COLMAP feature extractor...", spinner="moon", verbose=self.verbose):
            run_command(feature_extractor_cmd, verbose=self.verbose)
        CONSOLE.log("[bold green]:tada: Done extracting COLMAP features.")

        # Feature matching
        feature_matcher_cmd = [
            f"{self.colmap_cmd} {self.matching_method}_matcher",
            f"--database_path {self.absolute_colmap_path / 'database.db'}",
            f"--SiftMatching.use_gpu {int(self.gpu)}",
        ]
        if self.matching_method == "vocab_tree":
            vocab_tree_filename = colmap_utils.get_vocab_tree()
            feature_matcher_cmd.append(f'--VocabTreeMatching.vocab_tree_path "{vocab_tree_filename}"')
        feature_matcher_cmd = " ".join(feature_matcher_cmd)

        with status(msg="[bold yellow]Running COLMAP feature matcher...", spinner="runner", verbose=self.verbose):
            run_command(feature_matcher_cmd, verbose=self.verbose)
        CONSOLE.log("[bold green]:tada: Done matching COLMAP features.")

        # Bundle adjustment with multiple_models disabled
        sparse_dir = self.absolute_colmap_path / "sparse"
        sparse_dir.mkdir(parents=True, exist_ok=True)
        mapper_cmd = [
            f"{self.colmap_cmd} mapper",
            f"--database_path {self.absolute_colmap_path / 'database.db'}",
            f"--image_path {image_dir}",
            f"--output_path {sparse_dir}",
            "--Mapper.multiple_models 0",  # FIX: Disable multiple models to prevent sparse/1 creation
        ]
        if colmap_version >= Version("3.7"):
            mapper_cmd.append("--Mapper.ba_global_function_tolerance=1e-6")
        mapper_cmd = " ".join(mapper_cmd)

        with status(
            msg="[bold yellow]Running COLMAP bundle adjustment... (This may take a while)",
            spinner="circle",
            verbose=self.verbose,
        ):
            run_command(mapper_cmd, verbose=self.verbose)
        CONSOLE.log("[bold green]:tada: Done COLMAP bundle adjustment.")

        # Refine intrinsics if requested
        if self.refine_intrinsics:
            with status(msg="[bold yellow]Refine intrinsics...", spinner="dqpb", verbose=self.verbose):
                bundle_adjuster_cmd = [
                    f"{self.colmap_cmd} bundle_adjuster",
                    f"--input_path {sparse_dir}/0",
                    f"--output_path {sparse_dir}/0",
                    "--BundleAdjustment.refine_principal_point 1",
                ]
                run_command(" ".join(bundle_adjuster_cmd), verbose=self.verbose)
            CONSOLE.log("[bold green]:tada: Done refining intrinsics.")

    def _interactive_point_selection(self, image_rgb, predictor, image_name, filter_red_only=True):
        """Interactive UI for point selection and mask verification.

        Args:
            image_rgb: RGB image as numpy array
            predictor: SAM2ImagePredictor instance
            image_name: Name of the image file
            filter_red_only: If True, apply color filtering to show only red regions

        Returns:
            tuple: (point_coords, point_labels, confirmed) where confirmed is True if user accepted the mask
        """
        # Store points
        points = []
        labels = []
        current_mask = None

        # Create a copy for visualization
        display_image = image_rgb.copy()

        # Set image for predictor
        device_type = predictor.device.type if hasattr(predictor.device, 'type') else str(predictor.device).split(':')[0]
        with torch.inference_mode(), torch.autocast(device_type, dtype=torch.bfloat16):
            predictor.set_image(image_rgb)

        def mouse_callback(event, x, y, flags, param):
            nonlocal points, labels, current_mask, display_image

            if event == cv2.EVENT_LBUTTONDOWN:
                # Left click - positive point
                points.append([x, y])
                labels.append(1)
                CONSOLE.log(f"[bold green]Added positive point at ({x}, {y})")
                update_mask()

            elif event == cv2.EVENT_RBUTTONDOWN:
                # Right click - negative point
                points.append([x, y])
                labels.append(0)
                CONSOLE.log(f"[bold red]Added negative point at ({x}, {y})")
                update_mask()

        def update_mask():
            nonlocal current_mask, display_image

            if len(points) == 0:
                display_image = image_rgb.copy()
                cv2.imshow(window_name, cv2.cvtColor(display_image, cv2.COLOR_RGB2BGR))
                return

            # Convert points to numpy array
            point_coords_np = np.array(points, dtype=np.float32)
            point_labels_np = np.array(labels, dtype=np.int32)

            # Predict mask
            with torch.inference_mode(), torch.autocast(device_type, dtype=torch.bfloat16):
                masks, scores, _ = predictor.predict(
                    point_coords=point_coords_np,
                    point_labels=point_labels_np,
                    multimask_output=True
                )

            # Select best mask
            best_mask_idx = np.argmax(scores)
            current_mask = masks[best_mask_idx]

            # Convert to binary for visualization
            binary_mask_viz = (current_mask > 0.5).astype(np.uint8) * 255

            # Apply color filtering if enabled
            if filter_red_only:
                binary_mask_viz = filter_red_region(image_rgb, binary_mask_viz)

            # Create visualization
            display_image = image_rgb.copy()

            # Overlay mask in semi-transparent green
            mask_overlay = np.zeros_like(display_image)
            mask_overlay[binary_mask_viz > 0] = [0, 255, 0]  # Green
            display_image = cv2.addWeighted(display_image, 0.7, mask_overlay, 0.3, 0)

            # Draw points
            for i, (pt, lbl) in enumerate(zip(points, labels)):
                color = (0, 255, 0) if lbl == 1 else (255, 0, 0)  # Green for positive, red for negative
                cv2.circle(display_image, tuple(pt), 8, color, -1)
                cv2.circle(display_image, tuple(pt), 10, (255, 255, 255), 2)

            # Convert to BGR for display
            cv2.imshow(window_name, cv2.cvtColor(display_image, cv2.COLOR_RGB2BGR))

        # Create window
        window_name = f"SAM2 Point Selection - {image_name}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)
        cv2.setMouseCallback(window_name, mouse_callback)

        # Initial display
        cv2.imshow(window_name, cv2.cvtColor(display_image, cv2.COLOR_RGB2BGR))

        CONSOLE.log("[bold yellow]Waiting for user input...")

        # Event loop
        confirmed = False
        while True:
            key = cv2.waitKey(1) & 0xFF

            if key == ord('c'):
                # Confirm
                if len(points) > 0 and current_mask is not None:
                    confirmed = True
                    CONSOLE.log("[bold green]Mask confirmed!")
                    break
                else:
                    CONSOLE.log("[bold red]Please select at least one point first!")

            elif key == ord('r'):
                # Reset
                points = []
                labels = []
                current_mask = None
                display_image = image_rgb.copy()
                cv2.imshow(window_name, cv2.cvtColor(display_image, cv2.COLOR_RGB2BGR))
                CONSOLE.log("[bold yellow]Points reset. Please select new points.")

            elif key == ord('q'):
                # Quit
                CONSOLE.log("[bold red]Mask selection cancelled.")
                break

        cv2.destroyAllWindows()

        if confirmed and len(points) > 0:
            point_coords_final = np.array(points, dtype=np.float32)
            point_labels_final = np.array(labels, dtype=np.int32)
            return point_coords_final, point_labels_final, True
        else:
            return None, None, False


Commands = tyro.conf.FlagConversionOff[
    Union[
        Annotated[VideoToNerfstudioDatasetFruitsplatSAM2, tyro.conf.subcommand(name="video")],
    ]
]


def entrypoint():
    """Entrypoint for use with pyproject scripts."""
    tyro.extras.set_accent_color("bright_yellow")
    tyro.cli(Commands).main()


if __name__ == "__main__":
    entrypoint()


def get_parser_fn():
    """Get the parser function for the sphinx docs."""
    return tyro.extras.get_parser(Commands)  # noqa
