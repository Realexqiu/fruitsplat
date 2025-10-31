"""
FruitSplat Evaluation File
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import open3d as o3d

import tyro

from nerfstudio.utils.eval_utils import eval_setup
from nerfstudio.utils.rich_utils import CONSOLE
from fruitsplat.fruitsplat_exporter import Export3DGS


def get_bruise_info_from_ply(ply_path):
    """Extract bruise information from exported PLY file colors."""
    pcd = o3d.io.read_point_cloud(str(ply_path))
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)

    if len(colors) == 0:
        return 0, len(points), 0.0

    # In the exporter, bruised points are colored purple (R=1, G=0, B=1)
    # Non-bruised are red (R=1, G=0, B=0)
    # Check for purple coloring (blue channel > 0.5 indicates bruised)
    bruised_mask = colors[:, 2] > 0.5  # Blue channel indicates bruising
    bruised_count = np.sum(bruised_mask)
    total_count = len(points)
    percentage = (bruised_count / total_count) * 100 if total_count > 0 else 0.0

    return bruised_count, total_count, percentage

@dataclass
class ComputeFruitsplatMetrics:
    """Load a checkpoint, compute some Bruise metrics, and save it to a JSON file."""

    # Path to config YAML file for pre and post splats. Tyro automatically creates CLI arguments from class attributes
    config_pre: Path
    config_post: Path

    # Output directory where PLY files and JSON will be saved
    output_dir: Path = Path(".")

    # Name of the output .json file (will be saved in output_dir)
    output_filename: str = "fruitsplat_metrics.json"

    bruise_threshold: float = 0.3
    strawberry_threshold: float = 0.5

    @property
    def output_path(self) -> Path:
        """Path where the JSON file will be saved."""
        return self.output_dir / self.output_filename

    # Path to save rendered outputs to.
    render_output_path: Path = output_dir

    def main(self) -> None:
        """Main function."""

        # Create output directory if it doesn't exist
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load pre-splat config
        pre_config, pre_pipeline, pre_checkpoint_path, _ = eval_setup(self.config_pre)

        # Load post-splat config
        post_config, post_pipeline, post_checkpoint_path, _ = eval_setup(self.config_post)

        assert self.output_path.suffix == ".json"

        if self.render_output_path is not None:
            self.render_output_path.mkdir(parents=True, exist_ok=True)

        # Get the average evaluation image metrics
        pre_metrics_dict = pre_pipeline.get_average_eval_image_metrics(output_path=self.output_dir, get_std=True)
        post_metrics_dict = post_pipeline.get_average_eval_image_metrics(output_path=self.output_dir, get_std=True)

        CONSOLE.print(f"[bold cyan] Using Bruise Threshold: {self.bruise_threshold}")
        CONSOLE.print(f"[bold cyan] Using Strawberry Threshold: {self.strawberry_threshold}")

        # Export point clouds for pre and post splats 
        pre_gs_exp = Export3DGS(
            load_config=self.config_pre, 
            output_dir=self.output_dir, 
            output_filename="pre_splat.ply", 
            bruise_threshold=self.bruise_threshold, 
            strawberry_threshold=self.strawberry_threshold
            )

        post_gs_exp = Export3DGS(
            load_config=self.config_post, 
            output_dir=self.output_dir, 
            output_filename="post_splat.ply", 
            bruise_threshold=self.bruise_threshold, 
            strawberry_threshold=self.strawberry_threshold
            )

        pre_gs_exp.main()
        post_gs_exp.main()

        # Define point cloud paths (using final filtered versions)
        pre_splat_path = self.output_dir / "final_filtered_pre_splat.ply"
        post_splat_path = self.output_dir / "final_filtered_post_splat.ply"
        
        # Get filtered/exported bruise statistics
        if pre_splat_path.exists():
            pre_bruised_filtered, pre_total_filtered, pre_percentage_filtered = get_bruise_info_from_ply(pre_splat_path)
        else:
            CONSOLE.print(f"[bold yellow]Warning: Pre-splat PLY file not found at {pre_splat_path}")
            CONSOLE.print(f"[yellow]  This likely means filtering removed all points. Using -1 as sentinel value.")
            pre_bruised_filtered, pre_total_filtered, pre_percentage_filtered = -1, -1, -1.0

        if post_splat_path.exists():
            post_bruised_filtered, post_total_filtered, post_percentage_filtered = get_bruise_info_from_ply(post_splat_path)
        else:
            CONSOLE.print(f"[bold yellow]Warning: Post-splat PLY file not found at {post_splat_path}")
            CONSOLE.print(f"[yellow]  This likely means filtering removed all points. Using -1 as sentinel value.")
            post_bruised_filtered, post_total_filtered, post_percentage_filtered = -1, -1, -1.0
        
        # Calculate percentage difference in bruised points (filtered)
        bruised_points_percentage_diff_filtered = post_percentage_filtered - pre_percentage_filtered

        CONSOLE.print(f"[bold yellow]FILTERED/EXPORTED DATA (after PLY export filtering):")
        CONSOLE.print(f"[bold yellow]  Pre-splat Bruised Points: {pre_bruised_filtered}/{pre_total_filtered} ({pre_percentage_filtered:.2f}%)")
        CONSOLE.print(f"[bold yellow]  Post-splat Bruised Points: {post_bruised_filtered}/{post_total_filtered} ({post_percentage_filtered:.2f}%)")
        CONSOLE.print(f"[bold yellow]  Bruised Points Percentage Difference: {bruised_points_percentage_diff_filtered:.2f}%")

        # Get the output and define the names to save to
        benchmark_info = {
            "Pre-Manipulation Splat": {
                "experiment_name": pre_config.experiment_name,
                "method_name": pre_config.method_name,
                "checkpoint": str(pre_checkpoint_path),
                "results": pre_metrics_dict,
            },
            "Post-Manipulation Splat": {
                "experiment_name": post_config.experiment_name,
                "method_name": post_config.method_name,
                "checkpoint": str(post_checkpoint_path),
                "results": post_metrics_dict,
            },
            "Filtered_Export_Data": {
                "Pre-Splat Bruised Points Count": int(pre_bruised_filtered),
                "Post-Splat Bruised Points Count": int(post_bruised_filtered),
                "Pre-Splat Total Points": int(pre_total_filtered),
                "Post-Splat Total Points": int(post_total_filtered),
                "Pre-Splat Bruised Points Percentage": pre_percentage_filtered,
                "Post-Splat Bruised Points Percentage": post_percentage_filtered,
                "Bruised Points Percentage Difference": bruised_points_percentage_diff_filtered
            }
        }

        # Save output to output file
        self.output_path.write_text(json.dumps(benchmark_info, indent=2), "utf8")
        CONSOLE.print(f"Saved results to: {self.output_path}")

def entrypoint():
    """Entrypoint for use with pyproject scripts."""
    print("\n")
    print("================================================")
    print("======== Running FruitSplat Evaluation ========")
    print("================================================")
    tyro.extras.set_accent_color("bright_yellow")
    tyro.cli(ComputeFruitsplatMetrics).main()


if __name__ == "__main__":
    entrypoint()

# For sphinx docs
get_parser_fn = lambda: tyro.extras.get_parser(ComputeFruitsplatMetrics)  # noqa

