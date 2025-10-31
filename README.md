# FruitSplat

## Installation 

1. Install Astral uv (https://docs.astral.sh/uv/getting-started/installation/): 

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Create virtual environment and activate

Navigate to root directory of fruitsplat and run the following commands in the terminal:

```
uv sync
source .venv/bin/activate
```

## Running FruitSplat

1. Process Video

```
uv run ns-process-data-fruitsplat --data /path/to/video --output_dir /path/to/output_dir/processed_video
```

2. Train Splat

```
uv run ns-train fruitsplat \
    --data /path/to/processed_data \
    --output_dir ./outputs \
    --logging.local-writer.max-log-size 1
```

3. Run Evaluation

```
uv run ns-eval-fruitsplat \
    --config-pre /path/to/pre_manipulation_splat_config \
    --config-post /path/to/post_manipulation_splat_config \
    --output_dir /path/to/output_dir \
    --bruise-threshold 0.55
```
