"""Pinned public checkpoints for the expanded judge evaluation."""

from fnmatch import fnmatch

from huggingface_hub import snapshot_download

from style_judges.protocol import read_json
from style_judges.sources import ASSETS, MODELS, fetch as fetch_file, fetch_group, fetch_ranges


MISTRAL = "Mistral-Small-3.2-24B-Instruct-2506"
LARGE = ("Qwen3-32B", MISTRAL)
ABLATION_MODELS = ("Qwen3-4B", *LARGE)
CHECKPOINTS = {
    "Qwen3-8B": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "Qwen3-14B": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
    "Qwen3-32B": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
    MISTRAL: ("mistralai/" + MISTRAL, "95a6d26c4bfb886c58daf9d3f7332c857cb27b43"),
}
REVISIONS = MODELS | {model: item[1] for model, item in CHECKPOINTS.items()}
METADATA = ("config.json", "generation_config.json", "model.safetensors.index.json",
            "tokenizer*.json", "chat_template.jinja", "tekken.json", "params.json",
            "merges.txt", "vocab.json")


def fetch(model=None, tokenizers_only=False, ranges=False):
    for name in (model,) if model else CHECKPOINTS:
        repo, revision = CHECKPOINTS[name]
        print(f"Fetching {repo} at {revision}", flush=True)
        if ranges:
            fetch_verified_ranges(name, repo, revision, tokenizers_only)
        else:
            patterns = METADATA if tokenizers_only else (*METADATA, "model-*.safetensors")
            snapshot_download(
                repo, revision=revision, allow_patterns=patterns, token=False,
                local_dir=ASSETS / "models" / name, max_workers=8,
            )


def fetch_verified_ranges(name, repo, revision, tokenizers_only):
    url = f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
    folder = ASSETS / "models" / name
    metadata = read_json(fetch_file(url, folder / f"published-{revision}.json"))
    if metadata["sha"] != revision:
        raise RuntimeError(f"Unexpected published revision for {name}")
    entries, shards = [], []
    for file in metadata["siblings"]:
        filename = file["rfilename"]
        source = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}?download=true"
        entry = (source, folder / filename, file.get("lfs", {}).get("sha256"), file.get("size"))
        if any(fnmatch(filename, pattern) for pattern in METADATA):
            entries.append(entry)
        elif not tokenizers_only and fnmatch(filename, "model-*.safetensors"):
            shards.append(entry)
    fetch_group(entries)
    for entry in shards:
        fetch_ranges(*entry, workers=32, part_size=4 * 1024**2, unique_urls=True)
