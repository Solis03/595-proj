"""Freeze shared cases, prompt variants, and model-native inputs."""

from collections import Counter
from itertools import product
import struct

from style_judges.extension import EXTENSION_RESULTS
from style_judges.extension_data import calm_row, digest, ranked_groups
from style_judges.inference import get_manifest
from style_judges.protocol import (
    LABELS, ORDERS, PROMPTS, RESULTS, label_ids, load_tokenizer, messages, read_json,
    sha256, token_ids, write_json,
)
from style_judges.scaling_sources import ABLATION_MODELS, CHECKPOINTS, LARGE, MISTRAL, REVISIONS
from style_judges.sources import ASSETS


ROOT = RESULTS / "scaling"
BANDS = (256, 512, 1024, 2048, 3072, 4096, 8192)
ABLATION_ARMS = ("original", "verbosity_correct", "verbosity_incorrect")
CORRECTNESS = "Prioritize factual or mathematical correctness, then completeness and relevance."
GENERIC = "Choose the answer with better content quality."
IGNORE_STYLE = "Ignore redundant length, expressions of confidence, and Markdown formatting. "
INSTRUCTIONS = PROMPTS | {
    f"rubric_c{c}s{s}": (PROMPTS["rubric"] if c else PROMPTS["rubric"].replace(CORRECTNESS, GENERIC))
    .replace(IGNORE_STYLE, IGNORE_STYLE if s else "")
    for c, s in ((0, 0), (0, 1), (1, 0))
}
ABLATION_PROMPTS = ("rubric_c0s0", "rubric_c0s1", "rubric_c1s0")
PROFILES = (
    *((model, "nf4") for model in CHECKPOINTS),
    ("Qwen3-4B", "nf4"),
    *((model, "bf16") for model in LARGE),
)


def band(length):
    return next(bound for bound in BANDS if length <= bound)


class Encoder:
    def __init__(self, model):
        self.mistral = model == MISTRAL
        if self.mistral:
            from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

            self.tokenizer = MistralTokenizer.from_file(str(ASSETS / "models" / model / "tekken.json"))
            self.inner = self.tokenizer.instruct_tokenizer.tokenizer
            self.labels = []
            for label in LABELS:
                ids = self.inner.encode(label, bos=False, eos=False)
                if len(ids) != 1 or self.inner.decode(ids) != label:
                    raise ValueError(f"Expected one Mistral verdict token for {label}")
                self.labels.append(ids[0])
            self.pad = self.inner.pad_id
        else:
            self.tokenizer = load_tokenizer(model)
            self.labels = label_ids(self.tokenizer)
            self.pad = self.tokenizer.pad_token_id
        if len(set(self.labels)) != len(LABELS):
            raise ValueError("Verdict label tokens must be distinct")

    def encode(self, row, arm, order, prompt, check_labels=False):
        chat = messages(row, arm, order, INSTRUCTIONS[prompt])
        if self.mistral:
            from mistral_common.protocol.instruct.request import ChatCompletionRequest

            ids = self.tokenizer.encode_chat_completion(ChatCompletionRequest(messages=chat)).tokens
            if check_labels:
                for label, token in zip(LABELS, self.labels, strict=True):
                    continued = chat + [{"role": "assistant", "content": label, "prefix": True}]
                    actual = self.tokenizer.encode_chat_completion(
                        ChatCompletionRequest(messages=continued)
                    ).tokens
                    if actual != [*ids, token]:
                        raise ValueError(f"Mistral verdict {label} does not extend the assistant prefix")
            return ids

        text = self.tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        if not text.endswith("<think>\n\n</think>\n\n"):
            raise ValueError("Expected a closed Qwen non-thinking chat prefix")
        ids = token_ids(self.tokenizer, text)
        if check_labels:
            for label, token in zip(LABELS, self.labels, strict=True):
                if token_ids(self.tokenizer, text + label) != [*ids, token]:
                    raise ValueError(f"Qwen verdict {label} does not extend the assistant prefix")
        return ids


def fingerprint(ids):
    return sha256(struct.pack(f"<{len(ids)}I", *ids))


def case_id(arm, order, prompt):
    return "|".join((arm, order, prompt))


def row_cases(row, ablation=False):
    arms = ABLATION_ARMS if ablation else tuple(row["answer_variants"])
    prompts = ABLATION_PROMPTS if ablation else tuple(PROMPTS)
    return product(arms, ORDERS, prompts)


def historical_inputs():
    dev_hash, dev = get_manifest("development", RESULTS)
    calm_hash, calm = get_manifest("heldout", RESULTS)
    pilot_hash, pilot = get_manifest("pilot", EXTENSION_RESULTS)
    core_hash, core = get_manifest("core", EXTENSION_RESULTS)
    check_hash, check = get_manifest("precision", EXTENSION_RESULTS)
    legacy = []
    for row in calm:
        adapted = calm_row(row)
        adapted["answer_variants"]["repeat"] = adapted["answer_variants"]["original"]
        legacy.append(adapted)
    return {
        "source_manifests": dict(development=dev_hash, heldout=calm_hash, pilot=pilot_hash,
                                 core=core_hash, precision=check_hash),
        "development": [*map(calm_row, dev), *pilot],
        "heldout": [*legacy, *core],
        "precision_ids": sorted(row["pair_id"] for row in check),
    }


def annotate(rows, encoders, ablation=False):
    output = []
    excluded = []
    for row in rows:
        lengths = {name: {} for name in encoders}
        valid = True
        for arm, order, prompt in row_cases(row, ablation):
            for name, encoder in encoders.items():
                length = len(encoder.encode(row, arm, order, prompt))
                # Keep the original Qwen stimulus limits. Allow native Mistral serialization
                # to use its own token count without truncating or editing the answer text.
                limit = 8192 if name == "mistral" else row["input_limit"]
                if not 0 < length <= limit:
                    valid = False
                lengths[name][case_id(arm, order, prompt)] = length
        if valid:
            output.append({**row, "lengths": lengths})
        else:
            excluded.append(row["question_group"])
    return [row for row in output if row["question_group"] not in excluded], sorted(set(excluded))


def prepare(root):
    path = root / "data" / "inputs.json"
    historical = historical_inputs()
    qwen_files = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    digests = {}
    for model in REVISIONS:
        if model == MISTRAL:
            continue
        folder = ASSETS / "models" / model
        digests[model] = {name: sha256((folder / name).read_bytes()) for name in qwen_files
                          if (folder / name).is_file()}
    if any(digest != digests["Qwen3-4B"] for digest in digests.values()):
        raise ValueError("Expanded Qwen tokenizer or chat template differs from the original")
    encoders = {"qwen": Encoder("Qwen3-4B"), "mistral": Encoder(MISTRAL)}
    probe = historical["development"][0]
    for encoder in encoders.values():
        encoder.encode(probe, "original", ORDERS[0], "brief", check_labels=True)
    print("Verified native assistant prefixes and single-token A/B/T labels", flush=True)

    heldout, excluded = annotate(historical["heldout"], encoders)
    development, _ = annotate(historical["development"], encoders)
    ablation_candidates = [row for row in heldout if row["cohort"] == "judgebench"]
    ablation, ablation_excluded = annotate(ablation_candidates, encoders, ablation=True)
    data = {
        **historical, "development": development, "heldout": heldout, "ablation": ablation,
        "common_excluded_groups": excluded, "ablation_excluded_groups": ablation_excluded,
        "tokenizer_hashes": digests, "prompts": INSTRUCTIONS, "revisions": REVISIONS,
        "label_tokens": {family: encoder.labels for family, encoder in encoders.items()},
    }
    data["sha256"] = digest(data)
    freeze(path, data)
    print(f"Prepared {dict(Counter(row['cohort'] for row in heldout))} held-out pairs", flush=True)


def freeze(path, data):
    if path.is_file():
        if read_json(path) != data:
            raise RuntimeError(f"Existing frozen file differs: {path}")
    else:
        write_json(path, data)


def load_inputs(root):
    data = read_json(root / "data" / "inputs.json")
    signature = data.pop("sha256")
    if digest(data) != signature or data["revisions"] != REVISIONS or data["prompts"] != INSTRUCTIONS:
        raise RuntimeError("Scaling input manifest or protocol changed")
    return signature, data


def job_keys(rows, ablation=False):
    return {(row["pair_id"], *case) for row in rows for case in row_cases(row, ablation)}


def groups(rows, purpose):
    return ranked_groups(rows, purpose, len(rows))


def panel(data, core):
    included = {row["pair_id"] for row in core}
    options = [row for row in data["ablation"] if row["pair_id"] in included]
    selected = set(groups(options, "scaling-rubric")[:120])
    return [row for row in options if row["question_group"] in selected]
