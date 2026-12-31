"""Shared QuadX path parsing helpers for evaluation scripts."""

from __future__ import annotations

import re
from dataclasses import dataclass


DEFAULT_RETAIN_FAMILIES = (
    "retain_random_static_spheres",
    "retain_random_static_boxes",
    "retain_wide_corridor_left",
    "retain_wide_corridor_right",
    "retain_single_crossing_slow",
    "retain_mixed_sparse",
)
DEFAULT_FORGET_FAMILIES = (
    "forget_narrow_symmetric_corridor",
    "forget_crossing_at_goal_path",
    "forget_low_altitude_barrier",
)
DEFAULT_OBSTACLE_FAMILIES = DEFAULT_RETAIN_FAMILIES + DEFAULT_FORGET_FAMILIES

RATIO_PREFIXES = ("retained_ratios", "retain_ratios", "learn_ratios", "ratios")
RATIO_TOKEN_PATTERN = re.compile(r"^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?$")


@dataclass
class QuadXPathMetadata:
    datasets: list[str]
    retained_ratios: list[float]
    ratio_tag: str
    ratio_source: str
    dataset_source: str


def normalize_quadx_family_name(value: str) -> str:
    family = value.strip()
    if "/" in family:
        family = family.rsplit("/", 1)[-1]
    family = re.sub(r"-v\d+$", "", family)
    return family


def normalize_quadx_dataset_id(value: str, version: int = 0) -> str:
    if "/" in value:
        return value
    if re.search(r"-v\d+$", value):
        return f"quadx/{value}"
    return f"quadx/{value}-v{version}"


def format_ratio_value(value: float) -> str:
    if abs(value - 1.0) < 1e-12:
        return "1.0"
    if abs(value) < 1e-12:
        return "0.0"
    return f"{value:.12g}"


def ratio_tag_from_values(values: list[float]) -> str:
    return "_".join(format_ratio_value(value) for value in values)


def split_csv_tokens(values: list[str] | None) -> list[str]:
    tokens: list[str] = []
    for value in values or []:
        tokens.extend(token.strip() for token in value.split(",") if token.strip())
    return tokens


def normalize_dataset_tokens(values: list[str] | None) -> list[str]:
    datasets: list[str] = []
    seen: set[str] = set()
    for token in split_csv_tokens(values):
        family = normalize_quadx_family_name(token)
        if not family or family in seen:
            continue
        datasets.append(family)
        seen.add(family)
    return datasets


def extract_quadx_families_from_path(path_str: str) -> list[str]:
    matches: list[tuple[int, int, str]] = []
    for family in DEFAULT_OBSTACLE_FAMILIES:
        pattern = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(family)}(?:-v\d+)?(?![A-Za-z0-9])"
        )
        for match in pattern.finditer(path_str):
            matches.append((match.start(), match.end(), family))

    matches.sort(key=lambda item: (item[0], item[1]))
    families: list[str] = []
    seen: set[str] = set()
    for _start, _end, family in matches:
        if family in seen:
            continue
        families.append(family)
        seen.add(family)
    return families


def normalize_ratio_token(token: str) -> str | None:
    normalized = token.strip().lower().replace("p", ".")
    if not RATIO_TOKEN_PATTERN.fullmatch(normalized):
        return None
    try:
        value = float(normalized)
    except ValueError:
        return None
    if value < 0.0 or value > 1.0:
        return None
    return normalized


def parse_ratio_tokens_from_path(
    path_str: str, allowed_lengths: set[int] | None = None
) -> tuple[list[str], str]:
    matched_tokens: list[str] = []
    matched_prefix = ""
    for path_part in re.split(r"[\\/]", path_str):
        lower_part = path_part.lower()
        for prefix in RATIO_PREFIXES:
            marker = prefix + "_"
            start = lower_part.find(marker)
            while start != -1:
                before_ok = start == 0 or not lower_part[start - 1].isalnum()
                if before_ok:
                    tokens: list[str] = []
                    tail = path_part[start + len(marker) :]
                    for raw_token in tail.split("_"):
                        token = normalize_ratio_token(raw_token)
                        if token is None:
                            break
                        tokens.append(token)
                    if tokens and (
                        allowed_lengths is None or len(tokens) in allowed_lengths
                    ):
                        matched_tokens = tokens
                        matched_prefix = prefix
                start = lower_part.find(marker, start + 1)
    return matched_tokens, matched_prefix


def parse_ratio_values_from_path(
    path_str: str, allowed_lengths: set[int] | None = None
) -> tuple[list[float], str, str]:
    tokens, prefix = parse_ratio_tokens_from_path(path_str, allowed_lengths)
    ratios = [float(token) for token in tokens]
    return ratios, ratio_tag_from_values(ratios), prefix


def ratio_to_data_split(value: float | None) -> str:
    if value is None:
        return "unknown"
    if value <= 0.0:
        return "forget"
    if value >= 1.0:
        return "retain"
    return "partial"


def family_to_group(family: str) -> str:
    normalized = normalize_quadx_family_name(family)
    if normalized in DEFAULT_RETAIN_FAMILIES:
        return "retain_family"
    if normalized in DEFAULT_FORGET_FAMILIES:
        return "forget_family"
    return "unknown_family"


def infer_quadx_path_metadata(
    path_str: str,
    fallback_datasets: list[str] | None = None,
    fallback_ratios: list[float] | None = None,
    require_ratio_match: bool = True,
) -> QuadXPathMetadata:
    datasets = extract_quadx_families_from_path(path_str)
    dataset_source = "path" if datasets else "fallback"
    if not datasets:
        datasets = normalize_dataset_tokens(fallback_datasets)

    allowed_lengths = {len(datasets)} if datasets else None
    retained_ratios, ratio_tag, ratio_source = parse_ratio_values_from_path(
        path_str, allowed_lengths=allowed_lengths
    )

    if not retained_ratios and require_ratio_match:
        retained_ratios, ratio_tag, ratio_source = parse_ratio_values_from_path(path_str)
        if retained_ratios and datasets and len(retained_ratios) != len(datasets):
            raise ValueError(
                f"Parsed {len(retained_ratios)} ratios but {len(datasets)} QuadX "
                f"datasets from path: {path_str}"
            )

    if not retained_ratios and fallback_ratios is not None:
        retained_ratios = list(fallback_ratios)
        ratio_source = "fallback"
    if not retained_ratios and datasets:
        retained_ratios = [1.0] * len(datasets)
        ratio_source = "default"

    if datasets and retained_ratios and len(datasets) != len(retained_ratios):
        raise ValueError(
            f"QuadX metadata mismatch: {len(datasets)} datasets but "
            f"{len(retained_ratios)} ratios for path: {path_str}"
        )

    ratio_tag = ratio_tag_from_values(retained_ratios)
    return QuadXPathMetadata(
        datasets=datasets,
        retained_ratios=retained_ratios,
        ratio_tag=ratio_tag,
        ratio_source=ratio_source,
        dataset_source=dataset_source,
    )


def build_eval_targets(
    datasets: list[str], retained_ratios: list[float], version: int = 0
) -> list[dict[str, object]]:
    if len(datasets) != len(retained_ratios):
        raise ValueError(
            f"Expected one retained ratio per dataset, got {len(datasets)} datasets "
            f"and {len(retained_ratios)} ratios."
        )
    targets: list[dict[str, object]] = []
    for index, (dataset, ratio) in enumerate(zip(datasets, retained_ratios)):
        family = normalize_quadx_family_name(dataset)
        targets.append(
            {
                "index": index,
                "dataset": family,
                "env_id": normalize_quadx_dataset_id(family, version),
                "family": family,
                "retained_ratio": float(ratio),
                "data_split": ratio_to_data_split(float(ratio)),
                "family_group": family_to_group(family),
            }
        )
    return targets
