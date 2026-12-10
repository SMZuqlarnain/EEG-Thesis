"""Pre-training checks for E2. Exits nonzero when a check fails.

The full training script runs this file first and does not train after a failure.
"""

from __future__ import annotations

import json
import re
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))

from data_bundle import EXPECTED, configure_runtime, load_verified_data, reference_hashes, require  # noqa: E402
from e2.pipeline import cycles_per_sample_split  # noqa: E402
from metrics import embedding_collapse  # noqa: E402
from model import FixedNormalizedFrequencyModel  # noqa: E402
from models.broadband import BroadbandEEGTransformer  # noqa: E402
from models.data import materialize  # noqa: E402
from objective import augment, batch_loss  # noqa: E402
from preprocessing import (  # noqa: E402
    N_TIMES,
    partition_records,
    region_bin_indices,
)

REPORT_DIR = ROOT / "reports" / "E2_fixed_normalized_frequency"
RESULT_JSON = OUT / "results" / "pretrain_validation.json"
FORBIDDEN = re.compile(
    r"(?i)(\bhertz\b|\bhz\b|\btheta\b|\balpha\b|\bbeta\b|\bgamma\b|\bdelta\b|\b500\b|sampling_rate|line noise|butterworth)"
)


def check_language() -> dict:
    offenders = []
    for path in sorted(OUT.glob("*.py")):
        if path.name == "validate_pretrain.py":
            continue
        text = path.read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), start=1):
            if FORBIDDEN.search(line):
                offenders.append(f"{path.name}:{number}:{line.strip()}")
    require(not offenders, "Forbidden frequency language in implementation: " + " | ".join(offenders))
    saved = json.loads((OUT / "frequency_partition.json").read_text(encoding="utf-8"))
    blob = json.dumps(saved)
    require(FORBIDDEN.search(blob) is None, "Forbidden frequency language in frequency_partition.json.")
    config = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    require(FORBIDDEN.search(json.dumps(config)) is None, "Forbidden frequency language in config.json.")
    return {"python_files_scanned": len(list(OUT.glob('*.py'))), "offenders": []}


def check_partition() -> dict:
    records = partition_records()
    legacy = cycles_per_sample_split(N_TIMES)
    require(len(records) == 4 and len(legacy) == 4, "Expected four regions.")
    for record, old in zip(records, legacy):
        require(old.names_are_physiological is False and old.physiological_name is None, "Legacy partition carries a physiological name.")
        require(old.sampling_rate_hz is None and old.low_hz is None and old.high_hz is None, "Legacy partition contains a Hertz value.")
        require(abs(record["first_bin_cycles_per_sample"] - old.low_cycles_per_sample) < 1e-12, "Region start does not match e2.pipeline.")
        require(abs(record["last_bin_cycles_per_sample"] - old.high_cycles_per_sample) < 1e-12, "Region end does not match e2.pipeline.")
    bins = region_bin_indices()
    assigned = np.concatenate(bins)
    require(np.array_equal(np.sort(assigned), np.arange(1, 126)), "Positive FFT bins are not covered once.")
    require([int(item.size) for item in bins] == [31, 31, 31, 32], "Region widths are not 31, 31, 31, 32.")
    require(int(assigned.min()) == 1 and int(assigned.max()) == 125, "DC or a bin past Nyquist was included.")
    saved = json.loads((OUT / "frequency_partition.json").read_text(encoding="utf-8"))
    require(saved["regions"] == records, "frequency_partition.json does not match the code.")
    require(saved["dc_bin"]["included"] is False, "DC inclusion flag changed.")
    require(saved["nyquist_bin"]["included"] is True and saved["nyquist_bin"]["region_id"] == "R3", "Nyquist bin assignment changed.")
    mask_a = torch.zeros(4, 126)
    mask_b = torch.zeros(4, 126)
    for row, selected in enumerate(bins):
        mask_a[row, torch.as_tensor(selected)] = 1
        mask_b[row, torch.as_tensor(selected)] = 1
    require(torch.equal(mask_a, mask_b), "Rebuilding the mask did not reproduce it.")
    require(float(mask_a[:, 0].sum()) == 0.0, "DC column of the mask is not zero.")
    require(int(mask_a.sum().item()) == 125, "Mask does not retain 125 positive bins.")
    return {
        "regions": [
            {
                "region_id": record["region_id"],
                "n_bins": record["n_bins"],
                "first_bin_index": record["first_bin_index"],
                "last_bin_index": record["last_bin_index"],
                "first_bin_cycles_per_sample": record["first_bin_cycles_per_sample"],
                "last_bin_cycles_per_sample": record["last_bin_cycles_per_sample"],
                "interval_high_inclusive_cycles_per_sample": record["interval_high_inclusive_cycles_per_sample"],
            }
            for record in records
        ]
    }


def check_signal(bundle: dict) -> dict:
    idx = bundle["parts"]["train"][0][:8]
    epochs, scale = materialize(idx)
    require(scale == 1.0, "materialize returned a shared scale.")
    require(tuple(epochs.shape) == (8, 250, 105), f"probe shape is {tuple(epochs.shape)}.")
    require(bool(torch.isfinite(epochs).all()), "z-scored probe epochs contain a non-finite value.")
    model = _cpu_model(bundle)
    require(torch.equal(model.window, torch.ones(250)), "E2 window is not rectangular.")
    channel_time = epochs.transpose(1, 2).float()
    spectrum = torch.fft.rfft(channel_time, dim=-1)
    restored = torch.fft.irfft(spectrum, n=250, dim=-1)
    roundtrip = float((restored - channel_time).abs().max())
    spectrum_no_dc = spectrum.clone()
    spectrum_no_dc[..., 0] = 0
    without_dc = torch.fft.irfft(spectrum_no_dc, n=250, dim=-1)
    regions = model.decompose(epochs)
    require(tuple(regions.shape) == (8, 4, 105, 250), f"region tensor shape is {tuple(regions.shape)}.")
    require(bool(torch.isfinite(regions).all()), "region time series contain a non-finite value.")
    summed = regions.sum(dim=1)
    split_error = float((summed - without_dc).abs().max())
    require(roundtrip < 1e-4, f"FFT round trip error is {roundtrip}.")
    require(split_error < 1e-4, f"Sum of regions differs from the DC-removed signal by {split_error}.")
    constant = torch.ones(2, 250, 105)
    constant_regions = model.decompose(constant)
    constant_error = float(constant_regions.abs().max())
    require(constant_error < 1e-5, f"A constant epoch leaked into the regions at amplitude {constant_error}.")
    tone = _tone_assignment()
    return {
        "probe_shape": [8, 250, 105],
        "window": "rectangular",
        "fft_roundtrip_max_abs": roundtrip,
        "region_sum_versus_dc_removed_max_abs": split_error,
        "constant_epoch_max_abs_in_regions": constant_error,
        "tone_assignment": tone,
    }


def _tone_assignment() -> dict:
    time = np.arange(N_TIMES, dtype=np.float64)
    expected = {1: 0, 31: 0, 32: 1, 62: 1, 63: 2, 93: 2, 94: 3, 125: 3}
    rectangular = {}
    for bin_index, region in expected.items():
        wave = np.cos(2.0 * np.pi * bin_index * time / N_TIMES).astype(np.float64)
        spectrum = np.fft.rfft(wave)
        require(int(np.argmax(np.abs(spectrum))) == bin_index, f"rectangular tone {bin_index} did not peak at its own bin.")
        energy = np.abs(spectrum) ** 2
        positive = float(energy[1:].sum())
        selected = region_bin_indices()[region]
        kept = float(energy[selected].sum())
        require(positive > 0 and kept / positive > 1.0 - 1e-8, f"rectangular tone {bin_index} leaked outside its region.")
        rectangular[str(bin_index)] = {"region": region, "fraction_of_positive_energy": kept / positive}
    hann = torch.hann_window(N_TIMES, periodic=False).numpy()
    low_tone = np.cos(2.0 * np.pi * 1 * time / N_TIMES)
    hann_spectrum = np.abs(np.fft.rfft(low_tone * hann))
    hann_peak = int(np.argmax(hann_spectrum))
    require(
        hann_peak == 0,
        f"The Hann rejection was based on bin 1 peaking at DC, but the peak is now bin {hann_peak}.",
    )
    return {
        "rectangular_on_grid_tones_stay_in_one_region": True,
        "checked_bins": rectangular,
        "hann_window_rejected": {
            "reason": "A cosine at 1 cycle per epoch, multiplied by a symmetric Hann window, has its largest coefficient on the excluded DC bin.",
            "bin_1_peak_index": hann_peak,
            "bin_1_dc_magnitude": float(hann_spectrum[0]),
            "bin_1_own_bin_magnitude": float(hann_spectrum[1]),
        },
    }


def _cpu_model(bundle: dict) -> FixedNormalizedFrequencyModel:
    return FixedNormalizedFrequencyModel(
        n_channels=105,
        n_times=250,
        n_classes=629,
        prototypes=torch.from_numpy(bundle["prototypes"]),
        d_model=128,
        n_heads=4,
        n_layers=3,
        dropout=0.15,
        temperature=0.1,
    )


def _e1_model(bundle: dict) -> BroadbandEEGTransformer:
    return BroadbandEEGTransformer(
        n_channels=105,
        n_times=250,
        n_classes=629,
        prototypes=torch.from_numpy(bundle["prototypes"]),
        d_model=128,
        n_heads=4,
        n_layers=3,
        dropout=0.15,
        temperature=0.1,
    )


def _mapped_key(e1_key: str) -> str:
    if e1_key.startswith("stem."):
        return "encoder." + e1_key
    if e1_key == "pos":
        return "encoder.pos"
    if e1_key.startswith("encoder."):
        return "encoder." + e1_key
    if e1_key.startswith(("norm.", "bypass.", "emb.")):
        return "encoder." + e1_key
    if e1_key == "prototypes":
        return e1_key
    raise KeyError(e1_key)


def check_model(bundle: dict) -> dict:
    torch.manual_seed(42)
    e1 = _e1_model(bundle)
    torch.manual_seed(42)
    e2 = _cpu_model(bundle)
    e1_state = e1.state_dict()
    e2_state = e2.state_dict()
    for key, value in e1_state.items():
        mapped = _mapped_key(key)
        require(mapped in e2_state, f"E2 is missing the E1 parameter {key} -> {mapped}.")
        require(tuple(value.shape) == tuple(e2_state[mapped].shape), f"Shape mismatch for {key}.")
        require(torch.equal(value, e2_state[mapped]), f"Seed-42 initial value mismatch for {key}.")
    fuse = sum(parameter.numel() for name, parameter in e2.named_parameters() if name.startswith("fuse."))
    trainable = sum(parameter.numel() for parameter in e2.parameters() if parameter.requires_grad)
    require(fuse == 65664, f"fusion parameter count is {fuse}.")
    require(trainable - fuse == EXPECTED["e1_trainable"], f"shared trunk has {trainable - fuse} parameters.")
    require(trainable == EXPECTED["e1_trainable"] + fuse, "trainable total does not equal the trunk plus fusion.")
    require(e2.encoder.n_tokens == 31, f"token count is {e2.encoder.n_tokens}.")
    require(not e2.prototypes.requires_grad, "prototypes are trainable.")
    e2.eval()
    probe = torch.randn(4, 250, 105)
    logits, embedding = e2(probe)
    require(tuple(logits.shape) == (4, 629), f"logit shape is {tuple(logits.shape)}.")
    require(tuple(embedding.shape) == (4, 300), f"embedding shape is {tuple(embedding.shape)}.")
    require(bool(torch.isfinite(logits).all() and torch.isfinite(embedding).all()), "forward outputs are not finite.")
    norms = embedding.norm(dim=-1)
    require(float((norms - 1).abs().max()) < 1e-5, "embeddings are not L2-normalized.")
    collapse = embedding_collapse(embedding.detach().numpy())
    return {
        "e1_trainable": EXPECTED["e1_trainable"],
        "fusion_trainable": fuse,
        "e2_trainable": trainable,
        "tokens_per_region": e2.encoder.n_tokens,
        "region_input_shape": [4, 105, 250],
        "region_hidden_shape": [4, 128],
        "fused_hidden_shape": [4, 128],
        "logit_shape": [4, 629],
        "weights_match_e1_under_seed_42": True,
        "probe_collapse": collapse,
    }


def check_gradients_and_reproducibility(bundle: dict) -> dict:
    epochs, _ = materialize(bundle["parts"]["train"][0][:16])
    targets = torch.from_numpy(np.asarray(bundle["parts"]["train"][1][:16], dtype=np.int64))
    weight = torch.tensor(bundle["class_weight"], dtype=torch.float32)

    def one_loss() -> tuple[float, torch.Tensor]:
        torch.manual_seed(42)
        np.random.seed(42)
        model = _cpu_model(bundle)
        model.train()
        batch = augment(epochs.clone())
        logits, embedding = model(batch)
        loss, _, _, _ = batch_loss(logits, embedding, targets, weight, 0.1, 1.0, 0.1)
        return float(loss.detach()), model.encoder.emb.weight.detach().clone()

    first_loss, first_weight = one_loss()
    second_loss, second_weight = one_loss()
    require(torch.equal(first_weight, second_weight), "Two seeded initialisations produced different embedding weights.")
    require(first_loss == second_loss, f"Two seeded forwards produced losses {first_loss} and {second_loss}.")
    require(np.isfinite(first_loss), "smoke-test loss is not finite.")

    torch.manual_seed(42)
    model = _cpu_model(bundle)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    losses = []
    for _step in range(2):
        optimizer.zero_grad(set_to_none=True)
        logits, embedding = model(augment(epochs.clone()))
        loss, _, _, _ = batch_loss(logits, embedding, targets, weight, 0.1, 1.0, 0.1)
        require(bool(torch.isfinite(loss)), "smoke-test step produced a non-finite loss.")
        loss.backward()
        for name, parameter in model.named_parameters():
            require(parameter.grad is not None, f"{name} received no gradient.")
            require(bool(torch.isfinite(parameter.grad).all()), f"{name} has a non-finite gradient.")
        for name in ("fuse.weight", "encoder.emb.weight", "encoder.stem.temporal.weight", "encoder.pos"):
            value = dict(model.named_parameters())[name].grad
            require(float(value.abs().sum()) > 0.0, f"{name} gradient is zero.")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return {"seeded_forward_loss": first_loss, "smoke_losses": losses, "smoke_batch": 16, "smoke_device": "cpu"}


def check_cuda_probe(bundle: dict, config: dict) -> dict:
    if not torch.cuda.is_available():
        return {"available": False, "trained_allowed": False, "reason": "CUDA is not available. The reference E1 run used CUDA."}
    configure_runtime(7)
    model = _cpu_model(bundle).to("cuda")
    model.train()
    count = int(config["batch_size"])
    epochs, _ = materialize(bundle["parts"]["train"][0][:count])
    targets = torch.from_numpy(np.asarray(bundle["parts"]["train"][1][:count], dtype=np.int64)).to("cuda")
    weight = torch.tensor(bundle["class_weight"], dtype=torch.float32, device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    batch = augment(epochs.to("cuda"))
    with torch.autocast(device_type="cuda", enabled=True):
        logits, embedding = model(batch)
    loss, _, _, _ = batch_loss(logits, embedding, targets, weight, 0.1, 1.0, 0.1)
    require(bool(torch.isfinite(loss)), "CUDA probe loss is not finite.")
    loss.backward()
    require(bool(torch.isfinite(model.fuse.weight.grad).all()), "CUDA fusion gradient is not finite.")
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    eval_count = min(int(config["eval_batch_size"]), count)
    with torch.autocast(device_type="cuda", enabled=True):
        eval_logits, eval_embedding = model(epochs[:eval_count].to("cuda"))
    require(bool(torch.isfinite(eval_logits).all() and torch.isfinite(eval_embedding).all()), "CUDA eval probe is not finite.")
    name = torch.cuda.get_device_name(0)
    del model, optimizer, loss, logits, embedding, eval_logits, eval_embedding, batch
    torch.cuda.empty_cache()
    return {
        "available": True,
        "trained_allowed": True,
        "device_name": name,
        "train_probe_batch": count,
        "eval_probe_batch": eval_count,
    }


def run_checks() -> dict:
    checks = []

    def run(name: str, function) -> dict:
        payload = function()
        checks.append({"name": name, "passed": True, "detail": payload})
        print(f"PASS {name}", flush=True)
        return payload

    language = run("language", check_language)
    partition = run("partition", check_partition)
    hashes = run("reference_hashes", reference_hashes)
    bundle = run("split_vocabulary_cache", load_verified_data)
    # load_verified_data returns a large object. Replace the stored detail with a summary.
    checks[-1]["detail"] = {
        "rows": {part: int(len(bundle["parts"][part][1])) for part in ("train", "validation", "test")},
        "vocabulary": len(bundle["vocabulary"]),
        "cache": bundle["cache_meta"],
        "platform": bundle["platform"],
    }
    signal = run("signal", lambda: check_signal(bundle))
    model = run("model", lambda: check_model(bundle))
    smoke = run("gradients_and_reproducibility", lambda: check_gradients_and_reproducibility(bundle))
    config = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    cuda = run("cuda_probe", lambda: check_cuda_probe(bundle, config))
    versions = {
        "python": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
    }
    report = {
        "passed": True,
        "cuda_training_allowed": bool(cuda.get("trained_allowed")),
        "checks": checks,
        "versions": versions,
        "language": language,
        "partition": partition,
        "reference_hashes": hashes,
        "signal": signal,
        "model": model,
        "smoke": smoke,
        "cuda": cuda,
    }
    return report


def write_report(report: dict) -> None:
    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# E2 pre-training validation",
        "",
        "All checks below ran before the full training run. A failed check stops the experiment.",
        "",
        f"Overall result: **{'passed' if report.get('passed') else 'failed'}**.",
        "",
        "## Checks",
        "",
    ]
    for item in report.get("checks", []):
        lines.append(f"- {item['name']}: {'passed' if item['passed'] else 'FAILED'}")
    if report.get("error"):
        lines.extend(["", "## Failure", "", "```", report["error"], "```"])
    model = report.get("model") or {}
    if model:
        lines.extend(
            [
                "",
                "## Model",
                "",
                f"- Shared trunk parameters: {model.get('e1_trainable')}",
                f"- Fusion parameters: {model.get('fusion_trainable')}",
                f"- E2 trainable parameters: {model.get('e2_trainable')}",
                f"- Tokens per region: {model.get('tokens_per_region')}",
                "- Seed 42 reproduces the E1 trunk and embedding initialisation. The fusion layer is the additional block.",
            ]
        )
    signal = report.get("signal") or {}
    if signal:
        lines.extend(
            [
                "",
                "## Signal",
                "",
                f"- FFT round-trip maximum absolute error: {signal.get('fft_roundtrip_max_abs')}",
                f"- Sum of four regions versus the DC-removed windowed signal, maximum absolute error: {signal.get('region_sum_versus_dc_removed_max_abs')}",
            ]
        )
    versions = report.get("versions") or {}
    if versions:
        lines.extend(["", "## Software", ""])
        for key, value in versions.items():
            lines.append(f"- {key}: {value}")
    path = REPORT_DIR / "e2_validation_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    try:
        report = run_checks()
    except Exception as exc:
        report = {"passed": False, "cuda_training_allowed": False, "checks": [], "error": traceback.format_exc()}
        write_report(report)
        print("FAIL", exc, flush=True)
        raise SystemExit(1) from exc
    write_report(report)
    if not report["cuda_training_allowed"]:
        print("STOP before training: CUDA probe did not pass.", flush=True)
        raise SystemExit(2)
    print("pre-training validation passed", flush=True)


if __name__ == "__main__":
    main()
