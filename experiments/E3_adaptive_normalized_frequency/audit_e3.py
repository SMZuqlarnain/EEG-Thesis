"""Pre-training audit for E3. Exits nonzero when a check fails.

Training runs this file first and does not train after a failure.
The audit uses training rows and synthetic signals. It does not score
the test participants.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
E2_DIR = OUT.parent / "E2_fixed_normalized_frequency"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(E2_DIR))
sys.path.insert(0, str(OUT))

from data_bundle import EXPECTED, configure_runtime, load_verified_data, require  # noqa: E402
from e2.pipeline import cycles_per_sample_split  # noqa: E402
from frequency_partition import (  # noqa: E402
    N_TIMES,
    partition_records,
    region_bin_indices,
    region_mask_tensor,
)
from metrics import embedding_collapse  # noqa: E402
from model_e3 import AdaptiveNormalizedFrequencyModel, parameter_groups  # noqa: E402
from models.broadband import BroadbandEEGTransformer  # noqa: E402
from models.data import materialize  # noqa: E402
from objective import augment, batch_loss  # noqa: E402
from preprocessing import region_bin_indices as e2_region_bin_indices  # noqa: E402
from preprocessing import region_mask_tensor as e2_region_mask_tensor  # noqa: E402

REPORT_DIR = ROOT / "reports" / "E3_adaptive_normalized_frequency"
RESULT_JSON = OUT / "results" / "preflight_audit.json"

INTEGRITY_FILES = [
    "data/zuco_eeg_dataset.h5",
    "data/word_semantic_vectors.npz",
    "results/vocabulary.json",
    "results/subject_split.json",
    "results/E1_broadband_20261207_110759.json",
    "checkpoints/E1_broadband_20261207_110759.pt",
    "models/broadband.py",
    "models/data.py",
    "models/metrics.py",
    "scripts/04_train_baseline.py",
    "experiments/E1_checkpoint_selection_comparison/train_compare.py",
    "experiments/E1_checkpoint_selection_comparison/experiment_config.json",
    "experiments/E1_checkpoint_selection_comparison/test_comparison.json",
    "experiments/E1_checkpoint_selection_comparison/validation_comparison.json",
    "experiments/E1_checkpoint_selection_comparison/prediction_diagnostics.json",
    "experiments/E1_checkpoint_selection_comparison/training_history.csv",
    "experiments/E1_checkpoint_selection_comparison/best_mrr_checkpoint.pt",
    "experiments/E1_checkpoint_selection_comparison/best_gap_checkpoint.pt",
    "experiments/E1_checkpoint_selection_comparison/E1_checkpoint_selection_report.md",
    "experiments/E2_fixed_normalized_frequency/model.py",
    "experiments/E2_fixed_normalized_frequency/train.py",
    "experiments/E2_fixed_normalized_frequency/evaluate.py",
    "experiments/E2_fixed_normalized_frequency/preprocessing.py",
    "experiments/E2_fixed_normalized_frequency/objective.py",
    "experiments/E2_fixed_normalized_frequency/metrics.py",
    "experiments/E2_fixed_normalized_frequency/data_bundle.py",
    "experiments/E2_fixed_normalized_frequency/validate_pretrain.py",
    "experiments/E2_fixed_normalized_frequency/config.json",
    "experiments/E2_fixed_normalized_frequency/frequency_partition.json",
    "experiments/E2_fixed_normalized_frequency/README.md",
    "experiments/E2_fixed_normalized_frequency/checkpoints/best_validation_mrr.pt",
    "experiments/E2_fixed_normalized_frequency/checkpoints/best_validation_gap.pt",
    "experiments/E2_fixed_normalized_frequency/results/test_metrics.json",
    "experiments/E2_fixed_normalized_frequency/results/validation_metrics.json",
    "experiments/E2_fixed_normalized_frequency/results/pretrain_validation.json",
    "experiments/E2_fixed_normalized_frequency/logs/training_history.csv",
    "experiments/E2_fixed_normalized_frequency/run_manifest.json",
    "e2/pipeline.py",
    "results/E2_frequency_metadata.json",
]

FORBIDDEN = re.compile(
    r"(?i)(\bhertz\b|\bhz\b|\btheta\b|\balpha\b|\bbeta\b|\bgamma\b|\bdelta\b|\b500\b|sampling_rate|line noise|butterworth)"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def integrity_record(stage: str) -> dict:
    hashes = {}
    missing = []
    for relative in INTEGRITY_FILES:
        path = ROOT / relative
        if not path.exists():
            missing.append(relative)
            continue
        hashes[relative.replace("\\", "/")] = sha256(path)
    require(not missing, "Missing integrity files: " + ", ".join(missing))
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "stage": stage,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_head": git.stdout.strip() if git.returncode == 0 else None,
        "git_error": None if git.returncode == 0 else (git.stderr or git.stdout).strip(),
        "hashes": hashes,
    }


def check_language() -> dict:
    offenders = []
    for path in sorted(OUT.glob("*.py")):
        if path.name == "audit_e3.py":
            continue
        text = path.read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), start=1):
            if FORBIDDEN.search(line):
                offenders.append(f"{path.name}:{number}:{line.strip()}")
    require(not offenders, "Forbidden frequency language in implementation: " + " | ".join(offenders))
    config = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    require(FORBIDDEN.search(json.dumps(config)) is None, "Forbidden frequency language in config.json.")
    return {"python_files_scanned": len(list(OUT.glob("*.py"))) - 1, "offenders": []}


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
    e2_bins = e2_region_bin_indices()
    require(len(bins) == len(e2_bins), "E3 and E2 region counts differ.")
    for index, (left, right) in enumerate(zip(bins, e2_bins)):
        require(np.array_equal(left, right), f"Region {index} bins differ from E2.")
    assigned = np.concatenate(bins)
    require(np.array_equal(np.sort(assigned), np.arange(1, 126)), "Positive FFT bins are not covered once.")
    require(len(set(assigned.tolist())) == assigned.size, "A bin is assigned more than once.")
    require([int(item.size) for item in bins] == [31, 31, 31, 32], "Region widths are not 31, 31, 31, 32.")
    require(int(bins[0][0]) == 1 and int(bins[0][-1]) == 31, "R0 is not bins 1-31.")
    require(int(bins[1][0]) == 32 and int(bins[1][-1]) == 62, "R1 is not bins 32-62.")
    require(int(bins[2][0]) == 63 and int(bins[2][-1]) == 93, "R2 is not bins 63-93.")
    require(int(bins[3][0]) == 94 and int(bins[3][-1]) == 125, "R3 is not bins 94-125.")
    require(0 not in set(assigned.tolist()), "DC bin is included.")
    require(125 in set(bins[3].tolist()), "Nyquist bin is not in R3.")
    mask = region_mask_tensor()
    e2_mask = e2_region_mask_tensor()
    require(torch.equal(mask, e2_mask), "E3 region mask differs from E2.")
    require(float(mask[:, 0].sum()) == 0.0, "DC column of the mask is not zero.")
    require(int(mask.sum().item()) == 125, "Mask does not retain 125 positive bins.")
    require(float(mask[3, 125]) == 1.0, "Nyquist bin is not selected in R3.")
    saved_path = OUT / "frequency_partition.json"
    payload = {
        "description": "Fixed four-region partition copied from E2. These regions are not physiological EEG bands.",
        "source": "frequency_partition.py, checked against experiments/E2_fixed_normalized_frequency/preprocessing.py",
        "n_times": 250,
        "regions": records,
    }
    saved_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    require(FORBIDDEN.search(saved_path.read_text(encoding="utf-8")) is None, "Forbidden frequency language in frequency_partition.json.")
    return {
        "regions": [
            {
                "region_id": record["region_id"],
                "n_bins": record["n_bins"],
                "first_bin_index": record["first_bin_index"],
                "last_bin_index": record["last_bin_index"],
            }
            for record in records
        ],
        "matches_e2": True,
        "dc_excluded": True,
        "nyquist_in_r3": True,
    }


def _cpu_model(bundle: dict) -> AdaptiveNormalizedFrequencyModel:
    return AdaptiveNormalizedFrequencyModel(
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


def check_signal(bundle: dict) -> dict:
    idx = bundle["parts"]["train"][0][:8]
    epochs, scale = materialize(idx)
    require(scale == 1.0, "materialize returned a shared scale.")
    require(tuple(epochs.shape) == (8, 250, 105), f"probe shape is {tuple(epochs.shape)}.")
    require(bool(torch.isfinite(epochs).all()), "z-scored probe epochs contain a non-finite value.")
    model = _cpu_model(bundle)
    require(torch.equal(model.window, torch.ones(250)), "Window is not rectangular.")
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
        rectangular[str(bin_index)] = {"region": int(region), "fraction_of_positive_energy": kept / positive}
    hann = torch.hann_window(N_TIMES, periodic=False).numpy()
    low_tone = np.cos(2.0 * np.pi * 1 * time / N_TIMES)
    hann_spectrum = np.abs(np.fft.rfft(low_tone * hann))
    hann_peak = int(np.argmax(hann_spectrum))
    require(hann_peak == 0, f"The window rejection check expected the peak on the DC bin, but the peak is bin {hann_peak}.")
    return {
        "rectangular_on_grid_tones_stay_in_one_region": True,
        "checked_bins": rectangular,
        "rejected_tapered_window": {
            "reason": "A cosine at 1 cycle per epoch, multiplied by a symmetric tapered cosine window, has its largest coefficient on the excluded DC bin.",
            "peak_index": hann_peak,
        },
    }


def check_model(bundle: dict) -> dict:
    torch.manual_seed(42)
    e1 = _e1_model(bundle)
    torch.manual_seed(42)
    e3 = _cpu_model(bundle)
    e1_state = e1.state_dict()
    e3_state = e3.state_dict()
    for key, value in e1_state.items():
        mapped = _mapped_key(key)
        require(mapped in e3_state, f"E3 is missing the E1 parameter {key} -> {mapped}.")
        require(tuple(value.shape) == tuple(e3_state[mapped].shape), f"Shape mismatch for {key}.")
        require(torch.equal(value, e3_state[mapped]), f"Seed-42 initial value mismatch for {key}.")
    groups = parameter_groups(e3)
    require(groups["regional_encoder"] + groups["projection"] == EXPECTED["e1_trainable"], "Shared trunk parameter count differs from E1.")
    require(groups["gating"] == 4 * 512 + 4, f"Gate parameter count is {groups['gating']}.")
    require(groups["total"] == EXPECTED["e1_trainable"] + groups["gating"], "Total parameter count is inconsistent.")
    require(e3.encoder.n_tokens == 31, f"token count is {e3.encoder.n_tokens}.")
    require(not e3.prototypes.requires_grad, "prototypes are trainable.")
    prototype_error = float((e3.prototypes.cpu() - torch.from_numpy(bundle["prototypes"])).abs().max())
    require(prototype_error < 1e-6, f"Prototype matrix differs from the prepared matrix by {prototype_error}.")
    encoder_modules = [module for name, module in e3.named_modules() if name == "encoder"]
    require(len(encoder_modules) == 1, "E3 does not have exactly one shared encoder.")
    e3.eval()
    probe = torch.randn(4, 250, 105)
    logits, embedding, weights = e3(probe, return_weights=True)
    require(tuple(logits.shape) == (4, 629), f"logit shape is {tuple(logits.shape)}.")
    require(tuple(embedding.shape) == (4, 300), f"embedding shape is {tuple(embedding.shape)}.")
    require(tuple(weights.shape) == (4, 4), f"weight shape is {tuple(weights.shape)}.")
    require(bool(torch.isfinite(logits).all() and torch.isfinite(embedding).all() and torch.isfinite(weights).all()), "forward outputs are not finite.")
    norms = embedding.norm(dim=-1)
    require(float((norms - 1).abs().max()) < 1e-5, "embeddings are not L2-normalized.")
    weight_sum_error = float((weights.sum(dim=-1) - 1).abs().max())
    require(weight_sum_error < 1e-5, f"region weights do not sum to one: {weight_sum_error}.")
    require(bool((weights > 0).all()), "a region weight is not positive.")
    same = probe[:1].repeat(3, 1, 1)
    same_weights = e3(same, return_weights=True)[2]
    require(float((same_weights - same_weights[:1]).abs().max()) < 1e-6, "Identical trials did not receive identical region weights.")
    two = e3(probe[:2], return_weights=True)[2]
    require(float((two[0] - two[1]).abs().max()) > 1e-6, "Two different inputs received the same region weights at initialisation.")
    regions = e3.decompose(probe[:2])
    base, _base_weights = _embed_regions(e3, regions)
    region_changes = []
    for index in range(4):
        altered = regions.clone()
        altered[:, index] = altered[:, index] + 1.0
        changed, _weights = _embed_regions(e3, altered)
        delta = float((changed - base).abs().max())
        require(delta > 1e-6, f"Region {index} does not change the embedding.")
        region_changes.append(delta)
    collapse = embedding_collapse(embedding.detach().numpy())
    return {
        "e1_trainable": EXPECTED["e1_trainable"],
        "e2_trainable": EXPECTED["e1_trainable"] + 65664,
        "regional_encoder": groups["regional_encoder"],
        "projection": groups["projection"],
        "gating": groups["gating"],
        "e3_trainable": groups["total"],
        "parameter_difference_versus_e1": groups["total"] - EXPECTED["e1_trainable"],
        "parameter_difference_versus_e2": groups["total"] - (EXPECTED["e1_trainable"] + 65664),
        "tokens_per_region": e3.encoder.n_tokens,
        "weights_match_e1_under_seed_42": True,
        "shared_encoder_module_count": 1,
        "region_perturbation_max_abs": region_changes,
        "probe_collapse": collapse,
    }


def _embed_regions(model, regions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    states = model.regional_states(regions)
    fused, weights = model.gate(states)
    embedding = torch.nn.functional.normalize(model.encoder.emb(fused), dim=-1)
    return embedding, weights


def check_gradients_and_reproducibility(bundle: dict) -> dict:
    epochs, _ = materialize(bundle["parts"]["train"][0][:16])
    targets = torch.from_numpy(np.asarray(bundle["parts"]["train"][1][:16], dtype=np.int64))
    weight = torch.tensor(bundle["class_weight"], dtype=torch.float32)
    paired = torch.utils.data.TensorDataset(epochs, targets)
    order = torch.randperm(len(paired), generator=torch.Generator().manual_seed(42))
    for position in order[:8].tolist():
        row_x, row_y = paired[position]
        require(torch.equal(row_x, epochs[position]), "shuffled dataset split an EEG row from its index.")
        require(int(row_y) == int(targets[position]), "shuffled dataset split a label from its EEG row.")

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
        named = dict(model.named_parameters())
        for name in ("gate.score.weight", "encoder.emb.weight", "encoder.stem.temporal.weight", "encoder.pos"):
            require(float(named[name].grad.abs().sum()) > 0.0, f"{name} gradient is zero.")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))

    torch.manual_seed(0)
    model = _cpu_model(bundle)
    model.train()
    region_input = model.decompose(epochs[:4]).detach().requires_grad_(True)
    states = model.regional_states(region_input)
    fused, gate_weights = model.gate(states)
    embedding = torch.nn.functional.normalize(model.encoder.emb(fused), dim=-1)
    embedding.sum().backward()
    require(region_input.grad is not None, "region input received no gradient.")
    region_grad = region_input.grad.detach().abs().sum(dim=(0, 2, 3))
    require(bool(torch.isfinite(region_input.grad).all()), "region gradient is not finite.")
    for index in range(4):
        require(float(region_grad[index]) > 0.0, f"region {index} received a zero gradient.")
    require(float((gate_weights.detach().sum(dim=-1) - 1).abs().max()) < 1e-5, "gate weights drifted off the simplex.")
    return {
        "seeded_forward_loss": first_loss,
        "smoke_losses": losses,
        "smoke_batch": 16,
        "smoke_device": "cpu",
        "region_gradient_abs_sum": [float(value) for value in region_grad],
    }


def check_cuda_probe(bundle: dict, config: dict) -> dict:
    if not torch.cuda.is_available():
        return {"available": False, "trained_allowed": False, "reason": "CUDA is not available. The reference runs used CUDA."}
    configure_runtime(7)
    model = _cpu_model(bundle).cuda()
    model.train()
    count = int(config["batch_size"])
    epochs, _ = materialize(bundle["parts"]["train"][0][:count])
    targets = torch.from_numpy(np.asarray(bundle["parts"]["train"][1][:count], dtype=np.int64)).cuda()
    class_weight = torch.tensor(bundle["class_weight"], dtype=torch.float32, device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    batch = augment(epochs.cuda())
    with torch.autocast(device_type="cuda", enabled=True):
        logits, embedding = model(batch)
    loss, _, _, _ = batch_loss(logits, embedding, targets, class_weight, 0.1, 1.0, 0.1)
    require(bool(torch.isfinite(loss)), "CUDA probe loss is not finite.")
    loss.backward()
    require(bool(torch.isfinite(model.gate.score.weight.grad).all()), "CUDA gate gradient is not finite.")
    require(float(model.gate.score.weight.grad.abs().sum()) > 0.0, "CUDA gate gradient is zero.")
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    eval_count = min(int(config["eval_batch_size"]), count)
    with torch.autocast(device_type="cuda", enabled=True):
        eval_logits, eval_embedding, eval_weights = model(epochs[:eval_count].cuda(), return_weights=True)
    require(
        bool(torch.isfinite(eval_logits).all() and torch.isfinite(eval_embedding).all() and torch.isfinite(eval_weights).all()),
        "CUDA eval probe is not finite.",
    )
    # Controlled overfit on training rows only. This checks that the loss can move.
    # It is not used to choose a model.
    overfit_n = 32
    overfit_x = epochs[:overfit_n].cuda()
    overfit_y = targets[:overfit_n]
    model.train()
    overfit_optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)
    overfit_losses = []
    for _step in range(30):
        overfit_optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=True):
            overfit_logits, overfit_embedding = model(overfit_x)
        overfit_loss, _, _, _ = batch_loss(overfit_logits, overfit_embedding, overfit_y, class_weight, 0.1, 1.0, 0.1)
        require(bool(torch.isfinite(overfit_loss)), "overfit loss is not finite.")
        overfit_loss.backward()
        require(bool(torch.isfinite(model.gate.score.weight.grad).all()), "overfit gate gradient is not finite.")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        overfit_optimizer.step()
        overfit_losses.append(float(overfit_loss.detach()))
    require(overfit_losses[-1] < overfit_losses[0], f"overfit loss did not decrease: {overfit_losses[0]} -> {overfit_losses[-1]}.")
    name = torch.cuda.get_device_name(0)
    del model, optimizer, overfit_optimizer, loss, logits, embedding
    torch.cuda.empty_cache()
    return {
        "available": True,
        "trained_allowed": True,
        "device_name": name,
        "train_probe_batch": count,
        "eval_probe_batch": eval_count,
        "overfit_batch": overfit_n,
        "overfit_steps": 30,
        "overfit_loss_first": overfit_losses[0],
        "overfit_loss_last": overfit_losses[-1],
        "overfit_decreased": True,
        "deterministic_cuda": False,
        "determinism_note": "cuDNN benchmark is enabled and deterministic mode is off, matching E1/E2. Bitwise reproducibility is not claimed.",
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
    hashes = run("integrity_before", lambda: integrity_record("before_training"))
    (OUT / "integrity_before.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    bundle = run("split_vocabulary_cache", load_verified_data)
    checks[-1]["detail"] = {
        "rows": {part: int(len(bundle["parts"][part][1])) for part in ("train", "validation", "test")},
        "vocabulary": len(bundle["vocabulary"]),
        "the_index": bundle["vocabulary"].index("the"),
        "cache": bundle["cache_meta"],
        "platform": bundle["platform"],
        "prototype_sha256": hashlib.sha256(np.ascontiguousarray(bundle["prototypes"]).tobytes()).hexdigest(),
        "vocabulary_sha256": hashlib.sha256(json.dumps(bundle["vocabulary"]).encode("utf-8")).hexdigest(),
        "split_sha256": hashlib.sha256(json.dumps(bundle["split"]).encode("utf-8")).hexdigest(),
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
    return {
        "passed": True,
        "cuda_training_allowed": bool(cuda.get("trained_allowed")),
        "test_scored": False,
        "checks": checks,
        "versions": versions,
        "language": language,
        "partition": partition,
        "integrity_before": {"n_files": len(hashes["hashes"]), "git_head": hashes["git_head"]},
        "signal": signal,
        "model": model,
        "smoke": smoke,
        "cuda": cuda,
    }


def write_report(report: dict) -> None:
    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    try:
        report = run_checks()
    except Exception as exc:
        report = {"passed": False, "cuda_training_allowed": False, "test_scored": False, "checks": [], "error": traceback.format_exc()}
        write_report(report)
        print("FAIL", exc, flush=True)
        raise SystemExit(1) from exc
    write_report(report)
    if not report["cuda_training_allowed"]:
        print("STOP before training: CUDA probe did not pass.", flush=True)
        raise SystemExit(2)
    print("preflight audit passed", flush=True)


if __name__ == "__main__":
    main()
