"""Score a CSV with wav_file_name and text using the frozen cosine ridge model."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from alignment_ridge import OUT, RESULTS, predict, with_cosine
from match_features import with_products
from kernel_alignment import OUT as KERNEL_DIR, infer
from temporal_alignment import OUT as TEMPORAL_DIR, infer as infer_temporal, local_features
from temporal_audio import clauses, encode_windows
from event_coverage import OUT as EVENT_DIR, phrase_features
from check_cosine_geometry import FOLDER as GEOMETRY_DIR, similarity
from check_phrase_centering import FOLDER as PHRASE_DIR, encode_parts, local_scores
from check_three_routes import FOLDER as ROUTES_DIR, STAGES, score_batch
from check_preference_location import FOLDER as PREFERENCE_DIR, SYSTEMS, live_location
from experiment import BASE, XACLEBaselineModel, joint_features, load_config
from datasets.xacle_baseline_dataset import get_infdataset

PREFERENCE_HEADS = tuple(name for systems in SYSTEMS.values() for name in systems)
GENERALIZATION_HEADS = ("finelap_source_cv","finelap_mlp_cv","finelap_mlp_full_cv")
AUDIOVERSE_HEADS = ("finelap_audioverse_cv","finelap_audioverse_weight_cv")
FINELAP_HEADS = ("finelap_clip_cv","finelap_cv",*GENERALIZATION_HEADS,*AUDIOVERSE_HEADS)
PE_HEADS = ("pe_cv","coarse_cv",*FINELAP_HEADS)
JOINT_HEADS = ("laion_joint","laion_cv",*PE_HEADS)
ROUTES = tuple(name for systems in STAGES.values() for name in systems) + PREFERENCE_HEADS + ("laion_clip",*JOINT_HEADS)


@torch.inference_mode()
def score_csv(metadata, wav_dir, coordinate_products=False, kernel_head=None, temporal_head=None,
              pe_features=None, frozen_head=None, finelap_features=None, audioverse_features=None,
              audiobox_features=None, compare_heads=(), ordered_features=None):
    metadata, wav_dir = metadata.resolve(), wav_dir.resolve()
    if pe_features is not None:
        pe_features = Path(pe_features).resolve()
    if finelap_features is not None:
        finelap_features = Path(finelap_features).resolve()
    if audioverse_features is not None:
        audioverse_features = Path(audioverse_features).resolve()
    if audiobox_features is not None:
        audiobox_features = Path(audiobox_features).resolve()
    if ordered_features is not None:
        ordered_features = Path(ordered_features).resolve()
    compare_heads = tuple(Path(value).resolve() for value in compare_heads)
    if compare_heads and (frozen_head is None or temporal_head not in JOINT_HEADS):
        raise ValueError("Independent replay requires a primary frozen head and shared joint features")
    if frozen_head is not None:
        frozen_head = Path(frozen_head).resolve()
        if temporal_head not in JOINT_HEADS:
            raise ValueError("A custom frozen head requires a matching joint feature configuration")
    os.chdir(BASE)
    os.environ["HF_HOME"] = str(BASE / "hf_cache")
    cfg = load_config("chkpt/trained_baseline_model/config.json")
    data = get_infdataset(metadata, wav_dir, cfg["max_len"], cfg["m2d_clap"]["sample_rate"])
    if not data.df.wav_file_name.is_unique:
        raise ValueError("Duplicate audio IDs in the prediction file")
    scores = []
    extra_scores = {value.stem: [] for value in compare_heads}
    if len(extra_scores)!=len(compare_heads) or {"wav_file_name","pred_score"}.intersection(extra_scores):
        raise ValueError("Comparison heads need distinct score column names")
    quality = None
    ordered = None
    if temporal_head in PE_HEADS:
        if pe_features is None:
            raise ValueError("Frame scoring requires --pe-features from extract_pe_frames.py")
        with np.load(pe_features) as saved:
            np.testing.assert_array_equal(saved["names"],data.df.wav_file_name)
            np.testing.assert_array_equal(saved["captions"],data.df.text)
            key = "coarse" if temporal_head == "coarse_cv" else "features"
            frame_features = torch.from_numpy(saved[key]).to(cfg["device"])
    if temporal_head in FINELAP_HEADS:
        if finelap_features is None:
            raise ValueError("FineLAP scoring requires --finelap-features")
        with np.load(finelap_features) as saved:
            np.testing.assert_array_equal(saved["names"],data.df.wav_file_name)
            np.testing.assert_array_equal(saved["captions"],data.df.text)
            values = saved["features"]
            assert values.shape == (len(data.df),9) and np.isfinite(values).all()
            if temporal_head == "finelap_clip_cv":
                values = values[:,:3]
            fine = torch.from_numpy(values).to(cfg["device"])
    if temporal_head in ("laion_clip",*JOINT_HEADS):
        from check_laion_srcc import FOLDER as laion_folder, encode_manifest, predict_head
        if temporal_head in AUDIOVERSE_HEADS:
            if audioverse_features is None:
                raise ValueError("AudioVerse scoring requires --audioverse-features")
            with np.load(audioverse_features) as saved:
                np.testing.assert_array_equal(saved["names"],data.df.wav_file_name)
                np.testing.assert_array_equal(saved["captions"],data.df.text)
                encoded = saved["features"]
                assert encoded.shape==(len(data.df),2048) and np.isfinite(encoded).all()
        else:
            encoded = encode_manifest(data.df,wav_dir)
        global_branch = torch.from_numpy(with_products(encoded)).to(cfg["device"])
        if temporal_head == "laion_clip":
            head = torch.load(laion_folder/"laion_clip.pt",map_location=cfg["device"],weights_only=True)
            values = np.concatenate([predict_head(head,[batch]) for batch in global_branch.split(64)])
            assert np.isfinite(values).all()
            return pd.DataFrame({"wav_file_name":data.df.wav_file_name,"pred_score":values})
    model = XACLEBaselineModel(cfg).to(cfg["device"]).eval()
    build_features = with_products if coordinate_products or kernel_head or temporal_head else with_cosine
    if kernel_head or temporal_head:
        folder = EVENT_DIR if temporal_head in ("strong", "coverage") else TEMPORAL_DIR
        if temporal_head == "centered":
            folder = GEOMETRY_DIR
        path = folder / f"{temporal_head}.pt" if temporal_head else KERNEL_DIR / f"{kernel_head}.pt"
        if temporal_head == "phrase_centered":
            path = PHRASE_DIR / "both.pt"
        if temporal_head in ROUTES:
            folder = PREFERENCE_DIR if temporal_head in PREFERENCE_HEADS else ROUTES_DIR
            path = folder / f"{temporal_head}.pt"
            if temporal_head == "laion_joint":
                path = laion_folder / "joint.pt"
            elif temporal_head in AUDIOVERSE_HEADS:
                path = laion_folder.parent / "audioverse" / f"{temporal_head}.pt"
            elif temporal_head in GENERALIZATION_HEADS:
                path = laion_folder.parent / "finelap_generalization" / f"{temporal_head}.pt"
            elif temporal_head in FINELAP_HEADS:
                path = laion_folder.parent / "finelap" / f"{temporal_head}.pt"
            elif temporal_head in JOINT_HEADS:
                path = laion_folder.parent / "external_ablation" / f"{temporal_head}.pt"
        head = torch.load(frozen_head or path, map_location=cfg["device"], weights_only=True)
        comparison = {}
        for value in compare_heads:
            other = torch.load(value,map_location=cfg["device"],weights_only=True)
            other_means = [other[key].cpu().numpy() for key in ("audio_mean","window_mean","text_mean")]
            comparison[value.stem] = (other,other_means,torch.equal(other["attention"],head["attention"]))
        if "quality_recipe" in head or any("quality_recipe" in item[0] for item in comparison.values()):
            from extract_audiobox import load_scores

            if audiobox_features is None:
                raise ValueError("Audiobox scoring requires --audiobox-features")
            quality = load_scores(audiobox_features, data.df, cfg["device"])
        if "ordered_width" in head or any("ordered_width" in item[0] for item in comparison.values()):
            from finelap_ordered_features import read_ordered_scores

            if ordered_features is None:
                raise ValueError("Ordered-frame scoring requires --ordered-features")
            ordered = read_ordered_scores(ordered_features, data.df, cfg["device"])
        if temporal_head == "phrase_centered" or temporal_head in ROUTES:
            means = [head[k].cpu().numpy() for k in ("audio_mean","window_mean","text_mean")]
    else:
        checkpoint = RESULTS / "regularized_alignment/tuned_products.npz" if coordinate_products else OUT / "concat_cosine.npz"
        with np.load(checkpoint) as head:
            coef, offset = head["coef"], head["intercept"]
    batch_size = 8 if temporal_head in (*PREFERENCE_HEADS,*JOINT_HEADS) else 4
    for batch in DataLoader(data, batch_size=batch_size, collate_fn=data.collate_fn):
        wavs = batch["wavs"].to(cfg["device"])
        features = joint_features(model, wavs, batch["captions"]).cpu().numpy()
        x = build_features(features)
        if temporal_head == "direction":
            idx = [i for i, text in enumerate(batch["captions"]) if clauses(text)]
            order = np.zeros((len(x), 2), dtype=np.float32)
            if idx:
                captions = [batch["captions"][i] for i in idx]
                a, c, m = encode_windows(model, wavs[idx], captions)
                order[idx] = local_features(a.cpu().numpy(), features[idx, 768:], c.cpu().numpy(), m.cpu().numpy())[2]
            scores.extend(infer_temporal(head, torch.from_numpy(x).to(cfg["device"]),
                                         [torch.from_numpy(order).to(cfg["device"])], direction_only=True))
        elif temporal_head == "phrase_centered" or temporal_head in ROUTES:
            captions = batch["captions"]
            parts = encode_parts(model,captions)
            window = torch.nn.functional.normalize(model.encoder.encode_audio(wavs.reshape(len(x)*4,-1)).float())
            window = window.reshape(len(x),4,-1).cpu().numpy()
            global_features = torch.from_numpy(x).to(cfg["device"])
            if temporal_head in ROUTES:
                extra = ([live_location(temporal_head,head,model,wavs,captions,parts)]
                         if temporal_head in (*SYSTEMS["location"],*JOINT_HEADS) else [])
                if temporal_head in JOINT_HEADS:
                    extra.append(global_branch[len(scores):len(scores)+len(x)])
                if temporal_head in PE_HEADS:
                    extra.append(frame_features[len(scores):len(scores)+len(x)])
                if temporal_head in FINELAP_HEADS:
                    extra.append(fine[len(scores):len(scores)+len(x)])
                quality_batch = quality[len(scores):len(scores)+len(x)] if quality is not None else None
                ordered_batch = ordered[len(scores):len(scores)+len(x)] if ordered is not None else None
                scores.extend(score_batch(temporal_head, head, model, captions, global_features,
                                          window, parts, means, extra, quality=quality_batch, ordered=ordered_batch))
                for name,(other,other_means,share_location) in comparison.items():
                    other_features=extra
                    if not share_location:
                        location=live_location(temporal_head,other,model,wavs,captions,parts)
                        other_features=[location,*extra[1:]]
                    extra_scores[name].extend(score_batch(
                        temporal_head,other,model,captions,global_features,window,parts,other_means,
                        other_features,quality=quality_batch,ordered=ordered_batch))
                continue
            order,events = local_scores(captions,features,window,parts,*means)
            cosine = similarity(global_features,"centered",head["audio_mean"],head["text_mean"],None)
            local = [torch.from_numpy(z).to(cfg["device"]) for z in (order,events)]
            scores.extend(infer_temporal(head,global_features,[*local,cosine]))
        elif temporal_head:
            a, c, m = encode_windows(model, wavs, batch["captions"])
            windows = a.cpu().numpy()
            local = local_features(windows, features[:, 768:], c.cpu().numpy(), m.cpu().numpy())
            if temporal_head in ("strong", "coverage", "centered"):
                events = phrase_features(model, batch["captions"], features[:, :768], windows)
                columns = head["local_coef"][1].numel()
                local = [local[2], events[:, :columns]]
            local = [torch.from_numpy(z).to(cfg["device"]) for z in local]
            global_features = torch.from_numpy(x).to(cfg["device"])
            if temporal_head == "centered":
                local.append(similarity(global_features, "centered", head["audio_mean"], head["text_mean"], head["transform"]))
            scores.extend(infer_temporal(head, global_features, local))
        elif kernel_head:
            scores.extend(infer(head, torch.from_numpy(x).to(cfg["device"])))
        else:
            scores.extend(predict(x, coef, offset))
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite predictions")
    if any(not np.isfinite(values).all() for values in extra_scores.values()):
        raise ValueError("Non-finite comparison predictions")
    return pd.DataFrame({"wav_file_name": data.df.wav_file_name, "pred_score": scores, **extra_scores})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("wav_dir", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--coordinate-products", action="store_true",
                        help="Use the regularized per-coordinate audio/text interaction head")
    group.add_argument("--kernel-head", choices=["kernel", "contrast", "bilinear"],
                       help="Use one of the frozen nonlinear scoring heads")
    group.add_argument("--temporal-head", choices=["bag", "ordered", "direction", "strong", "coverage", "centered","phrase_centered", *ROUTES],
                       help="Include four-window evidence with or without event order")
    parser.add_argument("--pe-features", type=Path, help="PE feature archive for this manifest")
    parser.add_argument("--finelap-features", type=Path, help="FineLAP feature archive for this manifest")
    parser.add_argument("--audioverse-features", type=Path, help="AudioVerse embedding archive for this manifest")
    parser.add_argument("--audiobox-features", type=Path, help="Audiobox feature archive for this manifest")
    parser.add_argument("--ordered-features", type=Path, help="FineLAP ordered-frame feature archive for this manifest")
    parser.add_argument("--frozen-head", type=Path, help="Alternate head trained with the same joint features")
    args = parser.parse_args()
    output = args.output.resolve()
    score_csv(args.metadata, args.wav_dir, args.coordinate_products, args.kernel_head, args.temporal_head,
              args.pe_features, args.frozen_head, args.finelap_features,
              args.audioverse_features, args.audiobox_features, ordered_features=args.ordered_features).to_csv(output, index=False)
