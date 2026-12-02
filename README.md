# XACLE 2027 audio–text alignment

This repository contains the implementation of the three systems submitted by Kai Wang (CQUPT) to the [XACLE Challenge 2027](https://xacle.org/2027/description.html).

| System | Submission ID | System-specific features | Reported development-test SRCC |
| --- | --- | --- | ---: |
| AcGate | Wang_CQUPT_1 | Acoustic production gate | 0.65748 |
| AcGate-R | Wang_CQUPT_2 | Acoustic production gate and natural-caption retrieval | 0.65435 |
| FrameOrd | Wang_CQUPT_3 | Ordered FineLAP frame matching | 0.65690 |

All three systems fit an independent ordinal kernel regression model on the same shared clip, window, and frame representations. Training combines ten listener survival thresholds, RELATE calibration on verified training items, and a pairwise loss weighted by listener agreement. AcGate-R builds two retrieval banks from natural AudioCaps recordings in the official training split.

## Reproduce the development results

Run commands from the repository root unless indicated otherwise. The following procedure uses a CUDA-capable GPU. Full preprocessing downloads several model snapshots and processes 13,500 development clips. Keep the data and generated artifacts local.

### 1. Set up the inputs

- Place the official baseline source in *baseline/* using the [organizers' repository](https://github.com/XACLE-Challenge/XACLE_2027_baselinemodel). The reference revision is *ac0bb2997e7deefa0bece9d45b2299aabd6e32b8*. Follow its instructions to acquire the 2025 M2D-CLAP **16×16 patch** checkpoint and place it under *baseline/models/m2d/checkpoints/*. The expected file is *m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025/checkpoint-30.pth* in that directory.
- Get the XACLE development data from the [official task page](https://xacle.org/2027/description.html). Extract it into *baseline/datasets/XACLE_Challenge_2027_development_dataset/* so that *meta_data/* and *wav/* are direct children.
- From the [RELATE repository](https://github.com/sarulab-speech/RELATE), copy *scores/REL.csv*, *scores/IS.csv*, and *scores/OS.csv* into *results/external_ablation/*. The matching scripts retrieve the original RELATE archive directory and the audio ranges needed for verification from RELATE's download server. The resulting manifests and ratings stay local.

### 2. Install the dependencies

The reference scoring environment uses Python 3.11, PyTorch 2.7.1, torchvision 0.22.1, and torchaudio 2.7.1 with CUDA 11.8. Install matching PyTorch wheels first, then install the pinned scoring dependencies.

~~~sh
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
~~~

PE-A-Frame uses a separate environment with the same PyTorch and torchvision wheel versions and *requirements-pe.txt*. In the commands below, replace *PE_PYTHON* with that environment's Python executable. The tested PE environment used Python 3.9. The first asset/setup command writes the baseline configuration and downloads the four external audio encoder snapshots. The M2D-CLAP text encoder may download its tokenizer on first use.

### 3. Prepare features and RELATE supervision

~~~sh
python prepare_submission.py assets
python prepare_submission.py captions train validation test
python prepare_submission.py m2d train validation test
PE_PYTHON extract_pe_frames.py train
PE_PYTHON extract_pe_frames.py validation
PE_PYTHON extract_pe_frames.py test
python extract_finelap.py train
python extract_finelap.py validation
python extract_finelap.py test
python extract_audiobox.py train validation test
python finelap_ordered_features.py test
python read_relate_directory.py
python audit_relate_pairs.py
python verify_relate_candidates.py
~~~

Each command writes its results under *results/*. Feature archives are checked against the corresponding manifest. Run the RELATE commands with network access. Scoring uses the official XACLE waveforms and the auxiliary labels only after verification against those waveforms.

### 4. Fit and evaluate

~~~sh
python reproduce_submission.py train
python reproduce_submission.py evaluate
~~~

The training command fits the three heads in *results/submitted_systems/* with the full-data settings used for submission. The evaluation command writes per-system development-test CSVs and prints SRCC, LCC, Kendall's tau-b, and MSE. The release was checked by refitting all three heads from the project's local development feature caches and evaluating the 3,000 development-test pairs. SRCC was 0.65747, 0.65435, and 0.65690 respectively. Small numeric differences are possible across environments.

### Inference on the official evaluation manifest

Users who have access to the official evaluation data may place its *meta_data/* and *wav/* directories under *XACLE2027_evaluation_dataset/*. Generate the caption manifest features and auxiliary audio features for the evaluation split.

~~~sh
python prepare_submission.py captions evaluation
PE_PYTHON extract_pe_frames.py evaluation
python extract_finelap.py evaluation
python extract_audiobox.py evaluation
python finelap_ordered_features.py evaluation
~~~

Use *predict_alignment.py* as shown below. Replace *HEAD* with the corresponding file from *results/submitted_systems/*. The head filenames are *quality_agreement_acoustic_gate.pt* for AcGate, *quality_dual_retrieval_acoustic_gate.pt* for AcGate-R, and *quality_ordered_frames.pt* for FrameOrd. For FrameOrd, also pass *--ordered-features results/optimization_ordered_frames/evaluation_ordered_features.npz*.

~~~sh
python predict_alignment.py XACLE2027_evaluation_dataset/meta_data/evaluation.csv XACLE2027_evaluation_dataset/wav/evaluation results/evaluation.csv \
  --temporal-head finelap_cv --frozen-head HEAD \
  --pe-features results/external_ablation/pe_evaluation.npz \
  --finelap-features results/finelap/evaluation.npz \
  --audiobox-features results/audiobox/evaluation.npz
~~~

The evaluation output uses the official *wav_file_name,pred_score* column format. Use a distinct output filename for each system.

## License and upstream resources

The project source in this repository is under the [MIT License](LICENSE). The XACLE baseline, datasets, and model snapshots are obtained separately under their authors' terms. The public repository contains code and configuration. Local training data, test data, derived model checkpoints, and submission predictions are generated or acquired through the instructions above.
