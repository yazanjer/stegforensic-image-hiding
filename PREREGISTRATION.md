# E-II pre-registration (StegForensic), frozen before the first main launch

Version 1, 17 Dec 2026. Items marked
**[pilot]** are fixed by the pilots in §5, on the validation split only, and recorded here with the pilot's
commit before the main runs start. Later changes are listed in §9 with reason and date and are reported in
the paper.

## 1. Questions and targets

Q1. How detectable are the paper-1 hiding networks (TransXFuse, HiNet, DeepMIH-style) to SRNet and ZhuNet
detectors trained from scratch on their stego images?

Q2. Does StegForensic, which is TransXFuse fine-tuned with frequency-domain embedding (learned DCT/DWT
transform, band selector, modulation network) against jointly trained SRNet and ZhuNet adversaries, lower
the detection AUC of freshly trained detectors? What does that cost in stego fidelity and secret recovery?

Q3. Which components matter: embedding domain, band selector, adversary set, L_freq, and initialisation?

The proposal's targets are hypotheses, not expected results:
- SRNet and ZhuNet AUC close to 0.50 (cited state of the art 0.72 and 0.70)
- recovery PSNR under attack of 38 dB or more (cited 34 dB)

The headline security numbers come only from detectors trained after the hiding network is frozen (§4).
The online adversaries' AUC is a monitoring quantity and is never reported as security.

## 2. Data (fixed; the paper-1 pack data-v1, unchanged)

- **Hider training:** the paper-1 COCO train2017 pool (100,000 images, short side at most 384 px), random
  256-px crops. The crop seed is offset by 1000, so crops differ from the paper-1 run.
- **Validation (monitoring):** 512 held-out images in 128 groups, the same as in paper 1.
- **Fidelity and recovery test:**
  - COCO val2017, 1,000 groups of four
  - DIV2K valid, 100 groups
  - channels: PNG and JPEG 90/75/50
  - this is the paper-1 protocol (transxfuse.evaluate), final checkpoint
- **Detector sets** (256 x 256 centre crop, stego saved as 8-bit). Each row is covers / secrets:

  | Set | Covers | Secrets |
  |---|---|---|
  | train | train-pool images [0, 20000) | [50000, 70000) |
  | dval | [20000, 22000) | [70000, 72000) |
  | coco test | COCO val2017 [0, 2000) | [2000, 4000) |
  | div2k test | DIV2K valid (100) | COCO [3900, 4000) |
  | boss test | BOSSbase 1.01 [0, 1000), grey replicated to RGB | COCO [0, 1000) |

  If BOSSbase cannot be downloaded, its rows are reported as unavailable.

## 3. StegForensic recipe (identical for every E-II run unless the row ablates it)

- **Initialisation:** run s starts from the paper-1 e1_txf_n1-s{s} final checkpoint (Zenodo record
  22965118), with N = 1 secret.
- **Model:**
  - TransXFuse hiding and reveal networks, unchanged
  - modulation heads M_d = T_d(out(x)) + Delta_d(x), with Delta_d zero-initialised
  - T_d = learned orthogonal band mixing (exp of a skew matrix, identity at start) over the 8x8 block DCT or
    the one-level Haar DWT
  - band selector: sigmoid logits, initialised at 3.0
  - hybrid: r = a r_DCT + (1 - a) r_DWT, with a learned and initialised at 0.5
- **Objective:**
  - L = L_E1 + lambda_f L_freq + lambda_adv(t) mean_D BCE(D(stego8), cover)
  - L_E1 is the paper-1 TransXFuse objective: l1, LPIPS 0.5, MS-SSIM 0.25, l-inf 0.05, recovery 1, drift 0.1,
    with 8-bit and differentiable-JPEG paths and Q ~ U{50..95}
  - L_freq is the sub-band-weighted coefficient energy normalised by the mean weight. The weights are 4 for
    DCT bands with u+v <= 1, 1 for mid bands, and a ramp from 1 to 4 for u+v >= 8. For the DWT they are
    LL 4, HL/LH 1, HH 4. lambda_f = 30.
  - lambda_adv = 0 for the first 1,000 steps (the detectors warm up), then rises linearly over 2,000 steps
    to **[pilot] lambda_adv**.
- **Adversaries:** SRNet and ZhuNet, re-implemented, trained online by Adamax (lr 1e-3) with one step per
  hider step on (cover, detached 8-bit stego).
- **Optimiser:** AdamW, lr 1e-4, 500-step warm-up, cosine decay to 1e-6, clip 1.0, batch 16 covers, bf16,
  10,000 steps.
- **Reported model:** the final checkpoint, with no selection. The kill rules are those of paper 1.

## 4. Fresh steganalysis (identical for every hider)

- **Detectors:** SRNet and ZhuNet trained from scratch on the 20,000 train pairs.
  - 20,000 steps of 16 pairs, with a joint dihedral transform per pair
  - Adamax lr 1e-3, x0.1 at 75 %
  - final weights, no selection
- **Test:** coco, div2k and boss.
- **Metrics:**
  - AUC with a pair-bootstrap 95 % CI
  - P_E
  - accuracy at logit 0
  - FPR at TPR 0.5, and FNR at FPR 0.05 (the "false-positive" view the proposal asked for from a Siamese
    detector; a Siamese CNN is not trained, see §8)
- **Hiders:** e1_txf_n1 (s0-s2), e1_hinet_n1 (s0-s2), e1_deepmih_n2 (s0) and e1_txf_n2 (s0) as the
  N = 2 reference, e2_sf_full (s0-s2), and every ablation row (s0).
- **Detector seed:** 0. Seed-to-seed variation is carried by the hider seeds.

## 5. Pilots (validation only; run before the main grid)

- P1 (speed and memory): 300 steps of e2_sf_full on the target GPU. This sets micro_batches and the GPU
  type.
- P2 (lambda_adv): e2_pilot_adv{0p01, 0p03, 0p1}, seed 0, 2,000 steps (adversary from step 500, ramp
  500). Rule, from the val history at step 2,000:
  - choose the largest lambda with val stego PSNR >= 33.0 dB and val recovery PSNR (PNG) >= 29.0 dB
    (paper-1 e1_txf_n1-s0 final val: 35.0 / 32.5 dB)
  - if none qualifies, the smallest lambda
  - if two or more qualify, also report the online-AUC ordering
- P3 (detector sanity): gen e1_txf_n1-s0 plus ZhuNet for 4,000 steps. This checks that detection and the
  pipeline work.

## 6. Grid (single GPU type; seeds 0-2 for the full model, seed 0 for ablations)

| Row | Change from the full model |
|---|---|
| e2_sf_full | (none), seeds 0, 1, 2 |
| e2_abl_pixel / dct / dwt | embedding domain |
| e2_abl_nobands | band selector off (mask fixed at 1) |
| e2_abl_advnone / advsrnet / advzhunet | adversary set |
| e2_abl_nofreq | lambda_f = 0 |
| e2_abl_scratch | random initialisation, lr 3e-4, paper-1 warm-up curriculum |

## 7. Statistics

- **Detection:** AUC with a pair-bootstrap 95 % CI for every hider and detector. Differences between hiders
  are judged by bootstrap CIs of the AUC difference on the same cover set.
- **Fidelity and recovery:** paired per-image Wilcoxon tests against e1_txf_n1 on the same COCO groups,
  with Holm correction within each table.
- **Seeds:** mean +/- SD over seeds where there are three.
- Null and negative results are reported.

## 8. Budget and deviations known in advance

- **Training length:** the proposal's ~150k-step adversarial schedule is replaced by 10k fine-tuning steps
  from the paper-1 weights.
- **Training data:** ImageNet is replaced by COCO (as in paper 1).
- **Siamese CNN:** not trained. The false-positive view comes from the two detectors at fixed operating
  points.
- **N:** only N = 1 is studied for StegForensic.

## 9. Changes after freezing

All changes are listed with the evidence that triggered them. None uses test data.

1. **17 Dec 2026, online-detector BatchNorm (code fix, commit b049d3c).** In pilot round 1 the online
   detectors scored cover and stego in separate train-mode passes, so each class had its own batch
   statistics: ZhuNet train loss ~0.005 while the online validation AUC was 0.47-0.71. Fixed: one joint
   cover+stego pass for the detector update, eval-mode (running statistics) for the hider's adversarial
   term. Round-1 pilot weights are superseded and not reported.
2. **17 Dec 2026, P3 replaced the SRNet extra check.** P3 (ZhuNet, 4,000 steps, e1_txf_n1-s0) ran as
   planned. The extra SRNet check added to a pilot job was dropped to fit its time limit.
3. **Infrastructure (no effect on results):** machines verify CUDA at start; the data pack is fetched over several connections; weights are
   archived with their SHA-256.

## 10. Pilot outcomes (validation split only)

- **P1 (speed/memory):** RTX 4090, bf16, micro-batches 2: 1.16 it/s steady state, 18.7 GB peak. A 10k-step
  run takes ~2.4 h plus evaluation.
- **P3 (detector sanity):** ZhuNet trained from scratch on e1_txf_n1-s0 stego (4,000 steps, seed 99):
  test AUC 1.000 on COCO (CI 0.99999-1.0, P_E 0.0005) and 0.9987 on DIV2K (CI 0.9952-1.0, P_E 0.010).
  The proposal's baseline assumption (AUC ~0.70) does not hold under this protocol.
- **P2 (lambda_adv), val at step 2,000 (r/e2_pilot_adv*-s0):**

| lambda_adv | stego PSNR | rec PSNR (PNG) | online AUC SRNet | online AUC ZhuNet | qualifies |
|---|---|---|---|---|---|
| 0.01 | 39.47 | 28.27 | 0.994 | 0.973 | no (rec < 29.0) |
| 0.03 | 39.62 | 27.67 | 0.971 | 0.954 | no (rec < 29.0) |
| 0.1 | 35.45 | 24.56 | 0.999 | 1.000 | no (rec < 29.0) |

  No lambda qualifies, so the rule selects the smallest: **lambda_adv = 0.01**. Before the adversarial term
  starts (val step 500) the three runs give rec 30.9-31.5 dB. The online AUCs fall during the ramp
  (lowest: 0.77 SRNet at 0.03, step 1,500) and recover by step 2,000, i.e. the detectors re-adapt.

