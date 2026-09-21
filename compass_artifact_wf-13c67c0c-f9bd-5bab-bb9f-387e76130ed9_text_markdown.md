# Prioritized Paper Topics for a Solo MSc Student Targeting a QS Top-100/200 PhD

## TL;DR
- **Your single best bet is a tightly-scoped remote-sensing methods paper — specifically parameter-efficient adaptation (LoRA/adapters) of a vision foundation model (SAM2 / DINOv2) for a UAV/aerial task — submitted to a FREE-to-publish IEEE hybrid journal (TGRS or GRSL).** It is solo-executable on one RTX 3090 Ti, stays well under 150GB of data, has clear incremental milestones with a guaranteed fallback, and sits in a still-rising 2025-2026 niche rather than a saturated one.
- **A pure "edge deployment benchmark" paper using only Azure vCPUs as edge proxies is the riskiest choice: the embedded-inference subfield explicitly excludes simulation-only work and expects real hardware (Jetson Orin, Raspberry Pi, Coral).** The NVIDIA Jetson Orin Nano Super Developer Kit now costs **$249** (down from $499) and would materially de-risk any edge angle; without it, reframe as a "compression/quantization trade-off study," not an "edge" study.
- **For a PhD application at the QS 100-200 tier, first-authorship plus topical alignment with a specific target lab matters more than venue prestige, and recommendation letters usually outweigh both.** One solid first-author paper in a free IEEE Transactions/Letters, on a topic matching your prospective advisor, beats chasing an unrealistic flagship.

## Key Findings

**Free-to-publish, reputable venues genuinely exist.** IEEE TGRS, GRSL, TIP, TCSVT, and TMM are all *hybrid* journals: you decline open access and pay **$0**. Open access is an optional add-on — the IEEE hybrid-journal OA fee is **$2,645** (open.ieee.org: "For hybrid journals, the article processing charge will be $2,645 USD"), with the per-title 2026 rate listed as **$2,800** for some titles in the IEEE Author Center APC list — but you simply do not select it. GRSL has *voluntary* page charges ($110/page for the first 3 pages) that are not mandatory. To avoid: **IEEE JSTARS** is fully gold OA (GRSS: "Beginning 1 January 2020, JSTARS is a fully open-access journal. The Article Processing Charge (APC) for all manuscripts submitted on or after January 1, 2025, is US $1800"); **IEEE Access** is gold at **$2,160 per article**; and **all IET journals** (IET Image Processing, IET Computer Vision) became fully gold OA (~$2,800 APC) after their Wiley migration. Elsevier's **Pattern Recognition** and **Pattern Recognition Letters** are hybrid — free via the subscription route, with green self-archiving of the accepted manuscript permitted after a 24-month embargo.

**The rising-edge niches with room for a solo contributor:** foundation-model adaptation for remote sensing via PEFT (LoRA/adapters on SAM2/DINOv2); open-vocabulary change detection (OVCD, formally defined only in early 2025); test-time adaptation for aerial imagery; and quantization-robustness studies. **Already crowded / near-saturated:** the "improved-YOLO for small-object detection on VisDrone/DOTA" template (dozens of near-identical 2025 papers, e.g., enhanced-YOLOv11 variants); generic SAR-optical fusion; and training your own earth-observation foundation model (needs far more than one GPU).

**Edge-proxy verdict:** Cloud vCPUs are used as edge proxies only in *systems/orchestration* papers — e.g., IBDASH (arXiv:2301.09278, "DAG-based Task Orchestration for Edge Computing," Jan 2023): "we profiled 7 different AWS EC2 instances and a Macbook Pro for the 4 applications used in our simulation." In device-level inference benchmarking, real hardware is the standard: the survey *Edge AI in Practice* (Cordova-Cardenas et al., Electronics 2025, 14(24), 4877) states its "Exclusion criteria removed... studies based solely on simulation without practical deployment."

## Details

### 1. Free-to-publish venue landscape (named, with turnaround and difficulty)

| Venue | Free route? | Typical turnaround to first decision | Difficulty | Notes |
|---|---|---|---|---|
| IEEE GRSL | Yes (hybrid) | ~3–5 months | Medium | 5-page letter; **ideal for a solo first paper**; voluntary page charges only |
| IEEE TGRS | Yes (hybrid, subscription) | ~4–8 months | High (RS flagship) | Wants substantive RS contribution |
| IEEE TCSVT | Yes (hybrid) | ~4–7 months | Medium-High | Video/vision systems; overlength $125/pg optional |
| IEEE TMM | Yes (hybrid) | ~5–8 months | Medium-High | Keep ≤8 pages to avoid overlength |
| IEEE TIP | Yes (hybrid) | ~6–9 months | High | Core CV/image processing |
| Elsevier Pattern Recognition Letters | Yes (hybrid, green) | ~3–5 months | Medium | Short papers; 24-mo self-archive embargo |
| Elsevier Pattern Recognition | Yes (hybrid, green) | ~6–9 months | High | Full papers |
| IEEE JSTARS | **NO — gold OA $1,800** | ~3–4 months | Medium | Avoid (APC) |
| IEEE Access | **NO — gold OA $2,160** | ~3–6 weeks | Low-Medium | Avoid (APC) |
| IET Image Processing / CV | **NO — gold OA ~$2,800** | ~4–6 months | Medium | Avoid (APC) |
| NeurIPS / KDD Datasets & Benchmarks | Conditionally free (ACM Open covers ~76% of institutions — verify Sejong) | Fixed cycle | High | Best home for a dataset paper if free |

**Venue recommendation:** GRSL's letter format is the single best fit for a solo author's first paper — short, one clear contribution, free, and reputable. Escalate to TGRS or TCSVT only if your result is strong; keep Pattern Recognition Letters as a fast CV-flavored fallback.

### 2. Prioritized paper topics

**Topic 1 (TOP PICK) — Parameter-efficient adaptation of SAM2/DINOv2 for a specific UAV/aerial task.**
Premise: "Token- or frequency-aware LoRA adaptation of SAM2 / DINOv2 for [small-object segmentation or building extraction] in aerial imagery, achieving competitive accuracy while training <1% of parameters." Novelty hook: the RS-PEFT literature is very fresh (Conv-LoRA, ICLR 2024; NAS-LoRA, arXiv:2512.03499; Token-Adaptive LoRA, 2026), so a specific angle tuned to aerial scale heterogeneity is still open. Likely reviewer objection: "incremental over Conv-LoRA / Token-Adaptive LoRA" — counter with a clean ablation and a distinct mechanism. Feasibility: **excellent** — frozen backbone + small adapters fit comfortably in 24GB; datasets under 150GB; no pretraining, so no hidden compute. Lowest dead-end risk of the set.

**Topic 2 (BEST FALLBACK) — Quantization-robustness / compression trade-off study for aerial detectors.**
Premise: "How do INT8/FP16 post-training quantization and structured pruning affect small-object detection accuracy in UAV imagery under image degradations?" Novelty hook: most quantization-robustness work (e.g., arXiv:2508.19600 on YOLO12) uses COCO, not aerial small objects, where quantization hurts most. Reviewer objection: "no real edge hardware" — mitigate by buying the $249 Jetson Orin Nano OR framing purely as an accuracy/compression study on your GPU. Feasibility: **very high, near-guaranteed publishable result**; shares datasets/code with Topic 1.

**Topic 3 — Open-vocabulary change detection (OVCD) study or lightweight method.**
Premise: "A training-free (or LoRA-light) OVCD pipeline combining SAM2 + a RS-CLIP variant (e.g., RemoteCLIP), benchmarked on LEVIR-CD and SECOND." Novelty hook: OVCD was only formally defined in early 2025 (DynamicEarth, arXiv:2501.12931); the space is nascent with active 2025-2026 entries (Semantic-CD, Seg2Change, MemOVCD). Reviewer objection: "training-free pipelines are engineering, not science" — add one novel component or a rigorous new benchmark split. Feasibility: good; inference-heavy, not training-heavy, fits one GPU.

**Topic 4 — Test-time adaptation (TTA) for aerial object detection under domain shift.**
Premise: "Entropy-minimization TTA for cross-domain UAV detection (VisDrone→UAVDT, or day→night)." Novelty hook: TTA is mature for classification but under-explored for aerial *detection*. Reviewer objection: "TTA for detection is unstable." Feasibility: **moderate — carries genuine dead-end risk** (unstable results); recommend only as a secondary probe, not the primary bet.

**Topic 5 — Small dataset/benchmark contribution in an underserved aerial niche.**
Premise: a new annotated benchmark for a specific gap (e.g., a domain-shift or open-vocabulary aerial split with baselines). Novelty hook: datasets are highly citable and reviewers value them. Reviewer objection: annotation volume/quality and licensing. Feasibility: **labor-heavy and risky solo in 3-4 months** unless you re-annotate/re-split existing freely-licensed imagery (e.g., building on DIOR/DOTA licenses) rather than collecting new data.

**Topic 6 — PEFT for remote-sensing visual grounding / open-vocab detection.**
Premise: "LoRA/BitFit/adapter placement study for adapting a Grounding-DINO-style detector to aerial imagery." Novelty hook: recent but shallow coverage (arXiv:2503.23083). Reviewer objection: incremental. Feasibility: good on one GPU.

### 3. Datasets under 150GB, freely downloadable

- **VisDrone2019-DET** — ~2GB, auto-downloads via Ultralytics; UAV small-object detection. Free, no forms. (But the "improved-YOLO on VisDrone" topic is saturated — use it as an adaptation/robustness testbed, not as a detector-tweaking paper.)
- **DOTA v1.0/v2.0** — v1 ~2GB via Ultralytics; oriented aerial detection, up to 1.7M oriented boxes across 18 categories in v2. Free.
- **DIOR** — 23,463 images, 192,472 instances, 20 classes; freely downloadable; strong for open-vocab/PEFT aerial detection.
- **LEVIR-CD** — 637 VHR pairs (1024×1024, 0.5 m), a few GB; free (academic use under Google Earth ToS). Building change detection; standard 70/10/20 split.
- **WHU-CD, S2Looking, SECOND, DSIFN-CD** — change detection, all modest size and free.
- **LoveDA** — RS semantic segmentation, free; used in Token-Adaptive LoRA (mIoU benchmark).
- **AI-TOD / SODA-A** — tiny-object aerial detection benchmarks (verify current download links).
- **FAIR1M, xView** — larger aerial detection; **xView requires registration** (flag).
- **SSL4EO-S12** — large multimodal SAR+optical set; **likely exceeds 150GB if fully downloaded** (flag; avoid for a compute-limited solo project).

Prefer VisDrone/DOTA/DIOR/LEVIR-CD/LoveDA, which download without institutional agreements and fit your storage ceiling comfortably.

### 4. Current-trends survey (crowded vs. open)

- **Crowded / near-saturated:** improved-YOLO small-object detection on VisDrone/DOTA; generic SAR-optical fusion; standalone super-resolution-assisted detection; license-plate and pedestrian detection (per your exclusions, correctly judged saturated).
- **Rising edge, still open for solo work:** PEFT/LoRA adaptation of SAM2/DINOv2 for RS; open-vocabulary change detection; test-time adaptation for aerial; quantization-robustness under degradations; RS visual grounding via PEFT.
- **Compute-prohibitive (avoid solo):** training earth-observation foundation models from scratch (SkySense, Copernicus-FM, OceanSAR class); large-scale video; diffusion training. These secretly require multi-GPU clusters and are dead ends on one 3090 Ti.

### 5. The edge-deployment paper genre in 2026

A credible edge-inference paper reports latency, throughput, energy (FPS/W), and memory on **real embedded hardware** (Jetson Orin Nano/NX, Raspberry Pi 5, Coral Edge TPU), across runtimes (ONNX, TensorRT, TFLite) and precisions (FP32/FP16/INT8) — e.g., the YOLOv8/RT-DETR-on-Jetson-Orin-NX and Raspberry-Pi-5 studies of 2025-2026. The field explicitly de-values simulation-only and CPU-only evaluation: *Edge AI in Practice* (Electronics 2025) excludes "studies based solely on simulation without practical deployment." Cloud vCPU proxies appear only in edge *systems/orchestration* papers (IBDASH profiled AWS EC2 as "edge devices"), where the contribution is a scheduling algorithm, not device inference numbers.

**Verdict:** Azure 2–4 vCPU instances alone will likely draw a reject or major revision in an edge-inference venue, because a cloud vCPU lacks the thermal, power, memory-bandwidth, and accelerator characteristics that define edge deployment. Two viable paths: (a) **buy the $249 Jetson Orin Nano Super Developer Kit** — the single highest-ROI purchase for this genre — and report real on-device metrics; or (b) **drop the "edge" framing** and publish a compression/accuracy trade-off study, using Azure vCPU only as a labeled "commodity-CPU baseline," never as "the edge." Your genuine interest in the Azure-simulation setup is still useful for a *systems* framing (multi-instance orchestration/latency), but not for a device-inference claim.

### 6. The dataset/benchmark paper genre

Solo dataset papers are achievable but labor-risky in 3-4 months. Requirements: sufficient annotation volume with documented quality control (LEVIR-CD-style double-checking), clear licensing, permanent hosting (Zenodo/Hugging Face), and multiple baseline models. NeurIPS/KDD Datasets & Benchmarks tracks are the prestige homes and are free only if your institution participates in ACM Open (~76% coverage — **verify Sejong before relying on this**); they require single-blind review with data hosted and accessible at submission ("Data should be found and obtained without a personal request to the PI"). A realistic solo scope: re-annotate or re-split existing freely-licensed aerial imagery for a new task (e.g., an open-vocab or domain-shift aerial benchmark with baselines) rather than collecting new data — this converts a risky data-collection effort into a tractable annotation+baseline effort.

### 7. How much each paper type helps a PhD application

At the QS 100-200 tier, committees and prospective advisors weigh, in rough order: **(a) recommendation letters** (repeatedly cited as the single strongest factor); **(b) first-authorship and evidence of independent research capability**; **(c) topical alignment** with a specific target lab; then **(d) venue prestige**. For applicants from mid-ranked universities, *any* solid peer-reviewed first-author paper is a strong differentiator — it signals research ability that GPA/GRE cannot, and it is the main lever you control. A methods paper aligned with a target advisor's work beats a generic benchmark in an unrelated area. In Korea specifically, direct professor contact before applying is often decisive, and a relevant first-author publication is a powerful door-opener that can convert a cold email into a funded offer. Practical implication: choose your topic partly by scanning the publication lists of 5-10 specific target advisors and aligning with them.

### 8. Execution plan (top pick: PEFT adaptation of SAM2/DINOv2 for aerial)

- **Month 1 — De-risk first.** Reproduce a baseline (frozen DINOv2/SAM2 + a rank-8 LoRA head) on DIOR or LEVIR-CD; build your evaluation harness and lock in a working number. *Goal: by end of Month 1 you already have a fallback paper that "works."*
- **Month 2 — Contribution.** Implement your specific PEFT variant; run ablations (rank, adapter placement, routing); finalize your novelty hook against Conv-LoRA / Token-Adaptive LoRA.
- **Month 3 — Benchmark + write.** Full comparison vs. published PEFT baselines; write the paper; optionally add a short real-device latency section if you bought the $249 Jetson.
- **Month 4 — Polish + submit.** Internal revision, then submit to **GRSL** (fastest, letter-length) or **TGRS** if the result is strong.

**Common solo failure modes and mitigations:** scope creep (pre-commit to one contribution); over-tuning baselines you don't control (freeze baseline configs early); choosing an unstable method like TTA-detection (keep it secondary); and losing the fallback (always maintain the Month-1 working baseline as a submittable safety net).

**Burnout defense:** work in two-week milestones each ending in a runnable artifact; keep the frozen baseline as insurance so no single experiment is existential; and cap daily GPU-babysitting by scripting overnight runs. The Topic 1 / Topic 2 pairing is deliberately designed so a dead end in one directly feeds the other.

## Recommendations
1. **Commit to Topic 1 (PEFT adaptation of SAM2/DINOv2 for an aerial task) as primary; keep Topic 2 (quantization-robustness of aerial detectors) as the fallback.** They share datasets and code, so a stall in one becomes progress in the other.
2. **Target GRSL first** (free, ~3–5 months, letter-length, reputable). Escalate to TGRS/TCSVT only for a strong result; use Pattern Recognition Letters as a CV-flavored alternative.
3. **Spend $249 on the Jetson Orin Nano Super Developer Kit** if you want any edge angle to survive review; otherwise remove the "edge" claim and use Azure vCPU only as a commodity-CPU baseline.
4. **Avoid:** VisDrone-YOLO incrementalism, IET / JSTARS / IEEE Access (all carry APCs you cannot fund), foundation-model pretraining, and dataset-collection-from-scratch on a 4-month clock.
5. **Align topic to target advisors:** before finalizing, read the recent papers of 5–10 professors at your target QS 100-200 labs and bias your specific task/dataset toward theirs.
6. **Decision thresholds that change the plan:** if by end of Month 1 your PEFT variant shows <0.5-point improvement over Conv-LoRA/Token-Adaptive LoRA, pivot to Topic 2 (quantization-robustness), which has a near-guaranteed publishable result. If you cannot secure the Jetson and cannot beat PEFT baselines, default to a rigorous OVCD benchmark study (Topic 3).

## Caveats
- Exact IEEE optional-OA prices vary ($2,645 generic vs. $2,800 per-title in the 2026 list) but do not affect the free subscription route, which is what you will use.
- Some aggregator sites mislabel hybrid IEEE journals as "open access"; the authoritative IEEE society pages confirm hybrid (free-to-publish) status for TGRS, GRSL, TIP, TCSVT, and TMM.
- Journal turnaround times are typical estimates, not guarantees; RS flagship (TGRS) review can exceed 8 months — factor this against application deadlines and consider GRSL for speed.
- Verify Sejong University's ACM Open / read-and-publish participation before assuming any "free" NeurIPS/KDD dataset-track route.
- Reviewer acceptance of cloud-vCPU-as-edge is context-dependent: acceptable in systems/orchestration framing, generally not in device-inference benchmarking. When in doubt, get real hardware or drop the edge claim.
- Some cited references are 2026-dated arXiv preprints reflecting the current date; treat very recent preprints as not-yet-peer-reviewed when citing.