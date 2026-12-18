# Dataset and protocol registry

The unit of generalization is a person for CASE, an original content source for OMG, and a person within official folds for EPiC. Individual frames, repeated clips, epochs and seeds do not multiply independent sample size. An OMG source ID does not guarantee a unique speaker.

| Protocol ID | Data and information contract | Evaluation unit and boundary |
|---|---|---|
| DISC-RECOLA | Synchronized audio/video/ECG/EDA and continuous VA proposed as the primary experiment. Historical scripts exist. | No completed matched thesis run verified. Dataset access correspondence and approval records were unavailable. |
| DISC-SEWA | Proposed external recognition-only evaluation. Archived launcher is evidence of implementation. | No independent results verified. EPiC supplies a different external recognition benchmark. |
| DISC-SYN | Synthetic multimodal samples and generated ULM-TSST signal validation. | Mechanism, interface and controlled signal checks. No independent human-cohort inference. |
| CASE-V1-RETRO | Eight interpolated scalar physiology columns at 2 Hz, full-record subject statistics. Typical H0 window 120 observed steps followed by 20 future VA steps. | Historical participant-disjoint development among 1–25. Full-record normalization makes the representation retrospective. |
| CASE-V2-RETRO | High-frequency physiology waveform representation with 2 Hz decisions and 500 samples per frame. Legacy high-frequency scaling uses statistics from the lower-frequency timeline, which itself can depend on later samples. Common controlled B2 uses 60 s history and +0.5 to +10 s targets. | Real retrospective paired B2 and task/decoder interventions. Preserve matched cohorts and target units. |
| CASE-CAUSAL-SCALAR | Versioned fit-only preprocessing, separate from legacy per-subject stats. Training normalization can be frozen; interpolation support must also obey cutoff. | Diagnostic matched replay and CPU timing/shortcut probes. Check the precise legacy/new column in any comparison. |
| CASE-V2-GUARD | Eight calibrated waveform channels, each 1 kHz, with 500 ms frames and 60 s history. Latest sample at or before each tick, maximum 10 ms age, fit-participant endpoint stats. Latest joystick observation at target tick subject to 250 ms eligibility, VA raw/26225. 20 targets through +10 s. Nominal stimulus guard 5 s; independent playback clock unavailable. | 11–25 fit, 6–10 inner and 1–5 confirmation in later guarded series. All studied previously. Eight familiar stimulus identities; no external causal holdout, runtime acquisition or demonstrated live timing. |
| OMG-NATIVE | Cached audio 768, video 512 and text 384 features on a 2 Hz grid in the cited full-development representation, with masks and release at bounded historical times. Native utterance VA owns sample end in `(start,end]`. Ten history and ten future tokens, +0.5 to +5 s in the main native benchmark. | Original training sources partitioned into source-disjoint development. Cited frozen diagnostic uses 1,517 fit windows from 50 sources and 345 validation from 14. Other OMG studies use different eligible subsets and cohorts. |
| OMG-PCHIP | Midpoint-based interpolation creates reconstructed pseudo-continuous VA at 2 Hz for sensitivity studies. | Source-held development only. Smoothness and support differ from native targets. Treat as reconstructed supervision, never as independent measurements. |
| EPIC-S2 | Official CASE release, eight 1 kHz streams, 2 s trailing context as four 500 ms frames and native 50 ms test keys. H0 concurrent recognition only. Fit-only normalization, 5 s train/inner stride historically. | 30 people in five held folds, six per fold, 48 clips and 28,848 keys per fold. Official scope allows 26–30. All held folds are historically exposed. Organizer RMSE averages clips and folds. |
| EPIC-S2-DEV | Historical fold 1 fit and inner groups only. 1 s dense and 5 s sparse anchors share an inner grid of 2,840 windows; dense/frozen have 14,200 fit windows versus 2,880 sparse. | Training adequacy, seed and frozen-circuit controls. The 4-person inner cohort is both selection and reported development group, with no new official held evaluation. |

## History and timing keys

- **H0** removes observed VA from inputs. Where a matched projection exists, the fixed zero-history path preserves comparable structure.
- **H1** uses observed VA history under a separate availability contract. Its privileged results cannot support physiology-only deployment. The exact historical shift and cutoff belong to the cited run.
- **H2** uses model-estimated VA history. The guarded H0/H2 comparison uses cross-fitted teacher histories for fit subjects, a fit-only teacher for held subjects, ten leading zeros and 110 delayed predictions. The final estimate is issued 500 ms before the student cutoff in logical replay. Historical H2 caches and prospectively aligned histories have different validity.
- A trailing released clock in EPiC is an **offline recognition** contract. Physical acquisition timing and causality upstream of the release are unverified. Guarded raw CASE proves waveform prefix safety under a nominal stimulus schedule, with physical clock caveats.

## Comparison rules

Keep the target's scale, aggregation, independent group, chronology, information set and evaluation keys with every number. CASE normalized MSE, EPiC original-scale file-macro RMSE and native OMG source-macro MSE belong to separate tables. Forecast levels differ from current-anchor displacement, first-future displacement and adjacent-step change. Separate deployable predicted-current persistence from true-current oracle. Best-inner, fixed-exposure and final checkpoints are different estimands. Use all studies sharing the same keys to interpret sensitivity, while retaining the order in which the held evidence became exposed.

[CASE dataset](../../datasets/case_dataset_spec.md) · [Prefix causality](../ai_audits/CASE_Prefix_Causality_Normalization_Verification_2026-12-06.md) · [Guarded data contract](../CASE_V2_Causal_H0_H2_Four_Method_Recognition_Forecasting_v1.md) · [OMG source and label ownership](../OMG_Expressive_Information_Recognition_and_Forecasting_v1.md) · [PCHIP comparison](../OMG_Target_Reconstruction_PCHIP_and_Quantum_Controlled_Experiments_v1.md) · [EPiC protocol](../CASE_EPIC_Thesis_Scientific_Synthesis_v1.md) · [Official authorization](../CASE_EPIC_Official_Cohort_Release_and_Protocol_Amendment_2026-12-12.md)

## CASE-V2-GUARD-WIDTH

GCA-10 reuses the prepared H0 keys and fit-endpoint scale of CASE-V2-GUARD. The pilot uses 480 fit windows from participants 11–25 and 160 inner windows from 6–10. All were previously exposed. No new confirmation or EPiC evaluation. [Guarded width and horizon results](../CASE_Guarded_Ablation_Results_v1.md)

## Guarded width and history replication

480 fit keys (participants 11–25), 160 inner keys (6–10). Fixed five-second teacher issue cadence with 500 ms delivery delay. Former EPiC authorization is confined to official recognition. The requester reports supervisor approval of substituting CASE and OMG for inaccessible RECOLA and SEWA. Approval date and documentary corroboration are unavailable. [Width and causal history replication](../CASE_Guarded_Width_History_Results_v2.md)

## Guarded visual evaluation

GCA-13 uses only eligible inner waveform keys around four prespecified examples at a one-second stride, with exact 500 ms forecast targets and simulated target availability. Stimulus playback synchronization is unverified. [Advancing replay and retrospective videos](../CASE_Guarded_Evaluation_Videos_v2.md)

## V3.9 dataset visualizations

CASE summaries condition on 800 guarded keys. OMG uses native annotations, cache coverage and separately labeled reconstructed targets. EPiC remains organizer recognition. [V3.9 scientific figure library](../../../reports/thesis_visualization_v39/FIGURE_INDEX.md)

The V3.9.1 decision matrix identifies EPiC Scenario 2 as a CASE benchmark protocol. The new CASE aggregate timing figure uses existing guarded waveform support. [V3.9.1 quality audit](../../../reports/thesis_visualization_v391/FIGURE_QUALITY_AUDIT.md)

The V3.11 CASE operator reenactment distinguishes historical derived clocks from actual guarded acquisition; OMG target ownership and reconstructed grid support are documented under OM-02/OM-06. [V3.11 handoff](../../../reports/thesis_visualization_v311/THESIS_V311_MANUSCRIPT_HANDOFF.md)
