# Data access and permitted use

Access routes checked on 19 December 2026. This repository supplies methods. It does not grant access to any third-party dataset. Only Kvasir-SEG is required for the initial pilot. The external cohorts below are proposed options. A citation or a download link does not establish that an experiment used a dataset.

## Start with Kvasir-SEG

1. Read the [Simula terms](https://datasets.simula.no/kvasir-seg/). Use is restricted to research and education. Cite Jha et al., [Kvasir-SEG: A Segmented Polyp Dataset](https://doi.org/10.1007/978-3-030-37734-2_37), MultiMedia Modeling, 2020, pp. 451–462. Commercial use requires prior written permission.
2. Obtain the [original archive](https://datasets.simula.no/downloads/kvasir-seg.zip) or let the notebook retrieve it. The expected SHA-256 is `03b30e21d584e04facf49397a2576738fd626815771afbbf788f74a7153478f7`. This matches the [independent torch-em reference](https://constantinpape.github.io/torch-em/torch_em/data/datasets/medical/kvasir.html). Stop on a mismatch and document the version change.
3. Use the reviewed grouping workflow. Keep each set of possible repeated views together. These links cannot establish patient independence. Avoid treating the [HyperKvasir segmentation collection](https://www.nature.com/articles/s41597-020-00622-y) as an independent external cohort without resolving shared provenance and checking overlap.

## Open alternatives if access is delayed

The authors of both resources below specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit the creators, cite the dataset and descriptor, provide a licence link and indicate changes. Check the current record at retrieval.

### External segmentation on FAR-POLYP-SEG

Use the [Zenodo record](https://doi.org/10.5281/zenodo.20284781), [authors' repository](https://github.com/FAR-POLYP-SEG/Codes) and [dataset paper](https://doi.org/10.1007/s10278-026-02268-5). This is a single-centre collection with patient grouping, pixel masks for positive images and normal-mucosa images. The paper reports an open release. Its authors used Kvasir-SEG for external validation in the opposite direction.

Download the archive for the chosen release. For the original [Dataset.zip](https://zenodo.org/records/20284781/files/Dataset.zip), [torch-em](https://constantinpape.github.io/torch-em/torch_em/data/datasets/medical/far_polyp_seg.html) independently lists SHA-256 `026a7b1e2ce9407e77b73373e999afcdbcbac776c5ac84c7944acf6285ed994d`. Check the published file layout and pair each positive image with the same filename in the patient's BinaryMask directory. Inspect JPEG mask levels before binarising. Keep patient metadata private.

For Kvasir-trained models, predefine which FAR patients form the external evaluation cohort, exclude any overlap and lock the cohort before tuning. Evaluate segmentation on masked positives and false-positive behaviour on verified normals separately. Resample patients for uncertainty. The release does not establish frame adjacency for a video analysis.

### Video stability on REAL-Colon

Start with the [Figshare release](https://doi.org/10.25452/figshare.plus.22202866), [authors' download instructions](https://github.com/cosmoimd/real-colon-dataset/blob/main/README.md) and [dataset paper](https://www.nature.com/articles/s41597-024-03359-0). The authors describe approximately 1 TB for the full release. Select recordings and contiguous segments in advance, including negative intervals. Preserve video ID, frame order, frame interval and lesion tracks. Verify annotation coverage before assigning absence.

The annotations are boxes. Evaluate presence changes, onset delay and motion-compensated agreement between consecutive predictions. Report any localisation endpoint separately. Pixel-level Dice, HD95 and boundary F-score against ground truth require a mask-labelled dataset. Do not use filled boxes as segmentation labels.

## Datasets with specific access steps

| Source | How to obtain it and what to verify |
| --- | --- |
| [CVC-ClinicDB, CVC-ColonDB and CVC-VideoClinicDB](https://pages.cvc.uab.es/CVC-Colon/index.php/databases/) | The [CVC agreement](https://pages.cvc.uab.es/ai4polypnet/wp-content/uploads/2024/05/AgreementData_CVC-1.pdf) describes project approval and individual authorisation. Confirm this is the applicable form for the intended release. Each authorised researcher should sign section 5, initial the preceding pages and send the form to **ai4polypnet@cvc.uab.cat** with subject **[DATA AGREEMENT]**. Ask for explicit approval for private Kaggle processing, the official frame-to-study and sequence mapping, and frame timing. Confirm coverage separately for CVC-300 and repackaged copies. |
| [PolypGen](https://www.synapse.org/Synapse:syn45200214) | Register with Synapse, sign in and follow any access conditions on the file record for `PolypGen2021_MultiCenterData_v3.zip`. Record the exact entity version. The [descriptor](https://pmc.ncbi.nlm.nih.gov/articles/PMC9902556/) cites CC BY 4.0 and gives inconsistent wording on commercial use. Limit this study to attributed academic research and ask the custodian about any unclear rights. Keep centre-labelled stills and ordered sequences separate. Check for overlap with EndoCV releases. |
| [SUN-SEG](https://github.com/GewelsJI/VPS/blob/main/docs/DATA_PREPARATION.md) | Apply for frames at the [SUN database](https://amed8k.sundatabase.org/) using an academic email and a noncommercial research description. Obtain positive and negative cases for presence analysis. Download `annotation.v2` separately from the authors' instructions, decompress in an approved environment and run their reorganisation step. The SUN-SEG authors cannot distribute the original frames. Confirm permitted computing environments with SUN before any cloud processing. |
| [BKAI-IGH NeoPolyp](https://www.kaggle.com/competitions/bkai-igh-neopolyp/data) | Sign in, check [competition rules](https://www.kaggle.com/competitions/bkai-igh-neopolyp/rules) and confirm that external research and publication are allowed. Obtain any required organiser approval. Use only labelled `train` and `train_gt` for a locked external evaluation. Both red and green foreground count as polyps in the binary task. Keep the hidden test set out of the study. |
| [ETIS-LaribPolypDB](https://polyp.grand-challenge.org/ETISLarib/) | A [review](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1786679/full) lists registration. The current original licence and registration workflow could not be verified. Contact the challenge maintainers before use. If unresolved, omit ETIS and label any legacy comparison partial. |
| [ISIC 2018 Task 1](https://challenge.isic-archive.com/data/#2018) | The Task 1 row lists CC0. Get matching segmentation inputs and ground truth for each official split. Check mask multiplicity and predefine the reference-mask rule. This is a dermoscopy contrast experiment. |
| [BUSI](https://doi.org/10.1016/j.dib.2019.104863) | Follow the [original Cairo University source](https://scholar.cu.edu.eg/?q=afahmy/pages/dataset) or request the release and file licence from the corresponding author. The archive terms remain unverified. If approved, combine all masks per image, separate normal cases and use the [duplicate review](https://doi.org/10.17632/k8t3gnx9h6.1) during grouping. This is an ultrasound contrast experiment. |

The [PraNet repository](https://github.com/DengPingFan/PraNet) documents legacy split membership. Check the rights for every underlying source separately. Substituting an external dataset changes the protocol. Record the deviation and name the actual cohorts tested.

## Request wording for a data custodian

For CVC, use the subject specified above. For other sources, follow the custodian's portal or contact instructions.

> Dear data access team,
>
> I am [name and role] at [institution]. Our team is studying how reliably polyp segmentation models meet a frame deadline and generalise across datasets. We would like to use [dataset and release] for [specific research use]. The intended users are [team and affiliations].
>
> Please confirm the application steps, whether private Kaggle storage and computation are permitted, and any hosting, retention or deletion requirements. Could you provide the available pseudonymous study and sequence grouping information, frame order and timing? We plan to publish code and aggregate results without images or clinical metadata. Please specify whether split identifiers, timing samples or trained weights may also be shared and which citations you require.
>
> Kind regards,  
> [name, institutional email and project contact]

## Before publishing a run

Record the source, exact version, retrieval date, terms, file checksums, split digest and licence-compatible citations. Keep approvals and account credentials outside the repository. A private Kaggle workspace still uses a third-party provider. If the applicable terms leave that use unclear, obtain clarification or exclude the source from Kaggle runs. Screen exact and approximate matches across all sources before locking cohorts. Share only permitted code and outputs. Review notebook outputs, logs, metadata and Git history for restricted content before publication.
