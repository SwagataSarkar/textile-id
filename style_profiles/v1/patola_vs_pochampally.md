---
style: patola_vs_pochampally
title: "Telling Patola from Pochampally"
version: v1
as_of: 2026-12-11
source_doc: https://claude.ai/artifact/EW6iayqw6futjPiVhoZhGw
---

## Telling Patola from Pochampally

The weave close-up decides it: if the threads in only one direction change colour at motif edges, it is single ikat and therefore not Patan Patola, whatever the motifs. Motifs alone cannot separate them, because Pochampally and Rajkot weavers make Patola designs ([MAP Academy](https://imp-art.org/articles/patan-patola/); [Fibre2Fashion](https://www.fibre2fashion.com/industry-article/10591/pochampally-ikat-the-ultimate-guide-to-telangana-s-iconic-double-ikat-handloom)). Rows are ordered from most to least reliable. Rows 2–6 are **\[guess\]**: they come from how ikat works, not from a source that tests them, and need checking on verified pairs.

| # | Cue | Patan Patola | Pochampally ikat | Photo |
| --- | --- | --- | --- | --- |
| 1 | Which threads change colour at a motif edge | Both warp and weft | Often weft only (single ikat); double ikat exists too | Weave close-up |
| 2 | Direction of blur at motif edges | Small, even stepping in both directions | Long feathering along one direction | Weave close-up |
| 3 | Back of fabric | Identical to front in colour and intensity | Same if ikat; pale or blank if printed | Weave close-up, pallu fold |
| 4 | Motif scale and density | Small motifs in a tight, continuous grid filling the field | Larger, bolder diamonds or bands, more plain ground | Drape |
| 5 | Figurative motifs (elephants, women, parrots) in a strict grid | Typical | Present only in Patola-inspired designs, usually looser | Drape, pallu |
| 6 | Fibre | Silk only | Cotton, silk or silk-cotton | Close-up (cotton looks matte) |

**Rules for the model**

1. Never output Patola with high confidence unless the weave close-up shows colour changes in both thread directions.
2. Patola motifs with single-ikat evidence → not Patola: Pochampally or the Rajkot hard negative, and say why in `visual_evidence`.
3. If there is no usable close-up, cap confidence and say the deciding cue was not visible.
4. Cotton fibre rules out Patan Patola.
