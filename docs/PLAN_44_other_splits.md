# Plan 44: would another DS1/DS2 split crown another method?

Written on 2026-12-29, before any model was trained on a split other than DS1/DS2. Exploratory and added late: all other
results of the paper are known. It is reported whatever it shows.

## Question
DS1/DS2 is one of many possible splits of the 44 records into 22 + 22. If the split had been drawn differently, would the
same method come first, and how far would the S-F1 of one unchanged method move?

## Splits
* 25 random partitions of the 44 records into two halves of 22 (generator seed 44). Each is used in both directions (train on A
  and test on B, then the reverse), so there are 50 train/test runs, every record is tested 25 times, and record 232 is in the
  test half in exactly 25 of the 50.
* Records 201 and 202 (one person) always stay together, so these splits are fully patient-disjoint. DS1/DS2 is not.
* A partition is accepted if each half has at least 12 records with S beats, 400 S beats, 1,500 V beats and 14 F beats.
  Only labels are used.

## Methods
The four exact reproductions of the primary analysis, strict protocol, retrained from scratch for every split:
Wang 2020 (cross-entropy, causal RR), Mondéjar-Guerra 2019 (RR + own morphology, C = 0.001), Saenz-Cogollo 2020 (3 features,
ranked again on each training half, 40 trees), Alforja and Aban 2026 (alpha = 0.85). The RR rule (t = 0.81) needs no training
and is reported beside them. Settings stay as chosen on DS1; they are not chosen again, because that would cost about 20 times
more. DS1 records are therefore in the test half of some splits. One training seed per run (seed = run number).

## Check first
Trained on DS1 and tested on DS2, the code must give the known strict results before any new split is run: identical S decisions
for Mondéjar-Guerra, and pooled S-F1 inside the range of the 20 saved seeds for the others.

## Primary outcomes
1. **Winner.** Share of the 50 runs in which each method has the highest pooled S-F1.
   Rule: we say "the split decides the winner" if no method is first in 80% or more of the runs.
2. **Spread.** 2.5 to 97.5 percentile range of pooled S-F1 for each unchanged method, next to the published range (0.20 to 0.84).

## Secondary outcomes
3. Both outcomes for mean per-record S-F1, and with 232 in the training half against in the test half.
4. Order agreement: mean Kendall's tau between the method orders of two different partitions, pooled against per record.
   This asks whether the per-record score that the paper recommends gives a more stable order. It may not.
5. Published differences: for the 78 pairs of the 13 published values in table 1, the share that is smaller than 1.96 times the
   standard deviation over splits of the difference between two methods (median of our six pairs, with the smallest and largest).
   This assumes that the published methods differ from each other about as ours do. It measures how much a gap depends on the
   split; it is not a test of any single paper.
6. The paper's own recommendation 7, carried out: repeated grouped 2-fold cross-validation, 32 records with S beats instead of
   16. Per-record S-F1 averaged over the 25 repeats, paired t-test over records and Wilcoxon test, Holm over 6 pairs.

## Limits known now
Only 44 records, so the runs overlap and are not independent: no p-values are computed over runs. Ranges describe the spread
over splits, not a confidence interval. Intervals for the shares come from resampling the 25 partitions.
