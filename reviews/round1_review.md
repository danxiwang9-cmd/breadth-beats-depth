# Round-1 adversarial review (ARIS review gate)

Reviewer stance: reject-unless-fixed. Written against the first complete draft, before the
final experiment grid. Each item lists the objection, the severity, and the disposition
(addressed / accepted as limitation / rejected with reason).

---

## R1. "Your evidence recall is zero for every method." — blocking, fixed

**Objection.** First sanity run produced ER = 0 for all selectors.

**Cause.** The evaluation compared *integer column indices* of the ranked list against
*document-id strings* in the qrels. Everything scored zero, and every method looked identical.

**Disposition.** Fixed (`origin_id` mapping and id-based intersection in `decomp.py`).
Detected only because an "all methods identical" pattern was implausible; this is why the
pipeline reports a per-method sanity line. **Lesson recorded in `docs/aris_pipeline.md`.**

## R2. "Duplicates are treated as non-evidence; your stress test measures the wrong thing." — blocking, fixed

**Objection.** Injected near-duplicate copies received fresh ids that were not in the qrels.
A system that retrieved a *copy* of a gold passage was scored as if it had retrieved nothing,
which inverted the conclusion of the stress test (dedup appeared to hurt).

**Disposition.** Fixed: copies now map to the entry they copy and count as evidence for it,
while coverage is still computed on originals so that five copies of one passage cover one
fact, not five. This is the only defensible semantics for a memory bank, and it is stated
explicitly in Section 5.

## R3. "Macro-averaging evidence recall across collections is meaningless." — major, fixed

**Objection.** The retrieval ceiling differs by more than 5× across the five collections
(0.86 on SciFact vs 0.16 on ArguAna), so averaging raw ER lets one collection dominate and
makes the headline number uninterpretable.

**Disposition.** Fixed: the main table now reports ER normalised by the per-request ceiling
$|G\cap\mathrm{pool}|/|G|$ (selection efficiency), the per-collection table reports raw ER
*with* the ceiling row, and Section 6.5 decomposes the loss into pool-miss and selection-miss.

## R4. "Single-list packing looked useless — why is it a contribution at all?" — major, accepted

**Objection.** In the pilot, aspect-coverage packing on a single concatenated list matched
top-$m$ (0.709 vs 0.713 ER) and was slightly worse in places.

**Disposition.** Accepted, and the framing was changed. Packing is now a *baseline*
(`concat + pack`), and the paper's claim is about breadth, not about single-list
diversification. The negative result is reported rather than hidden, because it is what
motivated the pivot.

## R5. "One retriever is not evidence." — major, fixed

**Objection.** All results used BM25. Score-shape arguments about depth and about duplication
may not transfer.

**Disposition.** Fixed: a second, independent retriever (sublinear TF-IDF cosine, much flatter
score distribution) is run on three collections with the same assembly code and no
re-tuning (Table 6 in the appendix).

## R6. "No generator, so this is not really about agents." — major, partially accepted

**Objection.** End-to-end answer accuracy is what practitioners care about; evidence recall is
a proxy.

**Disposition.** Partially accepted. Running a generator is out of scope for a CPU-only,
reproducible study, and a generator would confound selection quality with prompt sensitivity.
The paper states the scope in the introduction, reports set-based metrics that are
generator-independent, and lists the missing end-to-end evaluation as a limitation.

## R7. "Your composite requests may be unrealistically clean." — moderate, accepted

**Objection.** Aspect queries are sampled from real queries with disjoint gold sets; a
planner's decomposition would be noisier and might be redundant.

**Disposition.** Accepted as a limitation. Two mitigations: (i) request sampling is seeded and
reported, and results are shown for $A=2$ and $A=3$; (ii) the redundancy stress test injects
*retrieval-side* noise (near-duplicate memory), which is the noise the packer actually has to
handle.

## R8. "300 requests per collection is not enough for significance." — moderate, fixed

**Objection.** No statistical testing was reported.

**Disposition.** Fixed: per-request results are stored, and the paper reports Wilcoxon
signed-rank tests per collection plus a paired bootstrap over requests.

## R9. "The oracle allocation comparison may be unfair." — minor, addressed in text

**Objection.** Oracle allocation uses gold counts; if it were also better at *coverage*, the
"allocation is second order" claim would be a straw man.

**Disposition.** Addressed: the oracle is a genuine upper bound for allocation-only policies
(it knows the number of relevant passages per aspect), and it is still within a few
thousandths of uniform. The claim is scoped to $m$ comparable to $A$; the paper says where it
should break ($m\ll A$).

## R10. "Dedup threshold sensitivity is missing." — moderate, fixed

**Objection.** $\tau_d=0.85$ is a free parameter; the redundancy gain could be an artefact of
one value.

**Disposition.** Fixed: added a sweep over $\tau_d\in\{0.70,0.80,0.85,0.90,0.95\}$ on the
duplicated condition; the gain is flat over a wide interval and only collapses when the
threshold is high enough to admit true duplicates.

## R11. "Why not compare with a cross-encoder reranker?" — minor, rejected

**Objection.** A strong reranker might close the gap by itself.

**Disposition.** Rejected on scope: the paper is about *budget allocation*, and a cross-encoder
would change the first stage for all methods. It is listed as follow-up work; the code allows
it (any ranked list can be fed to DAP).