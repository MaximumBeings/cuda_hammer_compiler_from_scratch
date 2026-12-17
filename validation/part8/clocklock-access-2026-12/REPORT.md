# Clock-lock access research — December 16, 2026 (New York)

Outcome **B**: Crusoe documents the required clock and counter operations, but account access and an explicit no-sharing guarantee remain unconfirmed. Jarvislabs offers a cheaper single-GPU VM but does not explicitly document the required clock/counter permissions in the pages checked. No currently accessible qualifying host is established. A4 remains UNDECIDED and blocked on hardware access.

Retrieved December 17, 2026 UTC (December 16 locally). This is documentation research, not a hardware preflight. The user confirmed **Modal** as the account to consider and **$10 remains the ceiling**. No rental, reservation, account, key, trial, quota request, payment or provider message was created. No chapter, criterion, original verdict or capture was changed. No GPU benchmark ran.

## Requirement matrix

D = documented for the stated aspect; ND = not established in the sources checked, **not proof of impossibility**; C = contradicted for the named product/test. R3 requires all of SXM, whole dedicated GPU and VM/bare metal. R6 requires complete minimum billing and teardown information; partial prices do not earn D. R7 is actual user access, not a signup button. Parenthesized details qualify the cells. Each row links to sources below; all have the retrieval date above unless a page date is listed.

| Product / sources | R1 sudo | R2 explicit H100 SXM -lgc | R3 dedicated VM/bare metal | R4 counters | R5 logger + persistence | R6 complete cost | R7 access |
|---|---|---|---|---|---|---|---|
| Crusoe h100-80gb-sxm-ib.8x [C1–C6] | D | D | ND (8 SXM VM documented; tenancy guarantee not located) | D (admin-configurable) | D (persistence command; terminal permits logger, cadence untested) | ND (per-second rate known; deletion/storage specifics unconfirmed) | ND |
| AWS P5 [A1–A2] | ND (not checked for chosen AMI) | ND | ND (one-H100 P5 exists; SXM identity of that size not established here) | ND | ND | ND | ND |
| Lambda VM [L1] | ND | ND | ND | C (dated staff statement, October 2025) | ND | ND | ND |
| RunPod Pods [R1; historical evidence below] | ND (container root is not host root) | C on tested pod | C (Pod container product) | C on tested pod | ND | ND | D (read-only connector succeeds; qualifying product access ND) |
| Modal Sandbox [M1; historical evidence] | ND (container root is insufficient) | C on tested sandbox | C (container product) | D on one tested sandbox with clock-control none; not a fleet guarantee | ND (clock logger worked; host persistence control not established) | ND | D (existing profile confirmed) |
| Jarvislabs GPU VM [J1] | D | ND | D (dedicated H100 SXM VM, direct passthrough) | ND | ND (terminal yes; persistence permission not explicit) | ND (rate/billing/deposit known; disk minimum unknown) | ND |
| Spheron bare-metal lead [S1] | ND (blog only) | ND (blog claim only) | ND (product-specific allocation guarantee not verified) | ND | ND | ND | ND |
| Nebius Compute [N1] | ND | ND | ND (HGX H100 VM advertised; exact tenancy not established) | ND | ND | ND | ND |
| Lightning Cloud fleet [T1] | ND | ND | ND (exact H100 VM product not established) | D for non-managed-Kubernetes fleets with gpuProfiling enabled; not a Studio guarantee | ND | ND | ND |
| Google A3 High [G1] | ND (chosen image/IAM not checked) | ND | ND (SXM VM sizes documented; no-sharing guarantee not established here) | ND | ND | ND | ND |
| CoreWeave [W1] | ND | ND | ND (no qualifying VM SKU established) | ND | ND | ND | ND |
| SF Compute Autoresearch [F1] | ND | ND (provider flag, not guest -lgc) | C (container even at eight GPUs) | D with whole eight-GPU shape and profiling flag | ND | ND | ND |

No row fully passes R1–R5 under the literal request. The closest documented operations are Crusoe's; its tenancy and access still require confirmation. Root access alone is not a clock-control guarantee. SF Compute's provider-managed flag is useful evidence but does not meet the specified interface/product requirement. The eight-GPU counter documentation in the earlier preparation belongs to **SF Compute, not RunPod**.

## Sources and corrections

No direct quotations are reproduced. Dates below are page dates only where visibly supplied; otherwise the retrieval date above applies. Search failures are recorded as incomplete research, not negative provider policy.

- **C1** [Crusoe GPU optimization](https://docs.crusoe.ai/compute/virtual-machines/optimizing-gpus/index.html): explicitly documents sudo persistence and graphics-clock locking across NVIDIA accelerated instances, including H100 SXM5. No private-beta restriction appeared in the fetched page.
- **C2** [Crusoe counters](https://support.crusoecloud.com/hc/en-us/articles/47795028185115-How-To-Enable-NVIDIA-GPU-Performance-Counters-for-Non-Admin-Users): admin driver configuration plus reboot, H100 example. Header updated March 27, 2026; body says March 13. Neither a configuration bit nor metric enumeration proves an actual kernel-counter read.
- **C3** [Crusoe VM specifications](https://docs.crusoe.ai/compute/virtual-machines/overview/): H100 SXM5 eight-GPU SKU; no smaller H100 SKU in the table checked.
- **C4** [Crusoe current pricing](https://www.crusoe.ai/cloud/pricing): H100 HGX $4.50/GPU-hour; no minimum on-demand commitment or setup fee stated. This replaces the older $3.90 figure.
- **C5** [Crusoe billing](https://docs.crusoe.ai/usage-billing/viewing-billing/index.html): active/running VM billed per second even when idle; taxes excluded from dashboard. Storage must be accounted for separately.
- **C6** [Crusoe price calculation FAQ](https://support.crusoecloud.com/hc/en-us/articles/37421109850907-FAQ-Determining-On-Demand-Pricing-for-Crusoe-Offerings), October 20, 2025: multiply per-GPU rate by GPU count. Its historical $3.90 example is not today's quote.
- **A1** [Supplied AWS GPU-settings URL](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/optimize_gpu.html) redirects to GRID drivers for G instances. It does not verify P5 -lgc. Application clocks (-ac) would not satisfy the requirement either.
- **A2** [AWS GPU getting started](https://docs.aws.amazon.com/us_en/AWSEC2/latest/UserGuide/gpu-instances-started.html) lists P5.4xlarge; [AWS instance specification PDF](https://docs.aws.amazon.com/ja_jp/ec2/latest/instancetypes/ec2-types.pdf) identifies one H100. Therefore not all P5 sizes are eight GPUs. The one-GPU part's SXM qualification remains unverified here; it is not shortlisted.
- **L1** [Lambda staff reply](https://deeptalk.lambda.ai/t/nvidia-profiling-support/4763), October 1, 2025: virtualization topology did not support Nsight Compute then. No newer reversal was established. Other providers mentioned by the questioner are anecdotes, not their policies.
- **R1** [RunPod Pods overview](https://docs.runpod.io/pods/overview): container product; no VM/bare-metal H100 clock/counter promise located. Invite-only bare metal is an unverified forum lead.
- **M1** [Modal GPU guide](https://modal.com/docs/guide/gpu): GPU selection is documented; it does not establish guest clock-lock permission.
- **J1** [Jarvislabs VM product](https://jarvislabs.ai/products/vm): single dedicated H100 SXM VM, sudo and passthrough, $3.49/hour on demand, $1.54 spot, per-second billing with no rental minimum. Storage $0.00014/GB-hour persists while paused. Minimum credit deposit $25, distinct from usage cost. The eight-GPU wording means a supported maximum count, not the minimum.
- **S1** [Spheron benchmark blog](https://www.spheron.network/blog/reproducible-gpu-benchmark-gemm-cutlass-profiler/), published September 9, updated October 19, 2026: clock-lock and profiling lead only. No product permission guarantee inferred from a tutorial.
- **N1** [Nebius Compute](https://nebius.com/compute): GPU passthrough-style infrastructure and HGX H100 advertised. The attempted docs.nebius.com/compute/virtual-machines/gpu URL was inaccessible; targeted profiling searches did not establish policy.
- **T1** [Lightning fleet API schema](https://lightning.ai/docs/platform/cluster/api-reference/schemas): gpuProfiling grants non-root counter access on fleets without managed Kubernetes. This is stronger than the anecdote but does not prove clock locking or the Studio product.
- **G1** [Google accelerator-optimized machines](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines): A3 High uses H100 SXM; 1/2/4-GPU sizes exist, restricted to Spot or Flex-start. Eight-only is false. Account quota, capacity, complete machine price and clock permissions remain unverified.
- **W1** [CoreWeave docs](https://docs.coreweave.com/), last modified November 16, 2026: platform/CKS offerings. Attempted /docs/products/compute and /llms.txt fetches failed; targeted counter searches did not yield a qualifying guarantee. This review cannot rule out a suitable product.
- **F1** [SF Compute Autoresearch docs](https://autoresearch.sfcompute.com/docs): eight-GPU H100 SXM isolation, profiling flag and provider clock-lock flag documented. Explicitly a container product. It does not qualify as a VM/bare-metal candidate here.
- **V1** [NVIDIA counter permissions](https://developer.nvidia.com/ERR_NVGPUCTRPERM): host permission/capabilities matter. No capability escalation, driver change or reboot is part of this preflight.

## Access held versus documented support

| Provider | Read-only observation | What it proves |
|---|---|---|
| Modal | Existing CLI profile oawoga1 confirmed; app list returned deployed hammer-session4-20261216 with 0 tasks | Authenticated workspace access, not clock permission or GPU stock. User identifies Modal as their account. |
| RunPod | Connected list-pods call returned two retained EXITED pods, no runtime | Connector authentication works; not a newly approved candidate or available VM. Retained storage may still incur charges. No state changed. |
| All other providers | No authenticated CLI available/established in this environment; no login attempted | Access unknown. This does not assert the user lacks an account. No signup or quota request made. |

The deployed Modal app is metadata, not evidence of a running GPU. Zero tasks at this snapshot is not an account-wide billing audit. This read-only request did not stop/delete existing resources.

Historical hardware evidence remains at `validation/part8/results/h100-session4/REPORT.md`, `h100-remat/REPORT.md`, and `h100-nsight/REPORT.md`. Modal's default-NCU clock failure is distinct from RunPod's counter-permission refusal. The successful Modal counter read used clock-control none on another sandbox. No refusal is generalized to every provider product.

## Spend arithmetic — estimates, not permission or quotes

No fully qualified/access-held candidate exists, so there is no qualifying minimum-spend recommendation. These are useful bounds for the closest leads, before taxes and any unlisted charges. Thirty minutes excludes boot/preflight; five extra minutes is an illustrative teardown allowance, not a guaranteed duration.

| Lead | Arithmetic | Budget interpretation |
|---|---|---|
| Crusoe eight H100 SXM | 8 × $4.50 = $36/hour; 1,800 seconds × $36/3,600 = **$18** compute floor; 2,100 seconds = **$21** | Already over $10 before boot/storage/tax. Per-second billing; deletion/retained-disk details need confirming. Do not rent. |
| Jarvislabs one H100 SXM VM | $3.49 × 1,800/3,600 = **$1.745** compute; 2,100 seconds = **$2.036**. Disk adds GB × $0.00014 × hours | Usage could fit $10, but missing permission guarantees and account access block it. If no credit exists, **$25 minimum deposit exceeds $10** even though consumed usage is lower. Spot is not the primary stable-timing recommendation. |
| Google single A3 / other providers | No verified region-specific complete machine rate, minimum/deposit and teardown combination captured | No cost claim; do not substitute a GPU-only rate or assume eight GPUs. |

A strict cap requires future authorization of the full billable lifecycle, including startup, preflight, evidence retrieval, shutdown and retained storage. No credit balance is treated as permission to spend.

## Proposed preflight (NOT executed)

`preflight.py` and `smoke.cu` are preparation only. The script requires an explicitly confirmed dedicated H100 SXM VM/bare-metal allocation, GPU UUID, an already-built trivial smoke binary, an output directory, and explicit future permission to run. Compile smoke.cu with nvcc on a separately authorized host before preflight. The kernel writes and reads one value; no book benchmark runs. No provider API is called.

It checks identity/MIG, sudo, existing clock diagnostics, persistence, one maximum-supported -lgc request, full clock readback, a 100 ms logger, driver configuration, then an actual default-NCU counter smoke. A readback is saved, not misrepresented as proof of stable load clocks. Stable-clock A4 timing still needs the frozen clock rule in its own later session.

Any refusal ends qualification; no application-clock fallback, module configuration, reboot or retry loop. The request explicitly allows one diagnostic clock-control-none smoke **only when default NCU fails specifically for clock control**; that diagnostic cannot erase the failure or qualify the host. Counter-permission failures get no retry. Cleanup resets only the lock attempted by this script and restores persistence if it changed. Cleanup failures are fatal and logged. The script requires a fresh allocation with no pre-existing lock; it cannot reliably infer that from an idle clock reading.

After any refusal the future authorized operator must retrieve logs and stop the billable resource immediately. The script cannot safely delete an unknown provider resource and does not include credentials. Root/sudo inside a container is not enough; do not run it on Modal under this request.

## Draft questions — user sends only if desired

Each draft is under ten lines. No message has been sent. For any response, request a dated written confirmation for the actual product/account; marketing root access alone is insufficient.

### Crusoe

For h100-80gb-sxm-ib.8x, can an individual account self-serve without a contract?
Please confirm dedicated unshared/non-MIG H100 SXM5 GPUs in a VM, sudo, guest -lgc and persistence control.
Does your counter configuration guide apply to this SKU and allow actual ncu kernel-counter collection?
What is the complete current rate, billing minimum, startup billing and deletion/storage behavior?
Our total ceiling is $10; is there a smaller qualifying SXM allocation?

### Jarvislabs

For the single H100 SXM VM, please confirm sudo, whole unshared non-MIG GPU and guest -lgc/persistence control.
Can the guest configure NVIDIA performance-counter permission and collect actual ncu counters?
Does the $25 minimum deposit apply to existing accounts, and what is the minimum disk charge?
Please confirm region availability and when all charges end after deletion.

### Google Cloud

For a3-highgpu-1g Spot/Flex-start, can the guest use sudo -lgc and persistence mode on its dedicated non-MIG H100 SXM?
Can it configure/read actual NVIDIA performance counters without host intervention?
What quota/access, full VM/storage rate and minimum billing apply in an available region?
Can an existing individual account obtain it without a reservation or minimum commitment?

### AWS

Is p5.4xlarge specifically an H100 SXM, with a whole unshared non-MIG GPU?
On which Linux AMI can the customer use sudo -lgc and persistence mode, rather than application clocks?
Are actual ncu counters available/admin-configurable, and what is the full minimum session cost?

### Other leads (separate draft to each named provider)

Lambda: has the October 2025 counter restriction changed for a named H100 SXM VM, and are sudo/-lgc/persistence and dedicated non-MIG allocation supported?
Nebius: which named dedicated H100 SXM VM supports sudo, guest -lgc/persistence and actual admin-configurable ncu counters?
Lightning: which non-Kubernetes H100 SXM VM/fleet supports sudo and guest -lgc/persistence in addition to gpuProfiling?
CoreWeave: is there a self-serve H100 SXM VM/bare-metal SKU with sudo, -lgc/persistence and actual ncu counters, without a cluster commitment?
Spheron: which VM/bare-metal H100 SXM SKU contractually permits sudo, -lgc/persistence and actual ncu counters, beyond the tutorial claims?
For each: please state dedicated non-MIG/non-time-shared status, minimum GPU count, complete rate/deposit/minimum billing and teardown/storage charges.

Modal/RunPod are not shortlisted for another container retry. Any proposed alternative must first satisfy the VM/bare-metal requirement; SF Compute would require an explicitly changed product/interface requirement. No such change is assumed.

## Decision

**B. Report and stop.** Modal is authenticated but no qualifying clock-lock path has been established. Crusoe exceeds $10 on compute alone; Jarvislabs needs written permissions and account/deposit clarification. The user must decide whether to pursue a new provider account or send the drafted questions. No rental is proposed under the current authorization. Replication, broader profiling and the frozen-core defect remain open.

## CPU validation

On base `2c351f0`, the following passed using `/private/tmp/hammer-docs-20261212/bin/python` for book checks:

- `python -m mkdocs build --strict`.
- `tools/verify_book.py --site site`: 53 pages, 139 listings, 177 SVGs.
- `tools/verify_site_links.py --site site`: 54 HTML pages, 62,198 targets/fragments.
- `tools/verify_part8.py`, `tools/verify_projection_execution.py`, `tools/verify_projection_review2.py`.
- `tests/test_part8_evidence.py`, `tests/test_projection_review2.py`, `tests/test_projection_evidence.py`, `tests/test_ablation_gate.py`.
- `tests/validation_coverage.py` (17 negative cases), `tests/publication_regressions.py` (5 tests), collector `--self-test`.
- `test_preflight.py` (5 CPU-mocked paths) and Python syntax compilation.

No hardware preflight or smoke kernel was compiled/executed. Mocks test control flow and cleanup, not actual clock/counter support. Full compiler mutation/host sanitizer suites were not rerun for this report-only addition. Existing source listings, evidence and book content are unchanged.
