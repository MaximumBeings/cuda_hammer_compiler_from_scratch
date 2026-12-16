# Appendix H integration review — December 16, 2026

The supplied four drivers passed their original self-checks. The expanded review corrected cases those checks did not cover:

- Hash-consed input identity previously used only a truncated hash. Keys now retain the complete input name; a forced-collision regression checks equality independently of bucketing.
- Operand commutation is explicit and off by default. The finite-operand demonstration opts in; ordered keys remain the default for broader floating-point inputs. Distinct NaN constant payloads and signed zeros stay separate.
- The independent topological-order checker rejects duplicate and invalid output IDs and handles repeated input slots correctly.
- The scoped frontend validates identifiers, separators, arity, finite numeric literals and trailing tokens. Source-name dots are reserved for generated SSA suffixes. Root-scope removal is rejected. Tests cover malformed programs plus legal rebinding/shadowing with preserved earlier uses.
- The prose states the floating-point contract and distinguishes counted rewrite attempts from total runtime, including the uncounted live-operation validation scans.
- Four section-specific SVG flows replace repeated generic section diagrams. The chapter opener remains consistent with the book. Required diagrams must now be embedded as well as listed; a negative check confirms that removing the opener embed is rejected.
- Table-of-contents integration preserves 687cbeb's corrected P1 mismatch proportion, original-versus-post-hoc A5 scope, and skipped counter-test status.

The current four programs compile with warnings-as-errors and AddressSanitizer/UndefinedBehaviorSanitizer/float-cast-overflow enabled on ARM64 macOS. Every program exits zero and exactly reproduces its displayed output. Raw local stdout and compiler output are retained beside source hashes and environment metadata. Three adversarial contract groups pass, including thirteen malformed frontend inputs. CI now runs the regression script on Linux and macOS.

No GPU, registered criterion, historical verdict or earlier execution capture was changed. Expected publication counts increase to 53 pages, 139 listings, 82 host drivers and 177 SVGs because the appendix adds one page, four sources and five diagrams; no check was weakened.
