# Open model points that need new runs

Noted on 3 December 2026, before the EJOR submission. None of these has been run yet.

## Need runs
1. **Follow-up navigation effect ε.** It is fixed at 0.25, while access support b and navigation χ have priors. The paper says ε is fixed because the SP does not use follow-up navigation at its 150 € cost.
   - Sensitivity row with a larger ε together with ζ = 0.8, where follow-up navigation could start to pay.
   - Optional: give ε a prior and add it to ξ. This means rerunning the contract results.
2. **Finer grid for Figure 7** (value map around z\*). Rerun the main contract search on a finer grid.
3. **Other public-private contract forms** (deferred, keep in case a referee asks).
   - Fixed fee (block contract): no runs needed, it can be computed from saved results.
   - Fee per screened citizen: one restricted contract search, about 10–15 core-hours.

## Stated as limitations in the text, would need runs if modelled
- **Cancer risk model uncertainty.** p_PM(c|x) and p_C(c|x) are point estimates from the Bayesian network. The code can draw risks from the posterior. This would widen the credible intervals and could make risk-based invitation look less certain.
- **Heterogeneous citizen risk attitude η.** One η applies to all citizens in each scenario. Letting it vary would make it part of the citizen type.

## Already covered
- Lower follow-up completion ζ: rows for ζ = 1 and ζ = 0.8 in both sensitivity tables, for the public scheme and the contract.
