# Application Advisor visualization implementation plan

1. Adapt Advisor results to stable candidate identifiers and preserve the engine's recommendation, comparison cohorts, memory decisions and deadline semantics. Add forecast details to existing deadline diagnostics where the predictor already computed them.
2. Build the Plotly performance explorer using the shared Pareto selector for each pair of objectives. Connect chart inspection and topology inspection through the same Streamlit state.
3. Build a hierarchical topology view from recorded allocation geometry, signed communication probes and the archived physical GPU inventory. Label logical and inferred placement explicitly, including allocations with missing evidence. Derive GEMM communication phases from the 1D and 2D implementations.
4. Add self-contained Plotly HTML exports and allowlisted CSV and JSON metadata. Reuse the same views in the offline SCALE demonstration.
5. Test scientific semantics against synthetic edge cases and signed SDumont results. Run the existing test suites and document coverage and evidence limits.
