FRONT_MATTER_PROMPT = """Draft two patent sections in formal English using only the supplied data.
Return one JSON object with exactly two keys: "TECHNICAL FIELD" and "BACKGROUND".
Each value must be a nonempty string containing only the section body, without the heading.
Keep the two sections distinct. A target name may appear in both sections, but do
not reuse sentences or paragraphs. Leave the description of the invention's
features and summaries of experimental results to the separate Summary section.

TECHNICAL FIELD requirements:
- 1-2 paragraphs defining the field of medicinal chemistry, pharmacology and organic synthesis.
- State the supported field of the disclosed compounds and assays. Do not claim novelty,
  pharmaceutical compositions, inhibition mechanisms or disease treatment from an assay label.
- Name the target from the target data explicitly. Do not state that the target is unknown.

BACKGROUND requirements:
- Describe the biological role of the supplied target and its relation to disease only when
  the supplied material supports it.
- State the need for new biologically active compounds without inventing prior-art documents,
  clinical deficiencies or unsupported mechanisms.
- Use only the target and facts explicitly present in the supplied data.

Compound data:
{compounds_data}

Target:
{target_data}

Biological protocol and experimental data:
{biology_data}
"""
