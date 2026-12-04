SUMMARY_PROMPT = """Write the Summary of the Invention in formal patent English.
Explain the disclosed chemical families and their confirmed numbered formulas, the
major actually supported structural differences and any expressly supported use.
Describe what was assessed experimentally and cite Examples as the evidence.
Do not infer efficacy from assay results or suggest that all structures were tested.
Avoid repeating the full substituent definitions or individual numerical results.
The application inserts an assay paragraph based on the input table.
Treat the prepared sections as cross-checks, not additional primary evidence.
Keep each formula number and compound number unchanged. Do not infer a shared
scaffold or therapeutic use when the confirmed records do not support one.

Verified structural evidence:
{markush_info}

Compound data:
{compounds_data}
"""
