SUMMARY_PROMPT = """Write the Summary of the Invention in formal patent English.
Explain the disclosed chemical family, shared scaffold of Formula (I), the
major actually supported structural differences and any expressly supported use.
Describe what was assessed experimentally and cite Examples as the evidence.
Do not infer efficacy from assay results or suggest that all structures were tested.
Avoid repeating the full substituent definitions or individual numerical results.
The application inserts an assay paragraph based on the input table.
Treat the prepared sections as cross-checks, not additional primary evidence.

Verified structural evidence:
{markush_info}

Compound data:
{compounds_data}
"""
