DETAILED_DESCRIPTION_PROMPT = """Draft the Detailed Description of the disclosed family in patent English.
Use only these records and write through three topics where evidence is available:
each confirmed scaffold and its attachment positions, structural families or recurring
substitution patterns, and the specific embodiments documented in Examples.
Explain structural similarities and differences using only verified fragments.
Do not repeat full substituent lists: the application inserts the canonical formula
definition. Do not reproduce data tables, measurement values or internal field names.
Do not infer therapeutic use, salts, stereochemistry, preference or generalizations
beyond the verified evidence. Refer to a Compound number only when present below.
Preserve every supplied formula number and complete X/R assignment. Do not infer
that a formula is subordinate to another from the number of source compounds.

Verified formulas:
{markush_info}

Source compounds:
{compounds_data}

Documented assays:
{activity_data}
"""
