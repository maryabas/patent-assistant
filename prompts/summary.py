SUMMARY_PROMPT = """Draft the SUMMARY OF THE INVENTION in formal patent English.
Write only the section body in one or two concise paragraphs of at most 110 words.

Describe the disclosed family of compounds with reference to the supplied
Markush formula. Mention salts, solvates, hydrates, and stereoisomers only to the
extent supported by the supplied information. State the intended use only when it
is supported by the supplied material and do not infer therapeutic efficacy from
assay results.

Do not summarize numerical assay results and do not state that activity data are
missing. A separate paragraph with exact assay counts and ranges is inserted
automatically after your text.

Markush formula:
{markush_info}

Compound data:
{compounds_data}
"""