SUMMARY_PROMPT = """Draft the SUMMARY OF THE INVENTION in formal patent English.
Write only the section body in two concise paragraphs totaling up to 200 words.

In the first paragraph, describe the disclosed family of compounds with reference
to the supplied Markush formula. Mention salts, solvates, hydrates, and
stereoisomers only to the extent supported by the supplied information.

In the second paragraph, summarize the supported activity and intended use.
Mention relevant pharmaceutical compositions where supported. State when
activity data are missing. Do not infer therapeutic efficacy from assay results.

Markush formula:
{markush_info}

Compound data:
{compounds_data}
"""