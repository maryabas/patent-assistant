EXAMPLES_PROMPT = """Draft the patent examples in formal English for these compounds:
{compounds_data}

Source synthesis and characterization notes:
{synthesis_data}

Source biological assay notes:
{biology_data}

Describe the documented synthesis, characterization, and assay results for each compound.
Use original_id to match the source notes to a compound only when the source supports
that link. Use patent_id as the output key. The application will generate headings and
the activity table. Preserve reported values and units. If a procedure or measurement
is missing, describe the gap without inventing data.

Return one JSON object with exactly the keys shown below, including every key inside
the examples object. Fill each example value with a short, nonempty paragraph without
a heading or number, even if it only states what data are available. Keep the keys
unchanged. {protocol_instruction}
{response_template}
"""