CLAIMS_PROMPT = """Draft only claims supported by the supplied material, in English.
Do not claim therapeutic efficacy, a treatment, compositions, or additional forms
unless the supplied material expressly supports them. Omit unsupported subject matter.
The formula below is proposed and needs expert review. Do not expand it.
Use only the supplied complete observed X/R assignments. Do not state that
variables are independently selected unless independence is explicitly supported.
Do not add a dependent claim unless its chemical scope truly lies within its parent.

Proposed formula:
{markush_info}

Source compounds:
{compounds_data}

Return a JSON object with this structure:
{{
  "claims": [
    {{"id": "independent", "depends_on": [], "text": "Supported claim text"}},
    {{"id": "dependent", "depends_on": ["independent"],
      "text": "The compound of [[independent]], wherein ..."}}
  ]
}}
The example gives the schema only. For each claim, use a unique lowercase ID.
List earlier claim IDs in depends_on, and refer to them only with [[id]] in the
text. For alternatives write "any one of [[id_one]] or [[id_two]]". Do not
write numeric claim references, headings, or list numbers. Apply this format
even when only one claim is supported. If no claim is supported, return an empty
claims list."""
