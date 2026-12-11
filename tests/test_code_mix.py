from aether.code_mix import CODE_SPECIAL_TOKENS, SLICES, SOURCES, check_plan

# the plan is consistent: shares add up to 1, sources point at real slices, repeats stay sane
assert check_plan()
assert SLICES["typescript"] == 0.35 and SLICES["rust"] == 0.20
# every slice has at least one source, otherwise its share could never be filled
assert {source["slice"] for source in SOURCES} == set(SLICES)
# the special tokens are distinct, so the tokenizer can reserve each one
assert len(set(CODE_SPECIAL_TOKENS)) == len(CODE_SPECIAL_TOKENS) == 5
print("the Aether Code mix plan is consistent")
