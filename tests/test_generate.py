from aether.generate import trim_at_markers

# plain text with no marker stays as it is (only trailing blank space goes)
assert trim_at_markers("    return 1\n}\n\n") == "    return 1\n}"

# the next file the model invents is cut off
text = "    ok\n}\n\n<|file|>src/lib.rs\n<|fim_prefix|>mod a;"
assert trim_at_markers(text) == "    ok\n}"

# whichever marker comes first wins
assert trim_at_markers("a<|fim_suffix|>b<|file|>c") == "a"
assert trim_at_markers("a<|file|>b<|fim_suffix|>c") == "a"

# a fill-in-the-middle answer ends at the next marker
assert trim_at_markers("selector: 'app-root',<|fim_prefix|>x") == "selector: 'app-root',"
print("generation stops at the first file or fill-in-the-middle marker")
